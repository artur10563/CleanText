"""Зведення серій експериментів: агрегати, парні різниці за seeds, вердикти H1–H3, експорт."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .runs import grid_tables

CONFIDENCE = 0.95
FIXED, ADAPTIVE = "proposed", "adaptive"
CD_KEY, S_KEY = "dynamics", "semantic"          # базові ознаки C+D і S
STRATA = ["dataset", "classifier", "kind", "rate"]
VERDICTS = {"confirmed": "Підтверджено", "not_confirmed": "Не підтверджено", "insufficient": "Недостатньо даних"}


# ---- збирання ------------------------------------------------------------------------------
def collect(grid_dirs, all_budgets: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Довгі таблиці виявлення та класифікації з кількох серій; додає dataset і classifier."""
    det, cls = [], []
    for g in map(Path, grid_dirs):
        cfg = json.loads((g / "grid.json").read_text(encoding="utf-8"))["config"]
        tag = {"dataset": cfg["dataset"], "classifier": cfg["classifier"], "grid": g.name}
        d, c = grid_tables(g, all_budgets=all_budgets)
        if len(d):
            det.append(d.assign(**tag))
        if len(c):
            cls.append(c.assign(**tag))
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()
    return cat(det), cat(cls)


# ---- статистика ----------------------------------------------------------------------------
def t_ci(x) -> tuple[float, float, float, float]:
    """(mean, std, low, high): t-інтервал для середнього; для n < 2 межі = NaN."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan, np.nan
    sd = x.std(ddof=1)
    half = stats.t.ppf(0.5 + CONFIDENCE / 2, n - 1) * sd / np.sqrt(n)
    return m, sd, m - half, m + half


def summarize(df: pd.DataFrame, metric: str, by=("kind", "rate", "key")) -> pd.DataFrame:
    """Середнє, std, n і 95 % t-CI метрики за seeds у межах груп `by`."""
    rows = []
    for k, g in df.groupby(list(by), dropna=False):
        m, sd, lo, hi = t_ci(g[metric])
        rows.append({**dict(zip(by, k if isinstance(k, tuple) else (k,))), "metric": metric,
                     "n": int(g[metric].notna().sum()), "mean": m, "std": sd, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def _delta_row(diff: pd.Series) -> dict:
    d = diff.dropna()
    m, sd, lo, hi = t_ci(d)
    n = len(d)
    p = np.nan
    if n >= 2 and sd > 0:
        p = float(2 * stats.t.sf(abs(m / (sd / np.sqrt(n))), n - 1))
    elif n >= 2:                                  # усі різниці однакові
        p = 0.0 if m != 0 else 1.0
    return {"n": n, "mean": m, "std": sd, "ci_low": lo, "ci_high": hi,
            "dz": m / sd if n >= 2 and sd and sd > 0 else np.nan, "p_t": p,
            "positive_share": float((d > 0).mean()) if n else np.nan}


def paired_deltas(df: pd.DataFrame, metric: str, a: str, b: str, by=tuple(STRATA),
                  pair_on=("seed",)) -> pd.DataFrame:
    """Δ = metric(a) − metric(b) за seeds (парно) у кожній страті `by`; метрики не змішують різні η чи типи шуму."""
    by = [c for c in by if c in df.columns]
    pair_on = list(pair_on)
    rows = []
    for k, g in df.groupby(by, dropna=False):
        k = k if isinstance(k, tuple) else (k,)
        ga = g[g.key == a].groupby(pair_on)[metric].mean()
        gb = g[g.key == b].groupby(pair_on)[metric].mean()
        rows.append({**dict(zip(by, k)), "metric": metric, "a": a, "b": b, **_delta_row(ga - gb)})
    return pd.DataFrame(rows)


def holm(p) -> np.ndarray:
    """Поправка Холма (NaN лишаються NaN)."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        out[j] = min(1.0, run)
    return out


# ---- вердикти ------------------------------------------------------------------------------
def verdict(rows: pd.DataFrame) -> str:
    """Трирівневий вердикт за набором парних Δ (усі мають бути > 0).

    Підтверджено: у всіх нижня межа CI > 0. Не підтверджено: будь-яка верхня межа < 0 або середнє ≤ 0.
    Інакше (зокрема n < 2) – недостатньо даних."""
    if rows.empty or (rows.n < 2).any():
        return "insufficient"
    if (rows.ci_low > 0).all():
        return "confirmed"
    if ((rows.ci_high < 0) | (rows["mean"] <= 0)).any():
        return "not_confirmed"
    return "insufficient"


def caveat(rows: pd.DataFrame) -> str:
    if rows.empty:
        return "дані відсутні"
    n = int(rows.n.min())
    w = float((rows.ci_high - rows.ci_low).max())
    txt = f"n = {n} seeds" + (f", найширший 95 % CI: {w:.3f}" if not np.isnan(w) else ", CI недоступний")
    if n < 5:
        txt += "; мала кількість повторів, висновок попередній"
    return txt


def hypotheses(det: pd.DataFrame, cls: pd.DataFrame) -> pd.DataFrame:
    """H1 (AP, Precision@K: R проти C+D і S), H2 (Macro-F1: R проти noisy і random за бюджетами)."""
    out = []
    pos = det[det.rate > 0] if len(det) else det
    for variant in (FIXED, ADAPTIVE):
        if not len(pos) or variant not in set(pos.key):
            continue
        for metric in ("AP", "Precision@K"):
            parts = [paired_deltas(pos, metric, variant, base) for base in (CD_KEY, S_KEY) if base in set(pos.key)]
            if not parts:
                continue
            allr = pd.concat(parts, ignore_index=True)
            for k, g in allr.groupby([c for c in STRATA if c in allr.columns], dropna=False):
                out.append({"hypothesis": "H1", "variant": variant, "metric": metric, "budget": np.nan,
                            **dict(zip([c for c in STRATA if c in allr.columns], k)),
                            "verdict": verdict(g), "min_ci_low": g.ci_low.min(), "mean_delta": g["mean"].min(),
                            "p_t": g.p_t.max(), "caveat": caveat(g)})
    if len(cls) and "budget_frac" in cls:
        noisy = cls[cls.key == "noisy"]
        for variant in (FIXED, ADAPTIVE):
            for base in ("noisy", "random"):
                for bud, g in cls[cls.key != "noisy"].groupby("budget_frac"):
                    sub = pd.concat([g, noisy.assign(budget_frac=bud)], ignore_index=True)
                    if variant not in set(g.key) or (base != "noisy" and base not in set(g.key)):
                        continue
                    d = paired_deltas(sub, "macro_f1", variant, base)
                    for _, r in d.iterrows():
                        out.append({"hypothesis": "H2", "variant": variant, "metric": f"macro_f1 vs {base}",
                                    "budget": bud, **{c: r[c] for c in STRATA if c in d.columns},
                                    "verdict": verdict(d.loc[[r.name]]), "min_ci_low": r.ci_low, "mean_delta": r["mean"],
                                    "p_t": r.p_t, "caveat": caveat(d.loc[[r.name]])})
    h = pd.DataFrame(out)
    if h.empty:
        return h
    h["p_holm"] = holm(h.p_t.values)
    h["verdict_label"] = h.verdict.map(VERDICTS)
    return h


def effect_contrasts(det: pd.DataFrame, metric: str = "AP", a: str = FIXED, b: str = "loss") -> pd.DataFrame:
    """H3: різниця ефекту Δ(a − b) між типами шуму (той самий корпус, η, seeds) з t-CI; напрям не задається наперед."""
    rows = []
    pos = det[det.rate > 0]
    for (ds, clf, rate), g in pos.groupby(["dataset", "classifier", "rate"]):
        per = {k: (x[x.key == a].set_index("seed")[metric] - x[x.key == b].set_index("seed")[metric])
               for k, x in g.groupby("kind")}
        kinds = sorted(per)
        for i, k1 in enumerate(kinds):
            for k2 in kinds[i + 1:]:
                r = _delta_row((per[k1] - per[k2]).dropna())
                sig = (r["ci_low"] > 0) or (r["ci_high"] < 0) if r["n"] >= 2 else False
                rows.append({"dataset": ds, "classifier": clf, "rate": rate, "kind_1": k1, "kind_2": k2,
                             "metric": f"Δ{metric}({a}−{b})", **r,
                             "verdict": "ефект відрізняється статистично" if sig else "різницю не виявлено (CI містить 0 або n < 2)"})
    return pd.DataFrame(rows)


# ---- експорт -------------------------------------------------------------------------------
def section11_table(det: pd.DataFrame, cls: pd.DataFrame) -> pd.DataFrame:
    """Шаблон таблиці розділу 11: середнє ± std за seeds."""
    rows = []
    fmt = lambda v: f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else (f"{v.mean():.3f}" if len(v) else "–")
    for (ds, kind, rate), g in det.groupby(["dataset", "kind", "rate"]):
        row = {"Корпус": ds, "Шум": kind, "η": rate}
        for key, name in (("loss", "Loss"), ("cleanlab", "Cleanlab"), ("margin", "margin"), (FIXED, "R"), (ADAPTIVE, "R адапт.")):
            if key in set(g.key):
                row[f"{name} AP"] = fmt(g.loc[g.key == key, "AP"])
        if FIXED in set(g.key):
            row["R P@K"] = fmt(g.loc[g.key == FIXED, "Precision@K"])
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else
                                       (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(lines)


def _plot_lines(summ: pd.DataFrame, ylabel: str, path: Path, keys):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kinds = sorted(summ.kind.unique())
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.2 * len(kinds), 3.6), squeeze=False, sharey=True)
    for ax, kind in zip(axes[0], kinds):
        for key in keys:
            s = summ[(summ.kind == kind) & (summ.key == key)].sort_values("rate")
            if len(s):
                ax.errorbar(s.rate, s["mean"], yerr=s["std"].fillna(0), marker="o", capsize=3, label=key)
        ax.set_title(kind)
        ax.set_xlabel("η")
        ax.grid(alpha=.3)
    axes[0][0].set_ylabel(ylabel)
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def export(det: pd.DataFrame, cls: pd.DataFrame, out_dir: str | Path) -> dict[str, Path]:
    """Записує CSV, Markdown і PNG у каталог; повертає {ім'я: шлях}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}

    def save(name, df):
        p = out / name
        df.to_csv(p, index=False, encoding="utf-8-sig")
        files[name] = p

    by = ["dataset", "kind", "rate", "key"]
    save("summary_detection.csv", pd.concat([summarize(det, m, by) for m in ("AP", "Precision@K") if m in det], ignore_index=True))
    if len(cls):
        cby = by + (["budget_frac"] if "budget_frac" in cls else [])
        save("summary_classification.csv", summarize(cls, "macro_f1", cby))
    pos = det[det.rate > 0]
    deltas = [paired_deltas(pos, "AP", FIXED, b) for b in ("loss", "cleanlab", "margin", CD_KEY, S_KEY) if b in set(pos.key)]
    if deltas:
        save("paired_deltas.csv", pd.concat(deltas, ignore_index=True))
    h = hypotheses(det, cls)
    if len(h):
        save("hypotheses.csv", h)
    ec = effect_contrasts(det) if len(pos) else pd.DataFrame()
    if len(ec):
        save("effect_contrasts_h3.csv", ec)
    t11 = section11_table(det, cls)
    save("table_section11.csv", t11)
    (out / "table_section11.md").write_text(to_markdown(t11), encoding="utf-8")
    files["table_section11.md"] = out / "table_section11.md"
    try:
        for m, name in (("AP", "fig_ap_by_rate.png"), ("Precision@K", "fig_pk_by_rate.png")):
            _plot_lines(summarize(pos, m, ["kind", "rate", "key"]), m, out / name,
                        [k for k in (FIXED, ADAPTIVE, "cleanlab", "loss", "margin", "random") if k in set(pos.key)])
            files[name] = out / name
    except ImportError:
        pass
    return files
