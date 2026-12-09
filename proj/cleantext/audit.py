"""Експертний аудит: сліпа вибірка, імпорт розмітки, узгодженість, метрики методів на реальних помилках."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

CORRECT, INCORRECT, MULTIPLE, INSUFFICIENT = "коректна", "явно некоректна", "декілька класів", "недостатньо контексту"
DECISIONS = [CORRECT, INCORRECT, MULTIPLE, INSUFFICIENT]
BLIND_COLUMNS = ["audit_id", "text", "observed_label", "decision", "suggested_label", "comment"]
FORBIDDEN_IN_BLIND = {"id", "rank", "risk", "proposed_risk", "z", "synthetic_corrupted", "original_dataset_label",
                      "stratum", "pi", "clean_y"}
STRATA = ("top", "middle", "low")


def _allocate(sizes: dict, n: int) -> dict:
    """Пропорційний розподіл n за розмірами комірок (метод найбільших залишків), не більше розміру комірки."""
    total = sum(sizes.values())
    if total == 0:
        return {k: 0 for k in sizes}
    n = min(n, total)
    raw = {k: n * v / total for k, v in sizes.items()}
    out = {k: min(int(np.floor(r)), sizes[k]) for k, r in raw.items()}
    left = n - sum(out.values())
    for k in sorted(raw, key=lambda k: raw[k] - np.floor(raw[k]), reverse=True):
        if left <= 0:
            break
        if out[k] < sizes[k]:
            out[k] += 1
            left -= 1
    return out


def build_audit_sample(df: pd.DataFrame, risk, n: int = 400, seed: int = 42, cuts=(0.10, 0.30),
                       shares=(0.50, 0.25, 0.25), extra_scores: dict | None = None, z=None):
    """Стратифікована сліпа вибірка.

    df: колонки id, text, observed_label (рядок). risk: ризик методу, що задає страти за рангом
    (top – перші cuts[0] частки, middle – до cuts[1], low – решта, зокрема випадкові низькоризикові).
    Усередині страти відбір простий випадковий із пропорційними квотами за класами, тож імовірність
    відбору відома точно: π = взято / розмір комірки (страта × клас).
    Повертає (blind, key): blind – для експертів, key – лише для дослідника."""
    assert len(df) == len(risk) and abs(sum(shares) - 1) < 1e-9 and 0 < cuts[0] < cuts[1] < 1
    rng = np.random.default_rng(seed)
    risk = np.asarray(risk, dtype=float)
    N = len(df)
    order = np.argsort(-risk, kind="stable")
    rank = np.empty(N, dtype=int)
    rank[order] = np.arange(1, N + 1)
    edges = (int(round(cuts[0] * N)), int(round(cuts[1] * N)))
    stratum = np.where(rank <= edges[0], STRATA[0], np.where(rank <= edges[1], STRATA[1], STRATA[2]))
    labels = df.observed_label.to_numpy()
    n = min(n, N)
    want = {s: int(round(n * w)) for s, w in zip(STRATA, shares)}
    want[STRATA[-1]] += n - sum(want.values())
    cap = {s: int((stratum == s).sum()) for s in STRATA}
    short = sum(max(0, want[s] - cap[s]) for s in STRATA)       # квота більша за страту: залишок – іншим стратам
    want = {s: min(want[s], cap[s]) for s in STRATA}
    for s in sorted(STRATA, key=lambda s: shares[STRATA.index(s)], reverse=True):
        add = min(short, cap[s] - want[s])
        want[s] += add
        short -= add
    picked, pi = [], np.full(N, np.nan)
    for s in STRATA:
        cells = {c: np.flatnonzero((stratum == s) & (labels == c)) for c in np.unique(labels[stratum == s])}
        take = _allocate({c: len(ix) for c, ix in cells.items()}, want[s])
        for c, ix in cells.items():
            if take[c]:
                sel = rng.choice(ix, size=take[c], replace=False)
                picked.extend(sel.tolist())
                pi[sel] = take[c] / len(ix)
    picked = np.array(picked)
    picked = picked[rng.permutation(len(picked))]          # порядок і audit_id не залежать від ризику
    audit_ids = np.array([f"A{i + 1:04d}" for i in range(len(picked))])
    sub = df.iloc[picked]
    blind = pd.DataFrame({"audit_id": audit_ids, "text": sub.text.to_numpy(), "observed_label": sub.observed_label.to_numpy(),
                          "decision": "", "suggested_label": "", "comment": ""})[BLIND_COLUMNS]
    key = pd.DataFrame({"audit_id": audit_ids, "id": sub["id"].to_numpy(), "stratum": stratum[picked], "pi": pi[picked],
                        "risk": risk[picked], "rank": rank[picked], "n_population": N})
    for name, sc in (extra_scores or {}).items():
        sc = np.asarray(sc, dtype=float)
        r = np.empty(N, dtype=int)
        r[np.argsort(-sc, kind="stable")] = np.arange(1, N + 1)
        key[f"rank_{name}"] = r[picked]
    if z is not None:
        key["z"] = np.asarray(z)[picked]
    blind = blind.sort_values("audit_id").reset_index(drop=True)
    key = key.sort_values("audit_id").reset_index(drop=True)
    return blind, key


def assert_blind(blind: pd.DataFrame) -> None:
    bad = FORBIDDEN_IN_BLIND & set(blind.columns)
    assert not bad, f"Сліпий файл містить заборонені колонки: {sorted(bad)}"
    assert list(blind.columns) == BLIND_COLUMNS


def save_audit(blind: pd.DataFrame, key: pd.DataFrame, out_dir: str | Path) -> dict:
    assert_blind(blind)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"blind": out / "audit_blind.csv", "key": out / "audit_key.csv"}
    blind.to_csv(paths["blind"], index=False, encoding="utf-8-sig")
    key.to_csv(paths["key"], index=False, encoding="utf-8-sig")
    return paths


def import_annotations(src, labels: list[str], audit_ids=None) -> tuple[pd.DataFrame, list[str]]:
    """Читає розмітку експерта (шлях або DataFrame) і повертає (таблиця, список помилок валідації)."""
    df = src.copy() if isinstance(src, pd.DataFrame) else pd.read_csv(src, encoding="utf-8-sig", dtype=str).fillna("")
    errors = []
    missing = {"audit_id", "decision"} - set(df.columns)
    if missing:
        return df, [f"Немає колонок: {sorted(missing)}"]
    if "suggested_label" not in df:
        df["suggested_label"] = ""
    df["decision"] = df.decision.astype(str).str.strip().str.lower()
    df["suggested_label"] = df.suggested_label.astype(str).str.strip()
    if df.audit_id.duplicated().any():
        errors.append("Дублікати audit_id")
    for i, d in df.decision.items():
        if d not in DECISIONS:
            errors.append(f"{df.audit_id[i]}: недопустиме рішення «{d}»")
    bad = df[(df.suggested_label != "") & ~df.suggested_label.isin(labels)]
    errors += [f"{r.audit_id}: мітки «{r.suggested_label}» немає у довіднику" for r in bad.itertuples()]
    if audit_ids is not None:
        extra = set(df.audit_id) - set(audit_ids)
        if extra:
            errors.append(f"Невідомі audit_id: {sorted(extra)[:5]}")
        gap = set(audit_ids) - set(df.audit_id)
        if gap:
            errors.append(f"Не розмічено {len(gap)} текстів")
    return df, errors


def agreement(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Cohen's κ, частка узгодження, PABAK, матриця рішень і таблиця розбіжностей двох експертів."""
    m = a[["audit_id", "decision"]].merge(b[["audit_id", "decision"]], on="audit_id", suffixes=("_a", "_b"))
    assert len(m), "Експерти не мають спільних текстів"
    po = float((m.decision_a == m.decision_b).mean())
    kappa = float(cohen_kappa_score(m.decision_a, m.decision_b, labels=DECISIONS)) if po < 1 or m.decision_a.nunique() > 1 else 1.0
    matrix = pd.crosstab(m.decision_a, m.decision_b).reindex(index=DECISIONS, columns=DECISIONS, fill_value=0)
    return {"n": len(m), "kappa": kappa, "observed_agreement": po, "pabak": 2 * po - 1, "matrix": matrix,
            "disagreements": m[m.decision_a != m.decision_b].reset_index(drop=True)}


def final_decisions(a: pd.DataFrame, b: pd.DataFrame, adjudicated: pd.DataFrame | None = None) -> pd.DataFrame:
    """Узгоджені рішення: збіг двох експертів, інакше – рішення з adjudicated (audit_id, decision); решта 'unresolved'."""
    m = a[["audit_id", "decision"]].merge(b[["audit_id", "decision"]], on="audit_id", suffixes=("_a", "_b"))
    out = pd.DataFrame({"audit_id": m.audit_id, "decision": np.where(m.decision_a == m.decision_b, m.decision_a, ""),
                        "status": np.where(m.decision_a == m.decision_b, "agreed", "unresolved")})
    if adjudicated is not None and len(adjudicated):
        adj = adjudicated.set_index("audit_id").decision
        hit = out.audit_id.isin(adj.index) & (out.status == "unresolved") & out.audit_id.map(adj).isin(DECISIONS)
        out.loc[hit, "decision"] = out.loc[hit, "audit_id"].map(adj)
        out.loc[hit, "status"] = "adjudicated"
    return out


def audit_metrics(key: pd.DataFrame, final: pd.DataFrame, strict: bool = True,
                  fractions=(0.05, 0.10, 0.20), methods: list[str] | None = None) -> dict:
    """Оцінки на реальних помилках із поправкою на стратифікований відбір (Горвіц–Томпсон / Хаєк).

    Реальна помилка: «явно некоректна» (strict) або також «декілька класів». Для P@K і Recall@K
    береться ранг методу в усій навчальній вибірці (колонки rank і rank_<метод> ключа)."""
    n_unresolved = int((final.status == "unresolved").sum())
    k = key.merge(final[final.status != "unresolved"], on="audit_id")
    n_insufficient = int((k.decision == INSUFFICIENT).sum())
    bad = {INCORRECT} if strict else {INCORRECT, MULTIPLE}
    k = k[k.decision != INSUFFICIENT].copy()
    k["e"] = k.decision.isin(bad).astype(float)
    k["w"] = 1.0 / k.pi
    N = int(key.n_population.iloc[0])
    by_stratum = k.groupby("stratum").agg(n=("e", "size"), real_errors=("e", "sum"), precision=("e", "mean")).reset_index()
    est_total = float((k.w * k.e).sum())
    out = {"n_labelled": len(k), "n_excluded_insufficient": n_insufficient, "n_unresolved": n_unresolved,
           "estimated_real_errors": est_total, "estimated_real_error_rate": est_total / N, "by_stratum": by_stratum}
    names = {"proposed": "rank", **{m: f"rank_{m}" for m in (methods or []) if f"rank_{m}" in k}}
    rows = []
    for name, col in names.items():
        for f in fractions:
            top = k[k[col] <= int(round(f * N))]
            if not len(top) or top.w.sum() == 0:
                continue
            prec = float((top.w * top.e).sum() / top.w.sum())
            rec = float((top.w * top.e).sum() / est_total) if est_total > 0 else np.nan
            rows.append({"method": name, "fraction": f, "n_sampled_in_top": len(top), "precision_at_K": prec, "recall_at_K": rec})
    out["methods"] = pd.DataFrame(rows)
    if "z" in k:
        out["real_error_rate_by_synthetic_flag"] = k.groupby("z").e.mean().to_dict()
    return out
