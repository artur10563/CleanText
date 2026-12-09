import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cleantext import analysis as an


def _det(effect_cd, effect_s, seeds=(1, 2, 3, 4, 5), noise=0.01, rate=0.2, kind="symmetric"):
    rng = np.random.default_rng(0)
    rows = []
    for s in seeds:
        base = 0.7 + rng.normal(0, 0.02)
        for key, v in (("proposed", base + effect_cd), ("dynamics", base), ("semantic", base + effect_cd - effect_s),
                       ("loss", base - 0.1)):
            rows.append({"dataset": "d", "classifier": "mlp", "kind": kind, "rate": rate, "seed": s, "key": key,
                         "AP": v + rng.normal(0, noise), "Precision@K": v + rng.normal(0, noise)})
    return pd.DataFrame(rows)


def test_t_ci_matches_scipy():
    x = [0.1, 0.3, 0.2, 0.5]
    m, sd, lo, hi = an.t_ci(x)
    ref = stats.t.interval(0.95, 3, loc=np.mean(x), scale=stats.sem(x))
    assert (lo, hi) == pytest.approx(ref)
    assert m == pytest.approx(0.275) and sd == pytest.approx(np.std(x, ddof=1))


def test_single_seed_has_no_ci():
    assert np.isnan(an.t_ci([0.4])[2])


def test_paired_deltas_use_same_seed():
    d = an.paired_deltas(_det(0.1, 0.1), "AP", "proposed", "dynamics")
    assert len(d) == 1 and d.n[0] == 5 and d["mean"][0] == pytest.approx(0.1, abs=0.02)


def test_holm_monotone_and_bounded():
    p = np.array([0.01, 0.04, 0.03, np.nan])
    h = an.holm(p)
    assert h[0] == pytest.approx(0.03) and h[2] == pytest.approx(0.06) and h[1] == pytest.approx(0.06)
    assert np.isnan(h[3])


def test_h1_confirmed_for_clear_positive_effect():
    h = an.hypotheses(_det(0.10, 0.10), pd.DataFrame())
    r = h[(h.variant == "proposed") & (h.metric == "AP")].iloc[0]
    assert r.verdict == "confirmed" and r.verdict_label == "Підтверджено" and "n = 5" in r.caveat


def test_h1_not_confirmed_for_negative_effect():
    h = an.hypotheses(_det(-0.10, 0.0), pd.DataFrame())
    assert h[(h.variant == "proposed") & (h.metric == "AP")].iloc[0].verdict == "not_confirmed"


def test_h1_insufficient_for_noisy_borderline_effect():
    h = an.hypotheses(_det(0.01, 0.01, noise=0.05, seeds=(1, 2, 3)), pd.DataFrame())
    r = h[(h.variant == "proposed") & (h.metric == "AP")].iloc[0]
    assert r.verdict in ("insufficient", "not_confirmed") and "попередній" in r.caveat


def test_insufficient_with_one_seed():
    h = an.hypotheses(_det(0.2, 0.2, seeds=(1,)), pd.DataFrame())
    assert (h.verdict == "insufficient").all()


def test_h2_pairs_budgets_with_noisy():
    rows = []
    for s in (1, 2, 3, 4):
        rows.append({"dataset": "d", "classifier": "mlp", "kind": "symmetric", "rate": 0.2, "seed": s, "key": "noisy",
                     "budget_frac": np.nan, "macro_f1": 0.60})
        for b in (0.1, 0.2):
            rows.append({"dataset": "d", "classifier": "mlp", "kind": "symmetric", "rate": 0.2, "seed": s, "key": "proposed",
                         "budget_frac": b, "macro_f1": 0.70 + 0.01 * s})
            rows.append({"dataset": "d", "classifier": "mlp", "kind": "symmetric", "rate": 0.2, "seed": s, "key": "random",
                         "budget_frac": b, "macro_f1": 0.60 + 0.01 * s})
    h = an.hypotheses(pd.DataFrame(), pd.DataFrame(rows))
    assert set(h.hypothesis) == {"H2"} and set(h.budget) == {0.1, 0.2}
    vs_noisy = h[(h.metric == "macro_f1 vs noisy") & (h.budget == 0.1)].iloc[0]
    assert vs_noisy.verdict == "confirmed" and vs_noisy.mean_delta == pytest.approx(0.125)
    assert "p_holm" in h


def test_h3_effect_contrast_between_noise_types():
    det = pd.concat([_det(0.20, 0, kind="symmetric"), _det(0.0, 0, kind="semantic")], ignore_index=True)
    ec = an.effect_contrasts(det, "AP", "proposed", "dynamics")
    assert len(ec) == 1 and ec.verdict[0].startswith("ефект відрізняється")


def test_export_writes_files(tmp_path):
    det = pd.concat([_det(0.1, 0.1, rate=r) for r in (0.1, 0.2)], ignore_index=True)
    files = an.export(det, pd.DataFrame(), tmp_path / "out")
    for name in ("summary_detection.csv", "paired_deltas.csv", "hypotheses.csv", "table_section11.md", "fig_ap_by_rate.png"):
        assert files[name].exists() and files[name].stat().st_size > 0


@pytest.mark.slow
def test_collect_and_hypotheses_on_real_run(run_variants, tmp_path):
    import json
    import shutil
    grid = tmp_path / "grid_x"
    for seed in (1, 2):
        shutil.copytree(run_variants["full"], grid / f"semantic_0.20_seed{seed}")
        mf = grid / f"semantic_0.20_seed{seed}" / "run_manifest.json"
        m = json.loads(mf.read_text(encoding="utf-8"))
        m["config"]["seed"] = seed
        mf.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    (grid / "grid.json").write_text(json.dumps({"config": {"dataset": "ua_news", "classifier": "mlp"}}), encoding="utf-8")
    det, cls = an.collect([grid])
    assert {"dataset", "classifier", "kind", "seed", "key"} <= set(det.columns)
    h = an.hypotheses(det, cls)
    assert len(h) and set(h.hypothesis) <= {"H1", "H2"} and h.verdict.isin(an.VERDICTS).all()
    assert an.export(det, cls, tmp_path / "out")["table_section11.md"].exists()
