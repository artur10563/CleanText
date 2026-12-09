import numpy as np
import pandas as pd
import pytest

from cleantext import audit as au


def _population(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    risk = rng.random(n)
    err = (rng.random(n) < np.where(risk > 0.9, 0.8, np.where(risk > 0.7, 0.3, 0.03))).astype(int)   # реальні помилки
    labels = rng.choice(["політика", "спорт", "економіка"], size=n, p=[0.5, 0.3, 0.2])
    df = pd.DataFrame({"id": np.arange(n), "text": [f"текст {i}" for i in range(n)], "observed_label": labels})
    return df, risk, err


def test_sample_strata_quotas_and_pi():
    df, risk, _ = _population()
    blind, key = au.build_audit_sample(df, risk, n=400, seed=1)
    assert len(blind) == len(key) == 400
    counts = key.stratum.value_counts().to_dict()
    assert counts == {"top": 200, "middle": 100, "low": 100}
    # страти за рангом: top = перші 10 %, middle до 30 %
    assert key[key.stratum == "top"]["rank"].max() <= 200 and key[key.stratum == "middle"]["rank"].between(201, 600).all()
    assert key[key.stratum == "low"]["rank"].min() > 600
    assert key.pi.between(0, 1).all() and key.pi.notna().all() and key.id.is_unique
    cells = key.merge(df[["id", "observed_label"]], on="id").groupby(["stratum", "observed_label"]).agg(n=("id", "size"), pi=("pi", "first"))
    pop = pd.DataFrame({"stratum": np.where(pd.Series(risk).rank(ascending=False) <= 200, "top", np.where(pd.Series(risk).rank(ascending=False) <= 600, "middle", "low")),
                        "observed_label": df.observed_label}).value_counts().rename("N")
    j = cells.join(pop)
    assert np.allclose(j.pi, j.n / j.N)                      # π = взято / розмір комірки


def test_blind_file_hides_risk_and_order_is_not_ranked(tmp_path):
    df, risk, err = _population()
    blind, key = au.build_audit_sample(df, risk, n=300, seed=2, z=err)
    au.assert_blind(blind)
    assert not (set(blind.columns) & au.FORBIDDEN_IN_BLIND)
    assert (blind.decision == "").all() and blind.audit_id.is_unique
    paths = au.save_audit(blind, key, tmp_path / "audit")
    assert paths["blind"].exists() and "risk" not in paths["blind"].read_text(encoding="utf-8-sig").splitlines()[0]
    # audit_id не відображає ранг: кореляція Спірмена близька до нуля
    assert abs(pd.Series(key.audit_id.str[1:].astype(int)).corr(key["rank"], method="spearman")) < 0.15
    with pytest.raises(AssertionError):
        au.assert_blind(blind.assign(risk=1.0))


def test_sample_is_reproducible_and_capped():
    df, risk, _ = _population(200)
    a, _ = au.build_audit_sample(df, risk, n=50, seed=5)
    b, _ = au.build_audit_sample(df, risk, n=50, seed=5)
    assert a.equals(b) and len(au.build_audit_sample(df, risk, n=10_000, seed=5)[0]) == 200


def test_import_validation():
    df = pd.DataFrame({"audit_id": ["A1", "A2", "A2", "A9"], "decision": ["коректна", " Явно некоректна ", "х", "коректна"],
                       "suggested_label": ["", "спорт", "", "піца"]})
    out, errors = au.import_annotations(df, ["політика", "спорт"], audit_ids=["A1", "A2", "A3"])
    text = " ".join(errors)
    assert "Дублікати" in text and "недопустиме рішення «х»" in text and "піца" in text and "Невідомі" in text and "Не розмічено 1" in text
    assert out.decision.tolist()[1] == "явно некоректна"
    assert au.import_annotations(pd.DataFrame({"a": [1]}), [])[1][0].startswith("Немає колонок")


def test_kappa_on_known_example():
    ids = [f"A{i}" for i in range(10)]
    a = pd.DataFrame({"audit_id": ids, "decision": ["коректна"] * 5 + ["явно некоректна"] * 5})
    b = pd.DataFrame({"audit_id": ids, "decision": ["коректна"] * 4 + ["явно некоректна"] * 6})
    r = au.agreement(a, b)
    assert r["observed_agreement"] == pytest.approx(0.9) and r["pabak"] == pytest.approx(0.8)
    assert r["kappa"] == pytest.approx(0.8)                    # (0,9 − 0,5) / (1 − 0,5)
    assert len(r["disagreements"]) == 1 and r["matrix"].loc["коректна", "коректна"] == 4
    full = au.agreement(a, a)
    assert full["kappa"] == 1.0


def test_final_decisions_use_adjudication():
    ids = ["A1", "A2", "A3"]
    a = pd.DataFrame({"audit_id": ids, "decision": ["коректна", "коректна", "явно некоректна"]})
    b = pd.DataFrame({"audit_id": ids, "decision": ["коректна", "явно некоректна", "явно некоректна"]})
    f = au.final_decisions(a, b).set_index("audit_id")
    assert f.status.to_dict() == {"A1": "agreed", "A2": "unresolved", "A3": "agreed"}
    f2 = au.final_decisions(a, b, pd.DataFrame({"audit_id": ["A2"], "decision": ["декілька класів"]})).set_index("audit_id")
    assert f2.loc["A2", "status"] == "adjudicated" and f2.loc["A2", "decision"] == "декілька класів"


def test_horvitz_thompson_estimates_close_to_truth():
    df, risk, err = _population(4000, seed=3)
    true_rate = err.mean()
    ests = []
    for seed in range(8):
        blind, key = au.build_audit_sample(df, risk, n=600, seed=seed, extra_scores={"loss": risk})
        dec = np.where(err[key.id.to_numpy()] == 1, au.INCORRECT, au.CORRECT)
        final = pd.DataFrame({"audit_id": key.audit_id, "decision": dec, "status": "agreed"})
        ests.append(au.audit_metrics(key, final, methods=["loss"]))
    rate = np.mean([e["estimated_real_error_rate"] for e in ests])
    assert rate == pytest.approx(true_rate, abs=0.01)
    naive = np.mean([e["by_stratum"].real_errors.sum() / e["n_labelled"] for e in ests])
    assert abs(naive - true_rate) > abs(rate - true_rate)           # без поправки оцінка зміщена вгору
    m = ests[0]["methods"]
    p10 = m[(m.method == "proposed") & (m.fraction == 0.10)].precision_at_K.iloc[0]
    true_p10 = err[np.argsort(-risk)[:400]].mean()
    assert p10 == pytest.approx(true_p10, abs=0.08)
    assert {"proposed", "loss"} == set(m.method)


def test_insufficient_context_is_excluded_and_unresolved_ignored():
    df, risk, err = _population(500)
    _, key = au.build_audit_sample(df, risk, n=100, seed=0)
    dec = [au.INSUFFICIENT] * 10 + [au.INCORRECT] * 90
    final = pd.DataFrame({"audit_id": key.audit_id, "decision": dec, "status": ["agreed"] * 95 + ["unresolved"] * 5})
    r = au.audit_metrics(key, final)
    assert r["n_excluded_insufficient"] == 10 and r["n_labelled"] == 85       # 100 − 10 «недостатньо» − 5 неузгоджених


@pytest.mark.slow
def test_audit_page_builds_sample_for_a_real_run(run_variants, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import cleantext.runs as runs_mod
    import sys
    import ui.pages  # noqa: F401
    page = sys.modules["ui.pages.audit"]
    run = run_variants["full"]
    monkeypatch.setattr(page, "list_runs", lambda: runs_mod.list_runs(run.parent))
    at = AppTest.from_string("from ui.pages import audit\naudit()", default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    at.selectbox(key="audit_run").set_value(str(run)).run()
    at.number_input(key="audit_n").set_value(40)
    [b for b in at.button if b.label == "Сформувати вибірку"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    blind = pd.read_csv(run / "audit" / "audit_blind.csv", encoding="utf-8-sig")
    key = pd.read_csv(run / "audit" / "audit_key.csv", encoding="utf-8-sig")
    assert len(blind) == len(key) == 40 and not (set(blind.columns) & au.FORBIDDEN_IN_BLIND)
    assert {"rank_loss", "z"} <= set(key.columns)
