import numpy as np
import pandas as pd
import pytest

from cleantext import dedup, provenance
from cleantext.config import ExperimentConfig
from cleantext.data import Corpus


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_near_duplicates_threshold_and_order():
    a = _unit([[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0]])
    b = _unit([[1, 0.01, 0], [0, 0, 1]])
    p = dedup.near_duplicates(a, b, 0.95)
    assert set(zip(p.i, p.j)) == {(0, 0), (2, 0)}
    assert (p.cosine >= 0.95).all() and p.cosine.is_monotonic_decreasing
    assert dedup.near_duplicates(a, b, 0.99999).empty


def test_near_duplicates_chunking_gives_same_result():
    rng = np.random.default_rng(0)
    a, b = _unit(rng.normal(size=(50, 8))), _unit(rng.normal(size=(40, 8)))
    p1 = dedup.near_duplicates(a, b, 0.3, chunk=7)
    p2 = dedup.near_duplicates(a, b, 0.3, chunk=1000)
    assert sorted(zip(p1.i, p1.j)) == sorted(zip(p2.i, p2.j))


def _corpus():
    mk = lambda texts, labels: pd.DataFrame({"text": texts, "label": labels, "id": np.arange(len(texts))})
    return Corpus(train=mk(["уряд ухвалив закон про бюджет", "команда виграла матч", "банк підвищив курс"],
                           ["політика", "спорт", "економіка"]),
                  val=mk(["зовсім інший текст про космос"], ["наука"]),
                  test=mk(["уряд ухвалив закон про бюджет країни", "дослідження вчених"], ["економіка", "наука"]),
                  labels=["політика", "спорт", "економіка", "наука"], calib=None)


def test_cross_split_report_and_drop(monkeypatch):
    vecs = {"уряд ухвалив закон про бюджет": [1, 0, 0, 0], "команда виграла матч": [0, 1, 0, 0], "банк підвищив курс": [0, 0, 1, 0],
            "зовсім інший текст про космос": [0, 0, 0, 1], "уряд ухвалив закон про бюджет країни": [1, 0.02, 0, 0],
            "дослідження вчених": [0.5, 0.5, 0.5, 0.5]}
    monkeypatch.setattr(dedup, "compute_embeddings",
                        lambda texts, method, log=print: _unit([vecs[t] for t in texts]))
    c = _corpus()
    pairs = dedup.cross_split_report(c, "tfidf_svd", 0.95)
    assert len(pairs) == 1 and pairs.iloc[0].split == "test" and pairs.iloc[0].train_id == 0
    assert not pairs.iloc[0].same_label                    # різні мітки: небезпечніший випадок
    s = dedup.summary(pairs, 0.95, "report")
    assert s["pairs"] == 1 and s["eval_texts_with_near_duplicate"] == {"test": 1} and s["same_label_share"] == 0.0
    assert dedup.drop_from_train(c, pairs) == 1
    assert len(c.train) == 2 and list(c.train["id"]) == [0, 1] and "уряд ухвалив закон про бюджет" not in set(c.train.text)


def test_summary_of_empty_report():
    s = dedup.summary(pd.DataFrame(columns=dedup.PAIR_COLUMNS), 0.95, "report")
    assert s["pairs"] == 0 and s["same_label_share"] is None


def test_config_validates_near_dup_options():
    ExperimentConfig(near_dup_action="drop_from_train").validate()
    with pytest.raises(AssertionError):
        ExperimentConfig(near_dup_action="x").validate()
    with pytest.raises(AssertionError):
        ExperimentConfig(near_dup_threshold=0.3).validate()


def test_hf_revisions_offline_and_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(provenance, "CACHE_DIR", tmp_path)
    assert provenance.hf_revisions(ExperimentConfig(dataset="csv", embedding="tfidf_svd")) == {}
    monkeypatch.setenv("CLEANTEXT_OFFLINE", "1")
    r = provenance.hf_revisions(ExperimentConfig(dataset="ua_news", embedding="minilm"))
    assert set(r.values()) == {"unknown"} and len(r) == 2


def test_hf_revisions_cache_is_used(monkeypatch, tmp_path):
    monkeypatch.setattr(provenance, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("CLEANTEXT_OFFLINE", "1")
    (tmp_path / "hf_revisions.json").write_text('{"FIdo-AI/ua-news": "abc123"}', encoding="utf-8")
    r = provenance.hf_revisions(ExperimentConfig(dataset="ua_news", embedding="tfidf_svd"))
    assert r == {"FIdo-AI/ua-news": "abc123"}


def test_hardware_and_derived_seeds():
    h = provenance.hardware()
    assert {"cpu_count", "gpu", "gpu_memory_gb", "platform"} <= set(h)
    d = provenance.derived_seeds(ExperimentConfig(seed=13, calib_seed=2026))
    assert d["random_baseline"] == 790 and d["oracle_order"] == 1002 and d["calibration_model"] == 3025


@pytest.mark.slow
def test_run_writes_near_duplicates_and_provenance(run_variants):
    import json
    m = json.loads((run_variants["full"] / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["data"]["near_duplicates"]["action"] == "report" and "hardware" in m and "derived_seeds" in m
    assert "hf_revisions" in m and (run_variants["full"] / "near_duplicates.csv").exists()
