"""Smoke-перевірка шляху DistilBERT на CPU: N = 60, 1 епоха, max_length = 32 (план, крок 9)."""
import pandas as pd
import pytest

from cleantext import data as data_mod
from cleantext import embeddings as emb_mod
from cleantext.config import DISTILBERT_ID, ExperimentConfig
from cleantext.pipeline import run_experiment


def _model_cached() -> bool:
    try:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(DISTILBERT_ID, local_files_only=True)
        return True
    except Exception:
        return False


@pytest.mark.slow
@pytest.mark.skipif(not _model_cached(), reason="DistilBERT відсутній у локальному кеші HuggingFace")
def test_distilbert_pipeline_smoke(tmp_path, monkeypatch, big_corpus_df):
    monkeypatch.setattr(data_mod, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(emb_mod, "CACHE_DIR", tmp_path / "cache")
    cfg = ExperimentConfig(
        dataset="csv", n_train=60, n_val=20, n_test=40, n_calib=60, noise_type="semantic", noise_rate=0.2,
        seed=7, embedding="tfidf_svd", classifier="distilbert", epochs=1, oof_folds=2, oof_epochs=1,
        max_length=32, bert_batch_size=16, retrain_budgets=[0.2], bootstrap=20, k_neighbors=5)
    out = run_experiment(cfg, log=lambda *_: None, csv_df=big_corpus_df, out_dir=tmp_path / "run")
    det = pd.read_csv(out / "detection_metrics.csv")
    assert {"random", "loss", "margin", "cleanlab", "proposed"} <= set(det.key)
    assert det["AP"].notna().all()
    cls = pd.read_csv(out / "classification_metrics.csv")
    assert {"noisy", "proposed", "oracle"} <= set(cls.key)
    assert cls["macro_f1"].between(0, 1).all()
