"""Відтворюваність запуску: обладнання, ревізії датасетів і моделей, похідні seeds."""
from __future__ import annotations

import json
import os
import platform

from .aum import AUM_SEED_OFFSET
from .config import CACHE_DIR, DISTILBERT_ID, MINILM_ID, ExperimentConfig
from .data import UA_NEWS_REPO, UAREVIEWS_REPO

HF_TIMEOUT_S = 5


def hardware() -> dict:
    info = {"platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "gpu": None, "gpu_memory_gb": None, "cuda": None}
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(gpu=p.name, gpu_memory_gb=round(p.total_memory / 2**30, 1), cuda=torch.version.cuda)
    except Exception:
        pass
    return info


def _repos(cfg: ExperimentConfig) -> list[tuple[str, str]]:
    out = []
    if cfg.dataset == "ua_news":
        out.append(("dataset", UA_NEWS_REPO))
    elif cfg.dataset == "uareviews":
        out.append(("dataset", UAREVIEWS_REPO))
    if cfg.embedding == "minilm":
        out.append(("model", MINILM_ID))
    if cfg.classifier == "distilbert":
        out.append(("model", DISTILBERT_ID))
    return out


def hf_revisions(cfg: ExperimentConfig) -> dict:
    """sha ревізій потрібних репозиторіїв Hugging Face; кеш у data/cache; офлайн і при збоях – "unknown"."""
    repos = _repos(cfg)
    if not repos:
        return {}
    cache = CACHE_DIR / "hf_revisions.json"
    try:
        known = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    except Exception:
        known = {}
    offline = os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("CLEANTEXT_OFFLINE") == "1"
    out, changed = {}, False
    for kind, repo in repos:
        sha = known.get(repo)
        if sha is None and not offline:
            try:
                from huggingface_hub import HfApi
                api = HfApi()
                info = (api.dataset_info if kind == "dataset" else api.model_info)(repo, timeout=HF_TIMEOUT_S)
                sha = info.sha
                known[repo], changed = sha, True
            except Exception:
                sha = None
        out[repo] = sha or "unknown"
    if changed:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(known, indent=2), encoding="utf-8")
        except OSError:
            pass
    return out


def derived_seeds(cfg: ExperimentConfig) -> dict:
    """Усі seeds етапів, похідні від seed сценарію та calib_seed."""
    s = cfg.seed
    return {"corpus_and_noise": s, "oof_folds": s, "oof_models": f"{s} + 1000 + fold", "random_baseline": s + 777,
            "oracle_order": s + 989, "aum_runs": f"{s} + {AUM_SEED_OFFSET} + r",
            "aum_threshold_sets": s + AUM_SEED_OFFSET - 1, "calibration": cfg.calib_seed, "calibration_model": cfg.calib_seed + 999,
            "calibration_mixed_split": cfg.calib_seed + 31}
