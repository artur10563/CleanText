"""Контроль майже-дублікатів між навчальною та оцінювальними вибірками."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .embeddings import compute_embeddings

EVAL_SPLITS = ("test", "val", "calib")
PAIR_COLUMNS = ["split", "id", "train_id", "cosine", "label", "train_label", "same_label"]


def near_duplicates(emb_a: np.ndarray, emb_b: np.ndarray, threshold: float = 0.95,
                    chunk: int = 2048) -> pd.DataFrame:
    """Пари (i з a, j з b) із косинусом ≥ threshold; подання мають бути нормалізовані."""
    rows = []
    for s in range(0, len(emb_a), chunk):
        sims = emb_a[s:s + chunk] @ emb_b.T
        ii, jj = np.nonzero(sims >= threshold)
        rows.append(pd.DataFrame({"i": ii + s, "j": jj, "cosine": sims[ii, jj]}))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["i", "j", "cosine"])
    return out.sort_values("cosine", ascending=False, kind="stable").reset_index(drop=True)


def cross_split_report(corpus, method: str, threshold: float = 0.95, log=print) -> pd.DataFrame:
    """Майже-дублікати між train і test / val / calib. Усі тексти кодуються разом, щоб подання були порівнянні."""
    parts = {"train": corpus.train, "val": corpus.val, "test": corpus.test}
    if corpus.calib is not None:
        parts["calib"] = corpus.calib
    texts = [t for df in parts.values() for t in df.text.tolist()]
    emb = compute_embeddings(texts, method, log=log)
    offs, o = {}, 0
    for name, df in parts.items():
        offs[name] = (o, o + len(df))
        o += len(df)
    train_emb = emb[slice(*offs["train"])]
    frames = []
    for name in EVAL_SPLITS:
        if name not in parts or not len(parts[name]):
            continue
        p = near_duplicates(emb[slice(*offs[name])], train_emb, threshold)
        if p.empty:
            continue
        ev, tr = parts[name], corpus.train
        frames.append(pd.DataFrame({
            "split": name, "id": ev["id"].to_numpy()[p.i], "train_id": tr["id"].to_numpy()[p.j],
            "cosine": p.cosine.to_numpy(), "label": ev.label.to_numpy()[p.i],
            "train_label": tr.label.to_numpy()[p.j]}).assign(same_label=lambda d: d.label == d.train_label))
    if not frames:
        return pd.DataFrame(columns=PAIR_COLUMNS)
    return pd.concat(frames, ignore_index=True)[PAIR_COLUMNS]


def summary(pairs: pd.DataFrame, threshold: float, action: str, dropped: int = 0) -> dict:
    by = pairs.groupby("split").train_id.nunique().to_dict() if len(pairs) else {}
    return {"threshold": threshold, "action": action, "pairs": int(len(pairs)),
            "eval_texts_with_near_duplicate": {s: int(pairs[pairs.split == s].id.nunique()) for s in by},
            "train_texts_involved": int(pairs.train_id.nunique()) if len(pairs) else 0,
            "same_label_share": float(pairs.same_label.mean()) if len(pairs) else None,
            "dropped_from_train": int(dropped)}


def drop_from_train(corpus, pairs: pd.DataFrame):
    """Вилучає з train тексти, що мають майже-дублікат в оцінювальних вибірках (пріоритет test → val → train)."""
    bad = set(pairs.train_id.tolist())
    keep = ~corpus.train["id"].isin(bad)
    train = corpus.train[keep].reset_index(drop=True)
    train["id"] = np.arange(len(train))
    corpus.train = train
    return int((~keep).sum())
