"""Характеристика експериментального корпусу UA-News (відбір – той самий, що в експериментах: CORPUS_SEED = 42).
Розподіл за класами у train/calib/val/test, довжини текстів у токенах DistilBERT, частка обрізаних при max_length = 128 і 256,
майже-дублікати (косинусна подібність MiniLM ≥ 0,95) усередині train і між train та оцінювальними вибірками.
Запуск: py colab/v4/corpus_stats.py   -> tests/results/corpus_stats_20261125/
"""
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

SEED = 42
N_TRAIN, N_CALIB, N_VAL, N_TEST = 4000, 700, 800, 1000
OUT = Path(__file__).resolve().parents[2] / "tests" / "results" / "corpus_stats_20261125"
OUT.mkdir(parents=True, exist_ok=True)


def text_hash(s):
    return hashlib.sha256(re.sub(r"\s+", " ", str(s).lower()).strip().encode("utf-8")).hexdigest()


def stream_rows(repo, split, limit, seed):
    ds = load_dataset(repo, split=split, streaming=True)
    return list(ds.shuffle(seed=seed, buffer_size=min(6000, max(limit, 1200))).take(limit))


def sample_split(df, n, seed):
    return df.copy().reset_index(drop=True) if len(df) == n else df.sample(n=n, random_state=seed).reset_index(drop=True)


def load_corpus():
    target = N_TRAIN + N_CALIB + N_VAL
    raw_train = stream_rows("FIdo-AI/ua-news", "train", target + 1200, SEED)
    raw_test = stream_rows("FIdo-AI/ua-news", "test", N_TEST + 300, SEED + 11)

    def to_frame(rows):
        out = []
        for r in rows:
            title = str(r.get("title") or "").strip(); body = str(r.get("text") or "").strip()
            label = str(r.get("target") or "").strip()
            txt = (title + ". " + body[:1200]).strip(" .")
            if len(txt) >= 20 and label and label.lower() != "nan":
                out.append({"text": txt, "label": label})
        return pd.DataFrame(out)
    pool, test = to_frame(raw_train), to_frame(raw_test)
    n_pool_raw, n_test_raw = len(pool), len(test)
    pool = pool.assign(_d=pool.text.map(text_hash)).drop_duplicates("_d")
    test = test.assign(_d=test.text.map(text_hash)).drop_duplicates("_d")
    removed_exact = (n_pool_raw - len(pool)) + (n_test_raw - len(test))
    test = sample_split(test, N_TEST, SEED + 22)
    pool = pool[~pool._d.isin(set(test._d))].drop(columns="_d").reset_index(drop=True)
    test = test.drop(columns="_d").reset_index(drop=True)
    strat = pool.label if pool.label.value_counts().min() >= 2 else None
    train, rem = train_test_split(pool, train_size=N_TRAIN, test_size=N_CALIB + N_VAL, stratify=strat, random_state=SEED)
    strat2 = rem.label if rem.label.value_counts().min() >= 2 else None
    calib, val = train_test_split(rem, train_size=N_CALIB, test_size=N_VAL, stratify=strat2, random_state=SEED + 1)
    return [d.reset_index(drop=True) for d in (train, calib, val, test)], removed_exact


(train, calib, val, test), removed_exact = load_corpus()
splits = {"train": train, "calib": calib, "val": val, "test": test}
labels = sorted(set().union(*[set(d.label) for d in splits.values()]))

# 1. розподіл за класами
rows = []
for name, d in splits.items():
    vc = d.label.value_counts()
    for lab in labels:
        rows.append({"вибірка": name, "клас": lab, "кількість": int(vc.get(lab, 0)), "частка": round(vc.get(lab, 0) / len(d), 4)})
pd.DataFrame(rows).to_csv(OUT / "split_classes.csv", index=False, encoding="utf-8-sig")

# 2. довжини
tok = AutoTokenizer.from_pretrained("distilbert/distilbert-base-multilingual-cased")
rows = []
for name, d in splits.items():
    n_tok = np.array([len(x) for x in tok(d.text.tolist(), add_special_tokens=True, truncation=False)["input_ids"]])
    rows.append({"вибірка": name, "n": len(d), "символів, медіана": int(d.text.str.len().median()), "токенів, медіана": int(np.median(n_tok)),
                 "токенів, p90": int(np.percentile(n_tok, 90)), "токенів, макс": int(n_tok.max()),
                 "обрізано при 128, %": round(100 * float((n_tok > 128).mean()), 1), "обрізано при 256, %": round(100 * float((n_tok > 256).mean()), 1)})
pd.DataFrame(rows).to_csv(OUT / "lengths.csv", index=False, encoding="utf-8-sig")

# 3. майже-дублікати
enc = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
emb = {n: enc.encode(d.text.tolist(), batch_size=64, show_progress_bar=False, normalize_embeddings=True).astype(np.float32) for n, d in splits.items()}
rows = []
tr = emb["train"]
for name in ("calib", "val", "test"):
    s = emb[name] @ tr.T
    mx = s.max(axis=1)
    rows.append({"пара": f"{name} – train", "порівняно текстів": len(mx), "майже-дублікатів (≥0,95)": int((mx >= 0.95).sum()), "максимальна подібність": round(float(mx.max()), 4)})
s = tr @ tr.T
np.fill_diagonal(s, -1)
pairs = int((np.triu(s >= 0.95, 1)).sum())
rows.append({"пара": "усередині train", "порівняно текстів": len(tr), "майже-дублікатів (≥0,95)": pairs, "максимальна подібність": round(float(s.max()), 4)})
pd.DataFrame(rows).to_csv(OUT / "near_duplicates.csv", index=False, encoding="utf-8-sig")

(OUT / "README.md").write_text(
    "# Характеристика експериментального корпусу UA-News (CORPUS_SEED = 42)\n\n"
    f"Точні дублікати (нормалізований текст) вилучено до формування вибірок: {removed_exact} із відібраного пулу.\n"
    "Файли: split_classes.csv, lengths.csv, near_duplicates.csv. Майже-дублікат: косинусна подібність MiniLM ≥ 0,95.\n"
    "Скрипт: colab/v4/corpus_stats.py.\n", encoding="utf-8")
print("Збережено", OUT)
print(pd.read_csv(OUT / "split_classes.csv").pivot(index="клас", columns="вибірка", values="кількість").to_string())
print(pd.read_csv(OUT / "lengths.csv").to_string(index=False))
print(pd.read_csv(OUT / "near_duplicates.csv").to_string(index=False))
