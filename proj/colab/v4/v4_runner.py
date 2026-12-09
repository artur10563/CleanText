# -*- coding: utf-8 -*-
"""Крок 16: розроблення R4/R5 і перевірка очищення (H2) у Colab. Код основи – з перевіреного ноутбука v2.
Параметри задаються змінними нижче через globals() до exec: QUICK, SEEDS, KINDS, RATE, BUDGETS, OUT, DATASET.
"""
import os, re, sys, json, gc, random, hashlib, platform, shutil, time, threading, traceback, datetime
from pathlib import Path
import numpy as np, pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, average_precision_score, roc_auc_score
from cleanlab.rank import get_label_quality_scores
from tqdm.auto import tqdm
import scoring_v4 as sv

G = globals()
QUICK = G.get('QUICK', False)
DATASET = G.get('DATASET', 'ua_news')
SEEDS = G.get('SEEDS', [13, 42, 77])
KINDS = G.get('KINDS', ['semantic', 'asymmetric'])
RATE = G.get('RATE', 0.20)
BUDGETS = G.get('BUDGETS', [0.15])
OUT = G.get('OUT', '/content/v4_dev')
CORPUS_SEED = G.get('CORPUS_SEED', 42)          # розбиття корпусу (як у v2: SEED=42 для вибірок)
N_TRAIN = G.get('N_TRAIN', 800 if QUICK else 4000)
N_CALIB = G.get('N_CALIB', 350 if QUICK else 700)
N_VAL = G.get('N_VAL', 200 if QUICK else 800)
N_TEST = G.get('N_TEST', 300 if QUICK else 1000)
EPOCHS = 2 if QUICK else 4
N_FOLDS = 2 if QUICK else 3
BATCH_SIZE, LR = 16, 3e-5
MAX_LENGTH = G.get('MAX_LENGTH', 128)
DEDUP_EVAL = G.get('DEDUP_EVAL', False)       # вилучити з calib/val/test майже-дублікати train (cos >= 0,95)
SCENARIOS = G.get('SCENARIOS', None)          # список (kind, rate, seed, budgets); якщо None – KINDS x SEEDS при RATE
MODEL_ID = G.get('MODEL_ID', "distilbert/distilbert-base-multilingual-cased")
EMBEDDING_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 10
CALIB_RATE, CALIB_SEED = 0.20, 2026
FIXED_COEFF = (0.45, 0.35, 0.20)
COEFF_STEP = 0.25
MIN_W, W_POW = 0.20, 2.0
RANDOM_DRAWS = 3

ROOT = Path(OUT); ROOT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LOGF = ROOT / 'run.log'


def log(*a):
    s = datetime.datetime.now().strftime('%H:%M:%S') + ' ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f: f.write(s + '\n')


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def free():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


# ---------------- корпус (як у v2) ----------------
def text_hash(s): return hashlib.sha256(re.sub(r'\s+', ' ', str(s).lower()).strip().encode('utf-8')).hexdigest()


def stream_rows(repo, split, limit, seed):
    ds = load_dataset(repo, split=split, streaming=True)
    return list(ds.shuffle(seed=seed, buffer_size=min(6000, max(limit, 1200))).take(limit))


def sample_split(df, n, seed):
    if len(df) < n: raise ValueError(f'Замало: {len(df)} < {n}')
    return df.copy().reset_index(drop=True) if len(df) == n else df.sample(n=n, random_state=seed).reset_index(drop=True)


def load_corpus(SEED):
    target = N_TRAIN + N_CALIB + N_VAL
    raw_train = stream_rows('FIdo-AI/ua-news', 'train', target + 1200, SEED)
    raw_test = stream_rows('FIdo-AI/ua-news', 'test', N_TEST + 300, SEED + 11)

    def to_frame(rows):
        out = []
        for r in rows:
            title = str(r.get('title') or '').strip(); body = str(r.get('text') or '').strip()
            label = str(r.get('target') or '').strip()
            txt = (title + '. ' + body[:1200]).strip(' .')
            if len(txt) >= 20 and label and label.lower() != 'nan': out.append({'text': txt, 'label': label})
        return pd.DataFrame(out)
    pool, test = to_frame(raw_train), to_frame(raw_test)
    pool = pool.assign(_d=pool.text.map(text_hash)).drop_duplicates('_d')
    test = test.assign(_d=test.text.map(text_hash)).drop_duplicates('_d')
    test = sample_split(test, N_TEST, SEED + 22)
    pool = pool[~pool._d.isin(set(test._d))].drop(columns='_d').reset_index(drop=True)
    test = test.drop(columns='_d').reset_index(drop=True)
    strat = pool.label if pool.label.value_counts().min() >= 2 else None
    train, rem = train_test_split(pool, train_size=N_TRAIN, test_size=N_CALIB + N_VAL, stratify=strat, random_state=SEED)
    strat2 = rem.label if rem.label.value_counts().min() >= 2 else None
    calib, val = train_test_split(rem, train_size=N_CALIB, test_size=N_VAL, stratify=strat2, random_state=SEED + 1)
    return [d.reset_index(drop=True) for d in (train, calib, val, test)]


train_df, calib_df, val_df, test_df = load_corpus(CORPUS_SEED)
labels = sorted(set(train_df.label) | set(calib_df.label) | set(val_df.label) | set(test_df.label))
label2id = {n: i for i, n in enumerate(labels)}
for df in (train_df, calib_df, val_df, test_df):
    df['y'] = df.label.map(label2id).astype(int); df['id'] = np.arange(len(df))
NUM_LABELS = len(labels)
hs = [set(df.text.map(text_hash)) for df in (train_df, calib_df, val_df, test_df)]
assert all(not (hs[i] & hs[j]) for i in range(4) for j in range(i + 1, 4)), 'Дублікати між вибірками!'
log('корпус', {n: len(d) for n, d in zip(('train', 'calib', 'val', 'test'), (train_df, calib_df, val_df, test_df))}, 'класи', NUM_LABELS)
SPLIT_STATS = {n: d.label.value_counts().to_dict() for n, d in zip(('train', 'calib', 'val', 'test'), (train_df, calib_df, val_df, test_df))}

# ---------------- подання та сусіди ----------------
encoder = SentenceTransformer(EMBEDDING_ID, device=str(DEVICE))
enc = lambda t: encoder.encode(t, batch_size=32, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)
train_emb, calib_emb = enc(train_df.text.tolist()), enc(calib_df.text.tolist())
DEDUP_INFO = {}
if DEDUP_EVAL:
    ev = {'val': enc(val_df.text.tolist()), 'test': enc(test_df.text.tolist())}
    for nm, df_, e_ in (('calib', calib_df, calib_emb), ('val', val_df, ev['val']), ('test', test_df, ev['test'])):
        ok = (e_ @ train_emb.T).max(axis=1) < 0.95
        DEDUP_INFO[nm] = int((~ok).sum())
        if nm == 'calib': calib_df, calib_emb = df_[ok].reset_index(drop=True), e_[ok]
        elif nm == 'val': val_df = df_[ok].reset_index(drop=True)
        else: test_df = df_[ok].reset_index(drop=True)
    for df_ in (calib_df, val_df, test_df): df_['id'] = np.arange(len(df_))
    log('вилучено майже-дублікатів train із вибірок', DEDUP_INFO, '| лишилось', {n: len(d) for n, d in (('calib', calib_df), ('val', val_df), ('test', test_df))})
    SPLIT_STATS = {n: d.label.value_counts().to_dict() for n, d in zip(('train', 'calib', 'val', 'test'), (train_df, calib_df, val_df, test_df))}
del encoder; free()


def make_neighbors(emb, k=TOP_K):
    nn = NearestNeighbors(metric='cosine', n_neighbors=min(len(emb), max(35, k + 1))).fit(emb)
    _, inds = nn.kneighbors(emb)
    return [np.asarray([int(j) for j in arr if int(j) != i], dtype=int) for i, arr in enumerate(inds)]


train_nb, calib_nb = make_neighbors(train_emb), make_neighbors(calib_emb)
train_idx, train_sim = sv.neighbor_arrays(train_emb, TOP_K)
calib_idx, calib_sim = sv.neighbor_arrays(calib_emb, TOP_K)
clean_y, calib_clean_y = train_df.y.to_numpy(), calib_df.y.to_numpy()


ANNOTATOR_N = 200   # чисті приклади з validation, на яких вчиться слабкий анотатор


def annotator_labels(texts, seed):
    """Мітки слабкого анотатора (TF-IDF + логістична регресія): помилки залежать від тексту."""
    part, _ = train_test_split(val_df, train_size=ANNOTATOR_N, stratify=val_df.y, random_state=seed)
    vec = TfidfVectorizer(sublinear_tf=True, max_features=20000)
    clf = LogisticRegression(C=10.0, max_iter=2000).fit(vec.fit_transform(part.text), part.y)
    return clf.predict(vec.transform(list(texts))).astype(int)


def inject_noise(clean_labels, kind, rate, seed, neighbors, texts=None):
    if kind == 'annotator':   # частка шуму не задається, а виходить фактична
        obs = annotator_labels(texts, seed)
        return obs, (obs != np.asarray(clean_labels, dtype=int)).astype(np.int8)
    rng = np.random.default_rng(seed)
    clean = np.asarray(clean_labels, dtype=int); obs = clean.copy(); n = len(obs)
    chosen = rng.choice(n, size=int(round(rate * n)), replace=False)
    for i in chosen:
        cur = int(clean[i]); possible = [j for j in range(NUM_LABELS) if j != cur]
        if kind == 'symmetric': obs[i] = rng.choice(possible)
        elif kind == 'asymmetric': obs[i] = (cur + 1) % NUM_LABELS
        elif kind == 'semantic':
            near = [j for j in neighbors[i] if clean[j] != cur]
            obs[i] = int(clean[near[0]]) if near else int(rng.choice(possible))
        else: raise ValueError(kind)
    return obs, (obs != clean).astype(np.int8)


# ---------------- навчання ----------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)


class TextDataset(Dataset):
    def __init__(self, texts, y, weights=None):
        self.enc = tokenizer(list(texts), truncation=True, max_length=MAX_LENGTH, padding='max_length', return_tensors='pt')
        self.y = torch.as_tensor(np.asarray(y, dtype=int), dtype=torch.long)
        self.w = torch.as_tensor(np.ones(len(self.y), dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32))

    def __len__(self): return len(self.y)

    def __getitem__(self, i): return {**{k: v[i] for k, v in self.enc.items()}, 'labels': self.y[i], 'weights': self.w[i]}


def model_probs(model, ds):
    model.eval(); res = []
    for b in DataLoader(ds, batch_size=64, shuffle=False):
        inp = {k: v.to(DEVICE) for k, v in b.items() if k not in ('labels', 'weights')}
        with torch.inference_mode():
            res.append(torch.softmax(model(**inp).logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(res, axis=0)


def fit_model(texts, y, seed, epochs, weights=None, collect=False):
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=NUM_LABELS, ignore_mismatched_sizes=True).to(DEVICE)
    ds = TextDataset(texts, y, weights); dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    traces = []; logs = []
    for ep in range(epochs):
        model.train(); losses = []
        for b in dl:
            b = {k: v.to(DEVICE) for k, v in b.items()}
            w = b.pop('weights'); yb = b.pop('labels')
            opt.zero_grad(set_to_none=True)
            per = F.cross_entropy(model(**b).logits, yb, reduction='none')
            loss = (w * per).sum() / w.sum().clamp_min(1e-8)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(float(loss.detach().cpu()))
        logs.append({'epoch': ep + 1, 'train_loss': float(np.mean(losses))})
        if collect: traces.append(model_probs(model, ds))
    return model, (np.stack(traces) if collect else None), pd.DataFrame(logs)


def clf_metrics(y_true, probs):
    p = np.asarray(probs).argmax(1)
    return {'accuracy': float(accuracy_score(y_true, p)), 'macro_f1': float(f1_score(y_true, p, average='macro', zero_division=0)),
            'weighted_f1': float(f1_score(y_true, p, average='weighted', zero_division=0))}


# ---------------- ознаки R0 ----------------
def risk_features(history, y_obs, neighbors):
    y = np.asarray(y_obs, dtype=int); T, n, _ = history.shape; idx = np.arange(n)
    conf = 1 - history[:, idx, y].mean(axis=0)
    dis = 1 - (history.argmax(axis=2) == y[None, :]).mean(axis=0)
    sem = np.asarray([1 - np.mean(y[row[:TOP_K]] == y[i]) for i, row in enumerate(neighbors)])
    last_loss = -np.log(np.clip(history[-1, idx, y], 1e-8, 1))
    margins = []
    for ep in range(T):
        alt = history[ep].copy(); own = alt[idx, y].copy(); alt[idx, y] = -np.inf
        margins.append(alt.max(axis=1) - own)
    return {'C': np.clip(conf, 0, 1), 'D': np.clip(dis, 0, 1), 'S': np.clip(sem, 0, 1), 'loss': last_loss, 'margin_proxy': np.mean(margins, axis=0)}


def risk_from_weights(f, c): return np.clip(c[0] * f['C'] + c[1] * f['D'] + c[2] * f['S'], 0, 1)


def possible_coefficients(step=COEFF_STEP):
    n = round(1 / step)
    return [(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n - i + 1)]


CALIB = {}   # kind -> dict(weights, r4 params)


def calibrate(kind):
    """Калібрування R0 (ваги) і R4 (τ, λmax) на calib; тест і train не використовуються."""
    if kind in CALIB: return CALIB[kind]
    y_obs, flags = inject_noise(calib_clean_y, kind, CALIB_RATE, CALIB_SEED, calib_nb, calib_df.text)
    mdl, hist, _ = fit_model(calib_df.text.tolist(), y_obs, CALIB_SEED + 999, EPOCHS, collect=True); del mdl; free()
    f = risk_features(hist, y_obs, calib_nb)
    cands = possible_coefficients() + [tuple(FIXED_COEFF)]
    trials = [(w, float(average_precision_score(flags, risk_from_weights(f, w)))) for w in cands]
    best = sorted(trials, key=lambda t: (-t[1], t[0][2]))[0]
    r4, rows = sv.tune_r4(f['C'], f['D'], hist, y_obs, flags, calib_idx, calib_sim, NUM_LABELS)
    CALIB[kind] = {'weights': tuple(best[0]), 'ap_r0_calib': best[1], 'tau': r4['tau'], 'lam_max': r4['lam_max'], 'ap_r4_calib': r4['AP_calib'],
                   'r4_grid': rows}
    log('калібрування', kind, 'R0 ваги', best[0], 'AP', round(best[1], 4), '| R4 τ,λ', r4['tau'], r4['lam_max'], 'AP', round(r4['AP_calib'], 4))
    pd.DataFrame(rows).to_csv(ROOT / f'calib_r4_{kind}.csv', index=False)
    return CALIB[kind]


def oof_cleanlab(y_obs, seed):
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    out = np.zeros((len(y_obs), NUM_LABELS), dtype=np.float32)
    for fold, (tr, ho) in enumerate(splitter.split(np.zeros(len(y_obs)), y_obs), 1):
        m, _, _ = fit_model(train_df.text.iloc[tr].tolist(), y_obs[tr], seed + 7000 + fold, EPOCHS)
        out[ho] = model_probs(m, TextDataset(train_df.text.iloc[ho].tolist(), y_obs[ho])); del m; free()
    return 1 - get_label_quality_scores(y_obs, out, method='self_confidence')


def detection_metrics(flags, score, k):
    flags = np.asarray(flags, dtype=int); score = np.asarray(score, dtype=float)
    ch = np.argsort(-score, kind='stable')[:k]; tp = int(flags[ch].sum()); pos = int(flags.sum())
    return {'AP': float(average_precision_score(flags, score)), 'ROC_AUC': float(roc_auc_score(flags, score)),
            'Precision_at_K': tp / k, 'Recall_at_K': tp / pos, 'TP_at_K': tp, 'K': k, 'n_changed': pos}


def build_scores(f, hist, obs, cal, seed, oof):
    n = len(obs); a = sv.reliability(hist, obs)
    w = sv.neighbor_weights(train_sim, cal['tau'])
    s_star = sv.weighted_semantic(obs, train_idx, w, a)
    s_w = sv.weighted_semantic(obs, train_idx, w, None)
    g = sv.consensus(obs, train_idx, w, a, NUM_LABELS)
    sup = sv.alt_class_support(hist, obs, train_idx, w, a)
    dyn = sv.dynamics_risk(f['C'], f['D'])
    sc = {'random': np.random.default_rng(seed + 777).random(n), 'loss': f['loss'], 'margin_proxy': f['margin_proxy'],
          'dynamics_only': dyn, 'semantic_only': f['S'],
          'sem_weighted': s_w, 'sem_weighted_reliable': s_star, 'sem_alt_support': sup,
          'proposed_fixed': risk_from_weights(f, FIXED_COEFF), 'proposed_adaptive': risk_from_weights(f, cal['weights']),
          'r4': sv.r4_score(f['C'], f['D'], s_star, g, cal['lam_max']),
          'cleanlab_oof': oof, 'r5': sv.r5_score(dyn, oof, sup), 'r5_control_margin_oof': sv.r5_control(f['margin_proxy'], oof)}
    return sc


def pick(name, scores, flags, K, seed):
    n = len(flags)
    if name.startswith('random_remove'):
        d = int(name.rsplit('_d', 1)[1]); return np.random.default_rng(seed + 4242 + 101 * d).permutation(n)[:K]
    if name == 'oracle_remove':
        return np.random.default_rng(seed + 989).permutation(np.flatnonzero(flags))[:K]
    key = {'margin_remove': 'margin_proxy', 'r0_fixed_remove': 'proposed_fixed', 'r0_adaptive_remove': 'proposed_adaptive',
           'r4_remove': 'r4', 'r5_remove': 'r5', 'cleanlab_remove': 'cleanlab_oof'}[name]
    return np.argsort(-scores[key], kind='stable')[:K]


STRATEGIES = G.get('STRATEGIES') or ['random_remove_d0', 'random_remove_d1', 'random_remove_d2', 'margin_remove', 'r0_adaptive_remove',
              'r4_remove', 'r5_remove', 'cleanlab_remove', 'oracle_remove']


def run_case(kind, rate, seed, budgets=BUDGETS, strategies=STRATEGIES):
    name = f'{DATASET}_{kind}_rate{rate:.2f}_seed{seed}'; dst = ROOT / name; dst.mkdir(parents=True, exist_ok=True)
    if (dst / '_completed.txt').exists(): log('пропущено', name); return
    t0 = time.time()
    obs, flags = inject_noise(clean_y, kind, rate, seed, train_nb, train_df.text)
    cal = calibrate(kind)
    log('===', name, 'помилок', int(flags.sum()), 'R0', cal['weights'], 'R4', cal['tau'], cal['lam_max'])
    model, hist, logs = fit_model(train_df.text.tolist(), obs, seed, EPOCHS, collect=True)
    test_ds = TextDataset(test_df.text.tolist(), test_df.y.to_numpy()); val_ds = TextDataset(val_df.text.tolist(), val_df.y.to_numpy())
    tp, vp = model_probs(model, test_ds), model_probs(model, val_ds); del model; free()
    base = clf_metrics(test_df.y, tp); base_val = float(f1_score(val_df.y, vp.argmax(1), average='macro', zero_division=0))
    f = risk_features(hist, obs, train_nb)
    oof = oof_cleanlab(obs, seed)
    scores = build_scores(f, hist, obs, cal, seed, oof)
    det = []
    for frac in (0.10, 0.15, 0.20):
        k = max(1, round(len(obs) * frac))
        for m, v in scores.items(): det.append({'dataset': DATASET, 'kind': kind, 'rate': rate, 'seed': seed, 'budget_frac': frac, 'method': m, 'noise_rate': float(flags.mean()), **detection_metrics(flags, v, k)})
    dd = pd.DataFrame(det); dd.to_csv(dst / 'detection.csv', index=False)
    sp = pd.DataFrame({m: v for m, v in scores.items() if m != 'random'}).corr(method='spearman'); sp.to_csv(dst / 'spearman.csv')
    pd.DataFrame({'id': train_df.id, 'original_y': clean_y, 'observed_y': obs, 'corrupted': flags,
                  **{('risk_' + m): v for m, v in scores.items()}}).to_csv(dst / 'scores_with_truth.csv', index=False)
    np.savez_compressed(dst / 'history.npz', history=hist.astype(np.float16), obs=obs, flags=flags, clean=clean_y)
    cls = [{'strategy': 'noisy_baseline', 'budget_frac': 0.0, 'K_requested': 0, 'n_removed': 0, 'n_train': len(obs), 'n_correct_removed': 0,
            'val_macro_f1': base_val, **base}]
    for frac in budgets:
        K = max(1, round(len(obs) * frac))
        for st in strategies:
            picks = pick(st, scores, flags, K, seed); keep = np.ones(len(obs), dtype=bool); keep[picks] = False
            m, _, _ = fit_model(train_df.text.iloc[np.flatnonzero(keep)].tolist(), obs[keep], seed, EPOCHS)
            pr = model_probs(m, test_ds); vpr = model_probs(m, val_ds); del m; free()
            cls.append({'strategy': st, 'budget_frac': frac, 'K_requested': K, 'n_removed': int((~keep).sum()), 'n_train': int(keep.sum()),
                        'n_correct_removed': int((flags[picks] == 0).sum()),
                        'val_macro_f1': float(f1_score(val_df.y, vpr.argmax(1), average='macro', zero_division=0)), **clf_metrics(test_df.y, pr)})
            log('  ', st, 'F1', round(cls[-1]['macro_f1'], 4), 'вилучено правильних', cls[-1]['n_correct_removed'])
    dc = pd.DataFrame(cls)
    for c, v in (('dataset', DATASET), ('kind', kind), ('rate', rate), ('seed', seed)): dc.insert(0, c, v)
    dc.to_csv(dst / 'classification.csv', index=False); logs.to_csv(dst / 'learning_log.csv', index=False)
    (dst / 'config.json').write_text(json.dumps({'dataset': DATASET, 'kind': kind, 'rate': rate, 'seed': seed, 'corpus_seed': CORPUS_SEED, 'calib': {k: v for k, v in cal.items() if k != 'r4_grid'},
                                                 'epochs': EPOCHS, 'max_length': MAX_LENGTH, 'dedup_eval': DEDUP_INFO, 'budgets': list(budgets), 'model': MODEL_ID, 'embedding': EMBEDDING_ID, 'split_stats': SPLIT_STATS,
                                                 'torch': torch.__version__, 'python': platform.python_version()}, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    (dst / '_completed.txt').write_text('ok')
    log('готово', name, f'{(time.time() - t0) / 60:.1f} хв',
        '| AP:', {m: round(float(dd[(dd.budget_frac == 0.15) & (dd.method == m)].AP.iloc[0]), 4) for m in ('margin_proxy', 'proposed_adaptive', 'r4', 'r5', 'cleanlab_oof')})


STATE = {'running': False, 'error': None, 'done': False}


def run_all():
    STATE.update(running=True, error=None, done=False)
    try:
        if SCENARIOS:
            for sc in SCENARIOS: run_case(sc[0], sc[1], sc[2], sc[3] if len(sc) > 3 else BUDGETS)
        else:
            for kind in KINDS:
                for seed in SEEDS: run_case(kind, RATE, seed)
        STATE['done'] = True
    except Exception:
        STATE['error'] = traceback.format_exc(); log('ПОМИЛКА', STATE['error'])
    finally:
        STATE['running'] = False


def start():
    th = threading.Thread(target=run_all, daemon=True); th.start(); return th
