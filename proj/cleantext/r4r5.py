"""Методи R4 і R5 (крок 16): семантична поправка до динамічної оцінки та ранговий ансамбль.

Перенесено без змін логіки з colab/v4/scoring_v4.py (заморожено тегом step16-frozen-v1);
рівність результатів перевіряє tests/test_r4_r5.py.

R4: зважені за косинусною подібністю сусіди, надійність міток сусідів, адаптивний внесок семантики λᵢ = λmax·gᵢ.
R5: усереднення рангів трьох незалежних свідчень: динаміка (C, D), OOF (Cleanlab), підтримка сусідами альтернативного класу.
R5_control: усереднення рангів margin і OOF (контроль: чи виграш R5 не зумовлено лише ансамблем без семантики).
Усі функції приймають лише спостережувані мітки; істина про штучну заміну тут недоступна.
"""
from __future__ import annotations

import numpy as np

FIXED_COEFF = (0.45, 0.35, 0.20)


def neighbor_arrays(emb, k=10):
    """Індекси k найближчих сусідів (без самого тексту) і їхні косинусні подібності (вектори нормовані)."""
    emb = np.asarray(emb, dtype=np.float32)
    n = len(emb)
    k = min(k, n - 1)
    idx = np.empty((n, k), dtype=np.int64)
    sim = np.empty((n, k), dtype=np.float32)
    step = 1024
    for a in range(0, n, step):
        block = emb[a:a + step] @ emb.T
        for r in range(block.shape[0]):
            block[r, a + r] = -np.inf          # сам текст не є сусідом
        part = np.argpartition(-block, k - 1, axis=1)[:, :k]
        rows = np.arange(block.shape[0])[:, None]
        order = np.argsort(-block[rows, part], axis=1)
        top = part[rows, order]
        idx[a:a + step] = top
        sim[a:a + step] = block[rows, top]
    return idx, sim


def neighbor_weights(sim, tau):
    z = sim / max(tau, 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    w = np.exp(z)
    return w / w.sum(axis=1, keepdims=True)


def reliability(history, y_obs):
    """aⱼ: середня за епохами ймовірність спостережуваної мітки тексту."""
    n = history.shape[1]
    return history[:, np.arange(n), y_obs].mean(axis=0)


def weighted_semantic(y_obs, nb_idx, w, a=None, eps=1e-6):
    """S⁽ʷ⁾ (a=None) або S⁽*⁾ (з надійністю сусідів)."""
    same = (y_obs[nb_idx] == y_obs[:, None]).astype(np.float64)
    wa = w if a is None else w * a[nb_idx]
    return np.clip(1.0 - (wa * same).sum(axis=1) / (wa.sum(axis=1) + eps), 0.0, 1.0)


def consensus(y_obs, nb_idx, w, a, num_labels):
    """gᵢ ∈ [0,1]: наскільки сусіди одностайні (частка найбільшого класу у зваженій надійній масі, зведена до [0,1])."""
    n = len(y_obs)
    mass = np.zeros((n, num_labels))
    wa = w * a[nb_idx]
    labs = y_obs[nb_idx]
    for c in range(num_labels):
        mass[:, c] = (wa * (labs == c)).sum(axis=1)
    share = mass.max(axis=1) / (mass.sum(axis=1) + 1e-9)
    return np.clip((share - 1.0 / num_labels) / (1.0 - 1.0 / num_labels), 0.0, 1.0)


def alt_class_support(history, y_obs, nb_idx, w, a):
    """Частка зваженої надійної маси сусідів, що підтримують альтернативний клас, який передбачає модель (0, якщо модель згодна з міткою)."""
    yhat = history.mean(axis=0).argmax(axis=1)
    wa = w * a[nb_idx]
    sup = (wa * (y_obs[nb_idx] == yhat[:, None])).sum(axis=1) / (wa.sum(axis=1) + 1e-9)
    return np.where(yhat != y_obs, sup, 0.0)


def dynamics_risk(C, D, coeff=FIXED_COEFF):
    s = coeff[0] + coeff[1]
    return (coeff[0] * C + coeff[1] * D) / s


def r4_score(C, D, s_star, g, lam_max, coeff=FIXED_COEFF):
    lam = np.clip(lam_max * g, 0.0, 1.0)
    return (1.0 - lam) * dynamics_risk(C, D, coeff) + lam * s_star


def rank01(x):
    """Ранги, зведені до [0,1] (середній ранг для однакових значень)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x))
    # середній ранг для збігів
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    return ranks / max(len(x) - 1, 1)


def r5_score(dyn, oof, sem_alt):
    return (rank01(dyn) + rank01(oof) + rank01(sem_alt)) / 3.0


def r5_control(margin, oof):
    return (rank01(margin) + rank01(oof)) / 2.0


def tune_r4(C, D, hist, y_obs, flags, nb_idx, nb_sim, num_labels,
            taus=(0.05, 0.1, 0.2), lams=(0.25, 0.5, 0.75)):
    """Підбір (τ, λmax) за AP на калібрувальній вибірці зі штучним шумом. Використовується лише calib."""
    from sklearn.metrics import average_precision_score
    a = reliability(hist, y_obs)
    rows = []
    for tau in taus:
        w = neighbor_weights(nb_sim, tau)
        s_star = weighted_semantic(y_obs, nb_idx, w, a)
        g = consensus(y_obs, nb_idx, w, a, num_labels)
        for lam in lams:
            ap = float(average_precision_score(flags, r4_score(C, D, s_star, g, lam)))
            rows.append({"tau": tau, "lam_max": lam, "AP_calib": ap})
    best = max(rows, key=lambda r: (r["AP_calib"], -r["lam_max"]))
    return best, rows


def r4_r5_scores(history, y_obs, emb, oof, tau, lam_max, k=10, coeff=FIXED_COEFF):
    """Оцінки ризику R4 і R5 з траєкторії навчання.

    history: (T, N, K) ймовірності класів після кожної епохи; y_obs: спостережувані мітки;
    emb: нормовані вектори текстів (N, d); oof: оцінки Cleanlab OOF (1 − self-confidence), довжини N;
    tau, lam_max: параметри R4, підібрані на калібрувальній вибірці (tune_r4).
    Повертає словник {"r4", "r5", "sem_reliable", "sem_alt_support", "dynamics"}; вищий бал – ймовірніша помилка мітки.
    """
    history = np.asarray(history, dtype=np.float64)
    y_obs = np.asarray(y_obs, dtype=int)
    num_labels = history.shape[2]
    n = history.shape[1]
    ix = np.arange(n)
    c = np.clip(1 - history[:, ix, y_obs].mean(axis=0), 0, 1)
    d = np.clip(1 - (history.argmax(axis=2) == y_obs[None, :]).mean(axis=0), 0, 1)
    nb_idx, nb_sim = neighbor_arrays(emb, k)
    a = reliability(history, y_obs)
    w = neighbor_weights(nb_sim, tau)
    s_star = weighted_semantic(y_obs, nb_idx, w, a)
    g = consensus(y_obs, nb_idx, w, a, num_labels)
    sup = alt_class_support(history, y_obs, nb_idx, w, a)
    dyn = dynamics_risk(c, d, coeff)
    return {"r4": r4_score(c, d, s_star, g, lam_max, coeff), "r5": r5_score(dyn, np.asarray(oof, dtype=float), sup),
            "sem_reliable": s_star, "sem_alt_support": sup, "dynamics": dyn}
