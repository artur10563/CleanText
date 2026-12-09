"""Тести R4 і R5: ручні розрахунки, властивості та рівність із заміороженою реалізацією colab/v4/scoring_v4.py."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cleantext import r4r5

FROZEN = Path(__file__).resolve().parents[1] / "colab" / "v4" / "scoring_v4.py"


def frozen():
    spec = importlib.util.spec_from_file_location("scoring_v4_frozen", FROZEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic(n=60, k=3, t=4, seed=0):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, k, n)
    emb = rng.normal(size=(n, 8)) + 3 * np.eye(k, 8)[y_true]
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    y_obs = y_true.copy()
    flip = rng.choice(n, n // 5, replace=False)
    y_obs[flip] = (y_obs[flip] + 1) % k
    history = rng.dirichlet(np.ones(k), size=(t, n))
    history[:, np.arange(n), y_true] += 1.0
    history /= history.sum(axis=2, keepdims=True)
    oof = rng.random(n)
    return history, y_obs, emb, oof, flip


def test_rank01_ties_and_range():
    assert r4r5.rank01([3, 1, 2]) == pytest.approx([1.0, 0.0, 0.5])
    assert r4r5.rank01([1, 1, 2]) == pytest.approx([0.25, 0.25, 1.0])


def test_neighbor_arrays_excludes_self_and_sorted():
    emb = np.array([[1, 0], [0.99, 0.14], [0, 1], [0.1, 0.99]], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    idx, sim = r4r5.neighbor_arrays(emb, k=2)
    assert all(i not in idx[i] for i in range(4))
    assert idx[0, 0] == 1 and idx[2, 0] == 3
    assert (np.diff(sim, axis=1) <= 1e-6).all()


def test_neighbor_weights_sum_to_one():
    w = r4r5.neighbor_weights(np.array([[0.9, 0.5, 0.1]]), tau=0.1)
    assert w.sum() == pytest.approx(1.0) and w[0, 0] > w[0, 1] > w[0, 2]


def test_weighted_semantic_hand_computed():
    y = np.array([0, 0, 1])
    nb = np.array([[1, 2], [0, 2], [0, 1]])
    w = np.full((3, 2), 0.5)
    s = r4r5.weighted_semantic(y, nb, w)
    assert s == pytest.approx([0.5, 0.5, 1.0], abs=1e-4)


def test_r4_lambda_zero_is_dynamics():
    c, d = np.array([0.2, 0.8]), np.array([0.0, 1.0])
    r = r4r5.r4_score(c, d, np.array([1.0, 1.0]), np.array([1.0, 1.0]), lam_max=0.0)
    assert r == pytest.approx(r4r5.dynamics_risk(c, d))


def test_scores_use_no_truth_and_are_finite():
    history, y_obs, emb, oof, _ = synthetic()
    out = r4r5.r4_r5_scores(history, y_obs, emb, oof, tau=0.1, lam_max=0.5, k=5)
    for name in ("r4", "r5"):
        assert out[name].shape == (60,) and np.isfinite(out[name]).all()
    assert out["r5"].min() >= 0 and out["r5"].max() <= 1


def test_r4_r5_detect_flipped_labels_better_than_random():
    from sklearn.metrics import average_precision_score
    history, y_obs, emb, oof, flip = synthetic(n=300, seed=3)
    flags = np.zeros(300, dtype=int)
    flags[flip] = 1
    out = r4r5.r4_r5_scores(history, y_obs, emb, oof, tau=0.1, lam_max=0.5, k=10)
    assert average_precision_score(flags, out["r4"]) > flags.mean() * 2


def test_matches_frozen_implementation():
    sv = frozen()
    history, y_obs, emb, oof, flags = synthetic(n=80, seed=5)
    nb_idx, nb_sim = sv.neighbor_arrays(emb, 5)
    a = sv.reliability(history, y_obs)
    w = sv.neighbor_weights(nb_sim, 0.2)
    c = np.clip(1 - history[:, np.arange(80), y_obs].mean(axis=0), 0, 1)
    d = np.clip(1 - (history.argmax(axis=2) == y_obs[None, :]).mean(axis=0), 0, 1)
    s_star = sv.weighted_semantic(y_obs, nb_idx, w, a)
    g = sv.consensus(y_obs, nb_idx, w, a, 3)
    sup = sv.alt_class_support(history, y_obs, nb_idx, w, a)
    expected_r4 = sv.r4_score(c, d, s_star, g, 0.75)
    expected_r5 = sv.r5_score(sv.dynamics_risk(c, d), oof, sup)
    out = r4r5.r4_r5_scores(history, y_obs, emb, oof, tau=0.2, lam_max=0.75, k=5)
    np.testing.assert_allclose(out["r4"], expected_r4, rtol=0, atol=1e-12)
    np.testing.assert_allclose(out["r5"], expected_r5, rtol=0, atol=1e-12)
