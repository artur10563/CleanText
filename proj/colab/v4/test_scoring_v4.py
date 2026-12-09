import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoring_v4 as sv  # noqa: E402

rng = np.random.default_rng(0)


def make(n=300, K=4, d=16, T=4):
    centers = rng.normal(size=(K, d))
    y = rng.integers(0, K, n)
    emb = centers[y] + 0.3 * rng.normal(size=(n, d))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    obs = y.copy()
    flip = rng.choice(n, n // 5, replace=False)
    obs[flip] = (obs[flip] + 1) % K
    hist = rng.dirichlet(np.ones(K), size=(T, n))
    return emb, y, obs, hist, K


def test_neighbors_exclude_self_and_sorted():
    emb, *_ = make()
    idx, sim = sv.neighbor_arrays(emb, 10)
    assert idx.shape == (300, 10)
    assert not (idx == np.arange(300)[:, None]).any()
    assert (np.diff(sim, axis=1) <= 1e-6).all()


def test_weights_sum_to_one():
    emb, *_ = make()
    _, sim = sv.neighbor_arrays(emb, 10)
    for tau in (0.05, 0.1, 0.5):
        assert np.allclose(sv.neighbor_weights(sim, tau).sum(1), 1)


def test_scores_in_range_and_shapes():
    emb, y, obs, hist, K = make()
    idx, sim = sv.neighbor_arrays(emb, 10)
    w = sv.neighbor_weights(sim, 0.1)
    a = sv.reliability(hist, obs)
    s = sv.weighted_semantic(obs, idx, w, a)
    g = sv.consensus(obs, idx, w, a, K)
    sup = sv.alt_class_support(hist, obs, idx, w, a)
    for v in (s, g, sup):
        assert v.shape == (300,) and v.min() >= 0 and v.max() <= 1
    C = 1 - a
    D = rng.random(300)
    r4 = sv.r4_score(C, D, s, g, 0.5)
    assert r4.min() >= 0 and r4.max() <= 1


def test_lambda_zero_gives_dynamics():
    C, D = rng.random(100), rng.random(100)
    s, g = rng.random(100), rng.random(100)
    assert np.allclose(sv.r4_score(C, D, s, g, 0.0), sv.dynamics_risk(C, D))


def test_semantic_detects_flips_when_neighbors_clean():
    emb, y, obs, hist, K = make(600)
    idx, sim = sv.neighbor_arrays(emb, 10)
    w = sv.neighbor_weights(sim, 0.1)
    s = sv.weighted_semantic(obs, idx, w)
    flags = (obs != y)
    assert s[flags].mean() > s[~flags].mean() + 0.2


def test_rank01_ties_and_range():
    r = sv.rank01(np.array([1, 1, 2, 3]))
    assert r[0] == r[1] and r[0] < r[2] < r[3] and r.min() >= 0 and r.max() == 1


def test_r5_and_control_shapes():
    a, b, c = rng.random(50), rng.random(50), rng.random(50)
    assert sv.r5_score(a, b, c).shape == (50,)
    assert np.allclose(sv.r5_control(a, b), (sv.rank01(a) + sv.rank01(b)) / 2)
