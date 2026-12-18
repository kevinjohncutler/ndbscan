import numpy as np
import pytest

import ndbscan

# Neighbor index, and with the tree how core cells are joined (NDBSCAN_CONNECT). The
# default index is a fixed rule by dimension; tests run every method.
INDEXES = ["stencil", "tree-search", "tree-walk"]


def use_index(monkeypatch, name):
    index, _, connect = name.partition("-")
    monkeypatch.setenv("NDBSCAN_INDEX", index)
    if connect:
        monkeypatch.setenv("NDBSCAN_CONNECT", connect)
    else:
        monkeypatch.delenv("NDBSCAN_CONNECT", raising=False)


@pytest.fixture(params=INDEXES)
def index(request, monkeypatch):
    """Run the test with each neighbor search method (the default is a fixed rule by dimension)."""
    use_index(monkeypatch, request.param)
    return request.param


def reference(X, eps, min_samples):
    """Brute-force DBSCAN with ndbscan's conventions, for small inputs.

    Neighbors: squared distance (summed in float64 over the axes in order) at most
    eps**2. Clusters are numbered by their lowest-index core point; a border point
    joins the cluster of its nearest core point, ties to the lower label.
    """
    X = np.asarray(X, np.float64)
    n = len(X)
    d2 = np.zeros((n, n))
    for k in range(X.shape[1]):
        d2 += (X[:, None, k] - X[None, :, k]) ** 2
    near = d2 <= eps * eps
    core = near.sum(1) >= min_samples
    labels = np.full(n, -1, np.int32)
    k = 0
    for i in range(n):
        if not core[i] or labels[i] >= 0:
            continue
        labels[i] = k
        stack = [i]
        while stack:
            p = stack.pop()
            for q in np.flatnonzero(near[p] & core):
                if labels[q] < 0:
                    labels[q] = k
                    stack.append(q)
        k += 1
    for i in np.flatnonzero(~core):
        cand = np.flatnonzero(near[i] & core)
        if len(cand):
            best = min(cand, key=lambda q: (d2[i, q], labels[q]))
            labels[i] = labels[best]
    return labels, core


def blobs(n, d, rng, centers=6, spread=0.6, box=10.0):
    c = rng.uniform(0, box, (centers, d))
    x = c[rng.integers(0, centers, n)] + rng.normal(0, spread, (n, d))
    noise = rng.uniform(-1, box + 1, (n // 10, d))
    return np.concatenate([x, noise])


def check(X, eps, min_samples, **kw):
    labels, core = ndbscan.DBSCAN(X, eps, min_samples, **kw)
    ref_labels, ref_core = reference(X, eps, min_samples)
    assert labels.dtype == np.int32 and core.dtype == np.bool_
    np.testing.assert_array_equal(core, ref_core)
    np.testing.assert_array_equal(labels, ref_labels)
    return labels, core


@pytest.mark.parametrize("d", [1, 2, 3, 4, 5, 6, 8, 9, 12])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_matches_reference(d, dtype, index):
    rng = np.random.default_rng(d)
    X = blobs(600, d, rng).astype(dtype)
    eps = 0.5 * np.sqrt(d)
    for min_samples in (1, 4, 12):
        check(X, eps, min_samples)


@pytest.mark.parametrize("d", [2, 3, 4, 6])
def test_lattice_ties(d, index):
    # Points exactly eps apart: the boundary case of the neighbor test.
    side = {2: 12, 3: 6, 4: 4, 6: 3}[d]
    grid = np.stack(np.meshgrid(*[np.arange(side)] * d, indexing="ij"), -1).reshape(-1, d)
    X = grid[np.random.default_rng(0).permutation(len(grid))].astype(np.float64)
    for eps in (1.0, np.sqrt(2.0), np.sqrt(3.0)):
        for m in (2, 3, 5, 2 * d + 1):
            check(X, eps, m)
            check(X.astype(np.float32), eps, m)


def test_offset_and_scale(index):
    rng = np.random.default_rng(3)
    X = blobs(500, 3, rng)
    for shift, scale in [(0, 1), (-1e4, 1), (1e6, 1), (0, 1e-3), (5e3, 1e3)]:
        check(X * scale + shift, 0.7 * scale, 5)


def test_dense_clusters_like_omnipose(index):
    # Converged flow endpoints: thousands of points piled within a pixel.
    rng = np.random.default_rng(4)
    for d in (2, 3):
        c = rng.uniform(0, 40, (30, d))
        X = c[rng.integers(0, 30, 1500)] + rng.normal(0, 0.3, (1500, d))
        check(X.astype(np.float32), np.sqrt(2), 5)


def test_threads_do_not_change_results(index):
    rng = np.random.default_rng(5)
    for d in (2, 3, 5):
        X = blobs(200_000, d, rng, centers=200, spread=0.3, box=60)
        one = ndbscan.DBSCAN(X, 0.4, 5, n_threads=1)
        many = ndbscan.DBSCAN(X, 0.4, 5, n_threads=8)
        np.testing.assert_array_equal(one[0], many[0])
        np.testing.assert_array_equal(one[1], many[1])


def test_matches_sklearn_core_points():
    sklearn = pytest.importorskip("sklearn.cluster")
    rng = np.random.default_rng(6)
    for d in (2, 3, 4, 7):
        X = blobs(5000, d, rng, centers=20, spread=0.4, box=20)
        eps = 0.35 * np.sqrt(d)
        labels, core = ndbscan.DBSCAN(X, eps, 6)
        sk = sklearn.DBSCAN(eps=eps, min_samples=6).fit(X)
        sk_core = np.zeros(len(X), bool)
        sk_core[sk.core_sample_indices_] = True
        np.testing.assert_array_equal(core, sk_core)
        np.testing.assert_array_equal(labels[core], sk.labels_[core])
        np.testing.assert_array_equal(labels == -1, sk.labels_ == -1)


def test_edge_cases(index):
    empty = ndbscan.DBSCAN(np.zeros((0, 3)), 1.0, 5)
    assert empty[0].shape == (0,) and empty[1].shape == (0,)
    check(np.zeros((1, 2)), 1.0, 1)
    check(np.zeros((1, 2)), 1.0, 2)
    check(np.zeros((50, 3)), 1e-9, 10)  # identical points
    check(np.c_[np.arange(30.0), np.zeros(30)], 1.0, 3)  # a line
    with pytest.raises(ValueError):
        ndbscan.DBSCAN(np.zeros((3, 2)), 0.0, 5)
    with pytest.raises(ValueError):
        ndbscan.DBSCAN(np.zeros((3, 2)), 1.0, 0)
    with pytest.raises(ValueError):
        ndbscan.DBSCAN(np.array([[0.0, np.nan]]), 1.0, 1)
    with pytest.raises(ValueError):
        ndbscan.DBSCAN(np.zeros(3), 1.0, 1)


def test_input_types():
    rng = np.random.default_rng(7)
    X = blobs(300, 2, rng)
    ref = ndbscan.DBSCAN(X, 0.5, 5)
    for variant in (X.tolist(), np.asfortranarray(X), X[::1], (X * 1000).astype(np.int64) / 1000):
        out = ndbscan.DBSCAN(np.asarray(variant), 0.5, 5)
        np.testing.assert_array_equal(out[0], ref[0])
    np.testing.assert_array_equal(ndbscan.DBSCAN(X[::2], 0.5, 5)[0], ndbscan.DBSCAN(X[::2].copy(), 0.5, 5)[0])


def test_indexes_agree_at_scale(monkeypatch):
    # Every index gives identical results on inputs too large for the brute-force
    # reference (a border point beside a cell's core points once exposed a tree bug).
    rng = np.random.default_rng(8)
    for d in (2, 3, 4, 5):
        X = blobs(300_000, d, rng, centers=300, spread=0.5, box=80)
        eps = 0.25 * np.sqrt(d)
        outs = []
        for index in INDEXES:
            use_index(monkeypatch, index)
            outs.append(ndbscan.DBSCAN(X, eps, 10))
        for out in outs[1:]:
            np.testing.assert_array_equal(out[1], outs[0][1])
            np.testing.assert_array_equal(out[0], outs[0][0])
