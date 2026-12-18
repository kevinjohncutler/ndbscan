"""Properties any correct DBSCAN must have, checked where brute force is too slow."""
import sys
import threading
import time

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
    use_index(monkeypatch, request.param)
    return request.param


def blobs(n, d, seed, centers=40, spread=0.5, box=30.0, noise=0.1):
    rng = np.random.default_rng(seed)
    c = rng.uniform(0, box, (centers, d))
    x = c[rng.integers(0, centers, n)] + rng.normal(0, spread, (n, d))
    x[: int(n * noise)] = rng.uniform(0, box, (int(n * noise), d))
    return x


def same_partition(a, b):
    """Equal up to renaming the clusters (noise must stay noise)."""
    if not np.array_equal(a == -1, b == -1):
        return False
    pairs = np.unique(np.stack([a, b]), axis=1)
    return len(pairs.T) == len(np.unique(a)) == len(np.unique(b))


@pytest.mark.parametrize("d", [2, 3, 5])
def test_structure_at_scale(d, index):
    """Core points have min_samples neighbors, neighboring core points share a cluster,
    border points join a cluster of a core neighbor, and noise has no core neighbor."""
    spatial = pytest.importorskip("scipy.spatial")
    X = blobs(40_000, d, seed=d)
    eps, m = 0.3 * np.sqrt(d), 8
    labels, core = ndbscan.DBSCAN(X, eps, m)
    nbrs = spatial.cKDTree(X).query_ball_point(X, eps * (1 - 1e-9))
    nbrs_out = spatial.cKDTree(X).query_ball_point(X, eps * (1 + 1e-9))
    for i in np.random.default_rng(0).choice(len(X), 4000, replace=False):
        inner, outer = np.array(nbrs[i]), np.array(nbrs_out[i])
        if len(inner) >= m:
            assert core[i]
        if len(outer) < m:
            assert not core[i]
        core_inner = inner[core[inner]]
        if core[i]:
            assert (labels[core_inner] == labels[i]).all()
        elif len(core_inner):
            assert labels[i] in set(labels[outer[core[outer]]])
        if not core[i] and not core[outer].any():
            assert labels[i] == -1
    # Labels are 0..k-1, numbered by the lowest-index core point of each cluster.
    k = labels.max() + 1
    assert set(np.unique(labels)) <= set(range(-1, k))
    firsts = [np.flatnonzero((labels == c) & core)[0] for c in range(k)]
    assert firsts == sorted(firsts)


@pytest.mark.parametrize("d", [2, 3, 4, 6])
def test_permutation_invariance(d, index):
    X = blobs(30_000, d, seed=10 + d)
    eps = 0.3 * np.sqrt(d)
    labels, core = ndbscan.DBSCAN(X, eps, 6)
    perm = np.random.default_rng(1).permutation(len(X))
    labels_p, core_p = ndbscan.DBSCAN(X[perm], eps, 6)
    np.testing.assert_array_equal(core_p, core[perm])
    core_pts = core[perm]
    assert same_partition(labels_p[core_pts], labels[perm][core_pts])


@pytest.mark.parametrize("d", [2, 3, 5])
def test_power_of_two_scaling_and_shift(d, index):
    # Scaling by a power of two and shifting by small integers are exact in float64,
    # so results must be identical, numbering included.
    X = blobs(20_000, d, seed=20 + d)
    eps = 0.3 * np.sqrt(d)
    ref = ndbscan.DBSCAN(X, eps, 6)
    for scale, shift in [(4.0, 0.0), (0.125, 0.0), (1.0, 64.0), (2.0, -1024.0)]:
        out = ndbscan.DBSCAN(X * scale + shift, eps * scale, 6)
        np.testing.assert_array_equal(out[1], ref[1])
        np.testing.assert_array_equal(out[0], ref[0])


def test_float32_matches_float64_of_same_values(index):
    X = blobs(30_000, 3, seed=3).astype(np.float32)
    a = ndbscan.DBSCAN(X, 0.5, 6)
    b = ndbscan.DBSCAN(X.astype(np.float64), 0.5, 6)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_repeated_calls_identical(index):
    X = blobs(50_000, 3, seed=4)
    first = ndbscan.DBSCAN(X, 0.5, 6)
    for _ in range(5):
        out = ndbscan.DBSCAN(X, 0.5, 6)
        np.testing.assert_array_equal(out[0], first[0])
        np.testing.assert_array_equal(out[1], first[1])


@pytest.mark.parametrize("n_threads", [1, 2, 3, 7, 64])
def test_thread_counts(n_threads):
    X = blobs(100_000, 3, seed=5)
    ref = ndbscan.DBSCAN(X, 0.4, 6, n_threads=1)
    out = ndbscan.DBSCAN(X, 0.4, 6, n_threads=n_threads)
    np.testing.assert_array_equal(out[0], ref[0])
    np.testing.assert_array_equal(out[1], ref[1])


def test_thread_environment_variable(monkeypatch):
    X = blobs(50_000, 2, seed=6)
    ref = ndbscan.DBSCAN(X, 0.3, 6, n_threads=1)
    for value in ("1", "3", "not a number"):
        monkeypatch.setenv("NDBSCAN_NUM_THREADS", value)
        out = ndbscan.DBSCAN(X, 0.3, 6)
        np.testing.assert_array_equal(out[0], ref[0])


def test_concurrent_callers():
    # Calls from several Python threads at once (one shares the pool, the others
    # get their own) give the same answers as serial calls.
    inputs = [blobs(30_000, d, seed=30 + d) for d in (2, 3, 4, 6)]
    refs = [ndbscan.DBSCAN(x, 0.3 * np.sqrt(x.shape[1]), 6) for x in inputs]
    errors = []

    def worker(k):
        try:
            for _ in range(10):
                x, r = inputs[k % 4], refs[k % 4]
                out = ndbscan.DBSCAN(x, 0.3 * np.sqrt(x.shape[1]), 6)
                if not (np.array_equal(out[0], r[0]) and np.array_equal(out[1], r[1])):
                    errors.append(k)
        except Exception as e:  # pragma: no cover
            errors.append(repr(e))

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


@pytest.mark.skipif(sys.platform == "win32", reason="resource module is POSIX only")
def test_idle_threads_do_not_spin():
    import resource

    X = blobs(200_000, 3, seed=7)
    ndbscan.DBSCAN(X, 0.4, 6, n_threads=8)
    before = resource.getrusage(resource.RUSAGE_SELF)
    time.sleep(1.0)
    after = resource.getrusage(resource.RUSAGE_SELF)
    used = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    assert used < 0.2, f"{used:.2f} s of CPU while idle"


def test_matches_dbscan_package_in_2d(tmp_path):
    # dbscan 1.0.0 is correct in 2D (its neighbor search misses cells from 3D up). It
    # runs in a subprocess: its threads keep spinning after a call.
    import importlib.util
    import subprocess

    if importlib.util.find_spec("dbscan") is None:
        pytest.skip("dbscan is not installed")
    X = blobs(100_000, 2, seed=8)
    np.save(tmp_path / "x.npy", X)
    code = (
        "import sys, numpy as np, dbscan; x = np.load(sys.argv[1]); "
        "l, c = dbscan.DBSCAN(x, eps=0.3, min_samples=8); np.savez(sys.argv[2], l=l, c=c)"
    )
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "x.npy"), str(tmp_path / "r.npz")], check=True)
    b = np.load(tmp_path / "r.npz")
    a = ndbscan.DBSCAN(X, 0.3, 8)
    np.testing.assert_array_equal(a[1], b["c"])
    assert same_partition(a[0][a[1]], b["l"][a[1]])


@pytest.mark.parametrize("d", [16, 20, 33, 64])
def test_many_dimensions(d):
    # Above 8 dimensions the engine reads the dimension at run time.
    from test_ndbscan import reference

    rng = np.random.default_rng(d)
    c = rng.uniform(0, 10, (5, d))
    X = c[rng.integers(0, 5, 800)] + rng.normal(0, 0.05, (800, d))
    eps = 0.05 * np.sqrt(2 * d)  # about the typical distance within a blob
    for m in (3, 10):
        labels, core = ndbscan.DBSCAN(X, eps, m)
        ref_labels, ref_core = reference(X, eps, m)
        np.testing.assert_array_equal(core, ref_core)
        np.testing.assert_array_equal(labels, ref_labels)


def test_extremes():
    rng = np.random.default_rng(9)
    X = rng.uniform(0, 1, (5000, 3))
    labels, core = ndbscan.DBSCAN(X, 100.0, 5)  # everything in one cluster
    assert core.all() and (labels == 0).all()
    labels, core = ndbscan.DBSCAN(X, 1e-6, 2)  # everything noise
    assert not core.any() and (labels == -1).all()
    labels, core = ndbscan.DBSCAN(X, 1e-6, 1)  # every point its own cluster
    assert core.all() and len(np.unique(labels)) == len(X)
    labels, core = ndbscan.DBSCAN(X, 0.1, 10**9)  # min_samples above n
    assert not core.any() and (labels == -1).all()
    same = np.zeros((100_000, 2))  # one dense cell
    labels, core = ndbscan.DBSCAN(same, 1.0, 5)
    assert core.all() and (labels == 0).all()


def test_input_conversion():
    rng = np.random.default_rng(10)
    X = rng.uniform(0, 10, (3000, 2))
    ref = ndbscan.DBSCAN(X, 0.4, 5)
    for variant in (
        np.asfortranarray(X),
        X.tolist(),
        np.concatenate([X, X], 1)[:, ::2],  # strided view
    ):
        np.testing.assert_array_equal(ndbscan.DBSCAN(variant, 0.4, 5)[0], ref[0])
    Xi = (X * 100).astype(np.int32)  # integers convert to float64
    np.testing.assert_array_equal(ndbscan.DBSCAN(Xi, 40, 5)[0], ndbscan.DBSCAN(Xi.astype(np.float64), 40, 5)[0])
    Xh = X.astype(np.float16)
    np.testing.assert_array_equal(ndbscan.DBSCAN(Xh, 0.4, 5)[0], ndbscan.DBSCAN(Xh.astype(np.float64), 0.4, 5)[0])


@pytest.mark.parametrize(
    "X, eps, m, kw",
    [
        (np.zeros((5, 2)), -1.0, 5, {}),
        (np.zeros((5, 2)), np.inf, 5, {}),
        (np.zeros((5, 2)), np.nan, 5, {}),
        (np.zeros((5, 2)), 1.0, -3, {}),
        (np.zeros((5, 2)), 1.0, 5, {"n_threads": -1}),
        (np.zeros((5, 0)), 1.0, 5, {}),
        (np.zeros((5, 65)), 1.0, 5, {}),
        (np.zeros((2, 3, 4)), 1.0, 5, {}),
        (np.array([[0.0, np.inf]]), 1.0, 1, {}),
        (np.array([[1e300, 0.0], [-1e300, 0.0]]), 1e-300, 1, {}),  # grid too fine
    ],
)
def test_invalid_input(X, eps, m, kw):
    with pytest.raises(ValueError):
        ndbscan.DBSCAN(X, eps, m, **kw)


def test_result_types_and_shapes():
    labels, core = ndbscan.DBSCAN(np.random.default_rng(0).random((100, 4)), 0.3, 3)
    assert labels.shape == core.shape == (100,)
    assert labels.dtype == np.int32 and core.dtype == np.bool_
    assert labels.flags.c_contiguous and core.flags.c_contiguous
