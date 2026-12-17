"""Exact parallel DBSCAN for points in any number of dimensions.

``DBSCAN(X, eps, min_samples)`` returns ``(labels, core_samples_mask)`` with the
same meaning as the ``dbscan`` package and as scikit-learn's ``DBSCAN``:
``labels`` is int32, -1 for noise and 0, 1, ... for clusters numbered in order of
their lowest-index core point; ``core_samples_mask`` is a bool array.
"""
from __future__ import annotations

import numpy as np

from ._backend import dbscan_f32, dbscan_f64

try:
    from importlib.metadata import version as _version

    __version__ = _version("ndbscan")
except Exception:  # running from a source tree that was never installed
    __version__ = "0+unknown"

__all__ = ["DBSCAN", "__version__"]


def DBSCAN(X, eps: float = 0.5, min_samples: int = 5, *, n_threads: int | None = None):
    """Cluster points with DBSCAN (Euclidean distance).

    Parameters
    ----------
    X : array of shape (n_points, n_dims)
        Point coordinates. float32 and float64 are used as they are; other types
        are converted to float64.
    eps : float
        Two points are neighbors when their distance is at most eps.
    min_samples : int
        A point is a core point when it has at least this many neighbors,
        itself included.
    n_threads : int, optional
        Threads to use. Defaults to the environment variable NDBSCAN_NUM_THREADS,
        or else every core.

    Returns
    -------
    labels : int32 array of shape (n_points,)
        Cluster of each point, -1 for noise.
    core_samples_mask : bool array of shape (n_points,)
        Whether each point is a core point.

    A border point within eps of core points of more than one cluster joins the
    cluster of the nearest of them (scikit-learn takes whichever cluster reached it
    first). Everything else matches scikit-learn exactly.
    """
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X must have shape (n_points, n_dims), got {X.shape}")
    if X.dtype == np.float32:
        run = dbscan_f32
    else:
        run = dbscan_f64
        X = X.astype(np.float64, copy=False)
    X = np.ascontiguousarray(X)
    threads = 0 if n_threads is None else int(n_threads)
    if threads < 0:
        raise ValueError("n_threads must be positive")
    return run(X, float(eps), int(min_samples), threads)
