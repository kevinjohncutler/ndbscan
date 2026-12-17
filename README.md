# ndbscan

[![Tests](https://github.com/kevinjohncutler/ndbscan/actions/workflows/tests.yml/badge.svg)](https://github.com/kevinjohncutler/ndbscan/actions/workflows/tests.yml)
[![Build wheels](https://github.com/kevinjohncutler/ndbscan/actions/workflows/build_wheels.yml/badge.svg)](https://github.com/kevinjohncutler/ndbscan/actions/workflows/build_wheels.yml)

Exact, parallel DBSCAN for points in any number of dimensions, with wheels for
Linux, macOS, and Windows.

```python
from ndbscan import DBSCAN

labels, core_samples_mask = DBSCAN(X, eps=0.3, min_samples=10)
```

`X` has shape `(n_points, n_dims)`, float32 or float64 (other types are converted to
float64). `labels` is int32: -1 for noise, and 0, 1, ... for clusters.
`core_samples_mask` is a bool array. The call is the same as the `dbscan` package's,
so `from ndbscan import DBSCAN` replaces `from dbscan import DBSCAN`.

## What you get

- **The same answer as scikit-learn.** Core points and clusters match
  `sklearn.cluster.DBSCAN` exactly, and clusters are numbered the same way (by their
  lowest-index core point). The one freedom DBSCAN leaves, a border point within
  `eps` of two clusters, goes to the cluster of its nearest core point.
- **Results that do not depend on the thread count.**
- **Every dimension.** Compiled for 1 to 8 dimensions, any other count at run time.
- **Idle threads that sleep.** Nothing spins after a call returns.

`n_threads=` sets the thread count for one call; the `NDBSCAN_NUM_THREADS`
environment variable sets the default (all cores otherwise).

## How it works

The algorithm is the grid method of Wang, Gu, and Shun
([SIGMOD 2020](https://doi.org/10.1145/3318464.3380582)), whose
[dbscan](https://github.com/wangyiqiu/dbscan-python) package this project started
from. Space is cut into cells of side just under `eps / sqrt(d)`, so that any two
points in a cell are neighbors:

1. Points are grouped by cell with a parallel radix sort of integer cell keys.
2. A cell with at least `min_samples` points is all core points. In the other cells,
   each point counts its neighbors in the cells that can hold any, nearest cells
   first, and stops at `min_samples`.
3. Cells with core points are joined by a lock-free union-find when some pair of
   their core points is within `eps`.
4. Each remaining point joins the cluster of its nearest core point within `eps`, or
   stays noise.

Neighbor cells come from a stencil of cell offsets (rows of cells, one hash lookup
per row) in up to 4 dimensions, and from a tree over the cells' bounding boxes
above that, where a stencil grows too large.

## Speed

Milliseconds on an Apple M1 Ultra (20 cores), median of 5 runs, against `dbscan`
1.0.0 with all threads (`bench/bench.py`):

| Data | Points | ndbscan | dbscan 1.0.0 |
|---|---|---|---|
| Dense piles, 2D | 300,000 | 7.3 | 9.7 |
| Dense piles, 3D | 1,500,000 | 17.3 | 67.8 |
| Dense piles, 4D | 1,500,000 | 66.1 | 116.5 |
| Clusters with noise, 2D | 1,000,000 | 12.7 | 38.4 |
| Clusters with noise, 3D | 1,000,000 | 72.8 | 163.9 |
| Clusters with noise, 4D | 1,000,000 | 264.4 | 276.3 |
| Clusters with noise, 6D | 500,000 | 107.8 | 122.3 |
| Clusters with noise, 8D | 300,000 | 70.0 | 70.9 |
| Uniform, 2D | 1,000,000 | 27.8 | 103.9 |
| Uniform, 3D | 1,000,000 | 91.0 | 226.0 |
| Uniform, 6D | 300,000 | 479.2 | 769.2 |

"Dense piles" are shaped like the converged pixel positions that
[Omnipose](https://github.com/kevinjohncutler/omnipose) clusters: thousands of points
within a pixel of each other.

In 3 or more dimensions `dbscan` 1.0.0 also returns different results from
scikit-learn, for example 2,417 wrong core points and 822 clusters instead of 814
on the 4D set above: its neighbor search misses some cells that can hold neighbors.

## Building from source

```bash
pip install -e ".[test,compare]"
pytest tests
```

The tests compare against a brute-force reference, scikit-learn, scipy, and (in 2D)
the `dbscan` package, and run every check with each neighbor index.

A C++17 compiler is needed. `NDBSCAN_MARCH=native` tunes a source build for the
machine it is built on.

## License and citation

MIT. If you use this in a publication, please cite the algorithm's paper:

    @inproceedings{wang2020theoretically,
      author = {Wang, Yiqiu and Gu, Yan and Shun, Julian},
      title = {Theoretically-Efficient and Practical Parallel DBSCAN},
      year = {2020},
      publisher = {Association for Computing Machinery},
      doi = {10.1145/3318464.3380582},
      booktitle = {Proceedings of the 2020 ACM SIGMOD International Conference on Management of Data},
      pages = {2555--2571},
    }
