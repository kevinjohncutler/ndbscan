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
above that, where a stencil grows too large. With the tree, step 3 is one walk of
the tree against itself, which visits each pair of nearby cells once.

## Speed

Milliseconds against `dbscan` 1.0.0, both with all threads (`bench/bench.py`), on
an Apple M1 Ultra (20 cores; the middle of 3 rounds of the median of 9 runs) and an
AMD Threadripper PRO 3995WX (64 cores, 128 threads; the mean of 2 rounds):

| Data | Points | ndbscan, M1 | dbscan, M1 | ndbscan, TR | dbscan, TR |
|---|---|---|---|---|---|
| Dense piles, 2D | 300,000 | 4.5 | 8.9 | 10.7 | 21.1 |
| Dense piles, 3D | 1,500,000 | 17.0 | 48.3 | 43.8 | 115.9 |
| Dense piles, 4D | 1,500,000 | 65.2 | 113.0 | 69.7 | 156.1 |
| Dense piles, 5D | 1,000,000 | 184.1 | 224.1 | 125.8 | 188.4 |
| Clusters with noise, 2D | 1,000,000 | 12.6 | 38.4 | 31.2 | 60.8 |
| Clusters with noise, 3D | 1,000,000 | 73.2 | 162.4 | 75.0 | 178.5 |
| Clusters with noise, 4D | 1,000,000 | 242.9 | 276.4 | 159.9 | 257.8 |
| Clusters with noise, 5D | 500,000 | 107.9 | 94.7 | 82.3 | 114.6 |
| Clusters with noise, 6D | 500,000 | 106.3 | 120.7 | 92.5 | 142.3 |
| Clusters with noise, 8D | 300,000 | 69.5 | 69.2 | 60.3 | 93.5 |
| Uniform, 2D | 1,000,000 | 27.7 | 89.4 | 42.0 | 124.3 |
| Uniform, 3D | 1,000,000 | 89.2 | 221.7 | 83.6 | 229.8 |
| Uniform, 4D | 500,000 | 159.3 | 220.7 | 130.4 | 166.3 |
| Uniform, 5D | 500,000 | 326.7 | 292.8 | 212.6 | 208.4 |
| Uniform, 6D | 300,000 | 411.2 | 772.0 | 229.0 | 390.0 |

"Dense piles" are shaped like the converged pixel positions that
[Omnipose](https://github.com/kevinjohncutler/omnipose) clusters: thousands of points
within a pixel of each other.

ndbscan is faster on every set but three: on the M1 Ultra `dbscan` 1.0.0 is about
10% faster on the 5D clusters and uniform 5D sets and even on the 8D clusters, and
on the Threadripper the two are even on uniform 5D. `dbscan`'s neighbor search skips
cells that can hold neighbors (in 5D it searches 1,093 of the 3,903 it needs), which
saves time and gives wrong results whenever a skipped cell holds a neighbor: from 3
dimensions up its results differ from scikit-learn on most of these sets, for
example 2,417 wrong core points and 822 clusters instead of 814 on the 4D clusters
above.

## Building from source

```bash
pip install -e ".[test,compare]"
pytest tests
```

The tests compare against a brute-force reference, scikit-learn, scipy, and (in 2D)
the `dbscan` package, and run every check with each neighbor search method.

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
