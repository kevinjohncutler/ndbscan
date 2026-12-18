"""Time DBSCAN implementations on the same inputs.

    python bench/bench.py                       # every implementation, every case
    python bench/bench.py --impl ndbscan --case omni3d

Each implementation runs in its own process (dbscan 1.0.0 and the patched upstream
build share the module name). Results print as a Markdown table and are saved
as JSON in $NDBSCAN_BENCH_OUT (default ~/.cache/ndbscan-bench).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Results stay off the repository (it may live on a synced network drive).
OUT = Path(os.environ.get("NDBSCAN_BENCH_OUT", Path.home() / ".cache" / "ndbscan-bench"))

# name: (kind, d, n, eps, min_samples)
CASES = {
    "omni2d": ("omni", 2, 300_000, math.sqrt(2), 5),
    "omni3d": ("omni", 3, 1_500_000, math.sqrt(2), 5),
    "omni4d": ("omni", 4, 1_500_000, math.sqrt(2), 5),
    "omni5d": ("omni", 5, 1_000_000, math.sqrt(2), 5),
    "blobs2d": ("blobs", 2, 1_000_000, None, 10),
    "blobs3d": ("blobs", 3, 1_000_000, None, 10),
    "blobs4d": ("blobs", 4, 1_000_000, None, 10),
    "blobs5d": ("blobs", 5, 500_000, None, 10),
    "blobs6d": ("blobs", 6, 500_000, None, 10),
    "blobs8d": ("blobs", 8, 300_000, None, 10),
    "uniform2d": ("uniform", 2, 1_000_000, None, 10),
    "uniform3d": ("uniform", 3, 1_000_000, None, 10),
    "uniform4d": ("uniform", 4, 500_000, None, 10),
    "uniform5d": ("uniform", 5, 500_000, None, 10),
    "uniform6d": ("uniform", 6, 300_000, None, 10),
}

IMPLS = ["ndbscan", "dbscan", "dbscan_pr", "sklearn"]


def make(case):
    kind, d, n, eps, m = CASES[case]
    rng = np.random.default_rng(zlib.crc32(case.encode()))
    if kind == "omni":  # converged flow endpoints: dense piles, a pixel or so wide
        cells = n // 1000
        centers = rng.uniform(0, 40 * cells ** (1 / d), (cells, d))
        X = centers[rng.integers(0, cells, n)] + rng.normal(0, 0.5, (n, d))
        X = X.astype(np.float32)
    elif kind == "blobs":  # gaussian clusters with 10% uniform noise
        k = 200
        box = 100.0
        centers = rng.uniform(0, box, (k, d))
        X = centers[rng.integers(0, k, n)] + rng.normal(0, 1.0, (n, d))
        X[: n // 10] = rng.uniform(0, box, (n // 10, d))
        eps = 0.25 * math.sqrt(d)
    else:  # uniform, eps for about 15 neighbors per point
        X = rng.uniform(0, 1, (n, d))
        ball = math.pi ** (d / 2) / math.gamma(d / 2 + 1)
        eps = (15 / (n * ball)) ** (1 / d)
    return np.ascontiguousarray(X), eps, m


def worker(impl, case, repeats):
    X, eps, m = make(case)
    if impl == "ndbscan":
        import ndbscan

        run = lambda: ndbscan.DBSCAN(X, eps, m)
    elif impl in ("dbscan", "dbscan_pr"):
        if impl == "dbscan_pr":
            sys.path.insert(0, os.environ["DBSCAN_PR_PATH"])
        import dbscan

        Xd = X.astype(np.float64)  # the package's own input type
        run = lambda: dbscan.DBSCAN(Xd, eps=eps, min_samples=m)
    else:
        from sklearn.cluster import DBSCAN

        Xd = X.astype(np.float64)
        repeats = 1

        def run():
            fit = DBSCAN(eps=eps, min_samples=m, n_jobs=-1).fit(Xd)
            core = np.zeros(len(Xd), bool)
            core[fit.core_sample_indices_] = True
            return fit.labels_, core

    labels, core = run()  # warm-up, and the result to compare
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        run()
        times.append(time.perf_counter() - t)
    out = OUT / f"{impl}_{case}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, labels=labels, core=core)
    print(json.dumps({"impl": impl, "case": case, "s": float(np.median(times)),
                      "clusters": int(labels.max() + 1), "core": int(core.sum())}))


def same_partition(a, b):
    """Same clusters up to renumbering, comparing core points only."""
    pairs = np.unique(np.stack([a, b]), axis=1)
    return len(pairs.T) == len(np.unique(a)) == len(np.unique(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default=",".join(IMPLS))
    ap.add_argument("--case", default=",".join(CASES))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--sklearn-max", type=int, default=500_000, help="skip scikit-learn above this size")
    a = ap.parse_args()
    if a.worker:
        worker(a.impl, a.case, a.repeats)
        return
    rows = []
    for case in a.case.split(","):
        for impl in a.impl.split(","):
            if impl == "sklearn" and CASES[case][2] > a.sklearn_max:
                continue
            p = subprocess.run([sys.executable, __file__, "--worker", "--impl", impl, "--case", case,
                                "--repeats", str(a.repeats)], capture_output=True, text=True)
            line = [l for l in p.stdout.splitlines() if l.startswith("{")]
            if not line:
                print(f"{impl} {case} failed:\n{p.stderr[-2000:]}", file=sys.stderr)
                continue
            r = json.loads(line[-1])
            rows.append(r)
            print(f"  {case:10s} {impl:10s} {r['s'] * 1000:9.1f} ms  clusters {r['clusters']}", flush=True)
    # agreement with ndbscan
    res = OUT
    for r in rows:
        if r["impl"] == "ndbscan":
            continue
        a_ = np.load(res / f"ndbscan_{r['case']}.npz")
        b_ = np.load(res / f"{r['impl']}_{r['case']}.npz")
        core_same = bool((a_["core"] == b_["core"]).all())
        part = same_partition(a_["labels"][a_["core"]], b_["labels"][a_["core"]]) if core_same else False
        r["agrees"] = core_same and part
    json.dump(rows, open(OUT / "bench.json", "w"), indent=1)
    impls = [i for i in a.impl.split(",")]
    print("\n| case | " + " | ".join(impls) + " | speedup vs dbscan 1.0.0 |")
    print("|---|" + "---|" * (len(impls) + 1))
    for case in a.case.split(","):
        by = {r["impl"]: r for r in rows if r["case"] == case}
        cells = []
        for i in impls:
            if i in by:
                mark = "" if i == "ndbscan" or by[i].get("agrees", True) else " (differs)"
                cells.append(f"{by[i]['s'] * 1000:.1f} ms{mark}")
            else:
                cells.append("")
        sp = f"{by['dbscan']['s'] / by['ndbscan']['s']:.1f}x" if "dbscan" in by and "ndbscan" in by else ""
        print(f"| {case} | " + " | ".join(cells) + f" | {sp} |")


if __name__ == "__main__":
    main()
