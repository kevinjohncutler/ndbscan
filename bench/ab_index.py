"""Time the neighbor indexes against each other on bench.py's cases, interleaved in one
process (CASES=omni3d,blobs4d to choose), and check that they agree."""
import sys, os, time, numpy as np
sys.argv = ["x"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench, ndbscan
cases = os.environ.get("CASES", ",".join(bench.CASES)).split(",")
print("| case | stencil | trie | tree |\n|---|---|---|---|")
for case in cases:
    X, eps, m = bench.make(case)
    modes = ["stencil", "trie", "tree"] if bench.CASES[case][1] <= 4 else ["trie", "tree"]
    times = {k: [] for k in modes}
    ref = None
    for rep in range(5):
        for k in modes:
            os.environ["NDBSCAN_INDEX"] = k
            t = time.perf_counter(); out = ndbscan.DBSCAN(X, eps, m); dt = time.perf_counter() - t
            if rep: times[k].append(dt)
            if ref is None: ref = out
            else: assert (out[0] == ref[0]).all() and (out[1] == ref[1]).all(), (case, k)
    cell = lambda k: f"{1000*np.median(times[k]):.1f} ms" if k in times else ""
    print(f"| {case} | {cell('stencil')} | {cell('trie')} | {cell('tree')} |", flush=True)
