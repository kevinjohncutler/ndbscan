"""Print the time of each phase (NDBSCAN_TIMING) for bench.py's cases: CASES=omni3d,blobs5d."""
import sys, os, time
sys.argv = ["x"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench, ndbscan
for case in os.environ["CASES"].split(","):
    X, eps, m = bench.make(case)
    ndbscan.DBSCAN(X, eps, m)
    print(case, flush=True); os.environ["NDBSCAN_TIMING"] = "1"
    t = time.perf_counter(); ndbscan.DBSCAN(X, eps, m); print(f"  total {1000*(time.perf_counter()-t):.1f} ms", flush=True)
