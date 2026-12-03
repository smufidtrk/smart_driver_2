"""Re-run the package's audited hidden-tag test for one layout and compare with the saved verify_all.json.
  cd zircon_zone_model/zircon_zone_model/run && python ../../../analysis/spotcheck_layout.py data_wall_middle_lib [--six]"""
import json, os, sys
import concurrent.futures as cf
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.getcwd(), "..", "code"))
import verify_all as V


def job(a):
    return V.hidden(*a)


if __name__ == "__main__":
    d = sys.argv[1]; six = "--six" in sys.argv
    with cf.ProcessPoolExecutor(max_workers=5) as ex:
        res = list(ex.map(job, [(d, six, s) for s in range(5)]))
    saved = [r for r in json.load(open(os.path.join("results", "verify_all.json")))
             if r["kind"] == "hidden" and r["d"] == d and r["six"] == six]
    for name, R in (("re-run", res), ("saved", saved)):
        pt = [r["res"]["model"][0] / r["res"]["model"][1] for r in R]
        ps = [r["res"]["model"][2] / r["res"]["model"][3] for r in R]
        print(f"{name:7s} per tag {100 * np.mean(pt):5.1f}%  per scan {100 * np.mean(ps):5.1f}%  by seed {[round(100 * x) for x in pt]}")
