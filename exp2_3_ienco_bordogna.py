"""Adds the Ienco and Bordogna (2018) candidates to Experiments 2 and 3.
Only the new candidates are evaluated; since the indices of a candidate do not depend on the other
candidates, the result equals a full re-run. The output is appended to the existing CSV.
Usage: python exp2_3_ienco_bordogna.py 2|3 [workers]"""
import sys, os, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import exp2_3_candidates as R
import data_sets as E
import algorithms_extra as V

R.candidates = lambda D, X, relational: V.ib_grid(D)

if __name__ == "__main__":
    which = sys.argv[1]; workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    sets = R.datasets_exp2_full() if which == "2" else [s + (None,) for s in E.datasets_exp3()]
    sets = sorted(sets, key=lambda s: -(len(s[5]) if s[5] is not None else len(s[2])))
    from multiprocessing import Pool
    with Pool(workers) as p:
        res = p.map(R.evaluate, sets, chunksize=1)
    new = [r for rr in res for r in rr]
    path = os.path.join(R.OUT, f"exp{which}_candidates.csv")
    with open(path) as fh:
        old = [r for r in csv.DictReader(fh) if not r["candidate"].startswith("IB-")]
        keys = list(old[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(old); w.writerows(new)
    print("added", len(new), "total", len(old) + len(new))
