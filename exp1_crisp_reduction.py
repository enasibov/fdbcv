"""Experiment 1: F-DBCV = DBCV on crisp partitions (crisp reduction) and the effect of different valid MST choices.
Usage: python exp1_crisp_reduction.py"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fuzzy_density_validity import f_dbcv, crisp_to_U
from scipy.spatial.distance import cdist
from sklearn import datasets
from sklearn.cluster import DBSCAN, KMeans, HDBSCAN
import hdbscan.validity as hv

rng = np.random.default_rng(0)

def add_noise(X, frac, rng):
    k = int(frac * len(X))
    lo, hi = X.min(0), X.max(0)
    return np.vstack([X, rng.uniform(lo, hi, size=(k, X.shape[1]))])

def make_sets():
    out = {}
    for nf in [0.0, 0.1, 0.2]:
        X, _ = datasets.make_moons(300, noise=0.06, random_state=1)
        out[f"moons_noise{int(nf*100)}"] = add_noise(X, nf, rng)
        X, _ = datasets.make_circles(300, noise=0.05, factor=0.45, random_state=2)
        out[f"circles_noise{int(nf*100)}"] = add_noise(X, nf, rng)
        X, _ = datasets.make_blobs(300, centers=[[0, 0], [4, 0], [2, 3.5]],
                                   cluster_std=[0.3, 0.8, 0.5], random_state=3)
        out[f"blobs_vardens_noise{int(nf*100)}"] = add_noise(X, nf, rng)
    X, _ = datasets.make_blobs(250, centers=4, n_features=5, random_state=4)
    out["blobs_5d"] = X
    return out

rows = []
for name, X in make_sets().items():
    D = cdist(X, X); m = X.shape[1]
    labelings = {}
    for eps in [0.1, 0.15, 0.2, 0.3]:
        labelings[f"DBSCAN eps={eps}"] = DBSCAN(eps=eps * (3 if "5d" in name or "blobs" in name else 1),
                                                min_samples=5).fit_predict(X)
    for mcs in [10, 25]:
        labelings[f"HDBSCAN mcs={mcs}"] = HDBSCAN(min_cluster_size=mcs).fit_predict(X)
    for k in [2, 3, 4]:
        labelings[f"KMeans k={k}"] = KMeans(k, n_init=5, random_state=0).fit_predict(X)
    for lname, lab in labelings.items():
        ks = [k for k in np.unique(lab) if k >= 0]
        if len(ks) < 2:
            continue
        lab = lab.copy()
        # relabel to 0..K-1 (hdbscan.validity expects this)
        remap = {k: i for i, k in enumerate(ks)}; remap[-1] = -1
        lab = np.array([remap[v] for v in lab])
        U = crisp_to_U(lab)
        t0 = time.time(); ours = f_dbcv(D, U, m, mst="hdbscan"); t_ours = time.time() - t0
        ours_lex = f_dbcv(D, U, m, mst="lex"); ours_prim = f_dbcv(D, U, m, mst="prim")
        t0 = time.time(); ref = hv.validity_index(X, lab); t_ref = time.time() - t0
        rows.append(dict(dataset=name, partition=lname, k=len(ks), noise_rate=float((lab < 0).mean()),
                         F_DBCV_hdbscanMST=ours, DBCV_hdbscan=ref, abs_diff=abs(ours - ref),
                         F_DBCV_lex=ours_lex, F_DBCV_prim=ours_prim,
                         MST_tie_spread=max(ours_lex, ours_prim, ref) - min(ours_lex, ours_prim, ref),
                         time_FDBCV_s=t_ours, time_DBCV_s=t_ref))

import csv
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "exp1_crisp_reduction.csv")
with open(path, "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
diff = np.array([r["abs_diff"] for r in rows])
print(f"number of cases: {len(rows)}")
print(f"F-DBCV vs hdbscan DBCV: max |diff| = {diff.max():.3e}, median = {np.median(diff):.3e}")
spread = np.array([r["MST_tie_spread"] for r in rows])
print(f"Same DBCV definition, different valid MST choice: max spread = {spread.max():.3f}, median = {np.median(spread):.3f}, cases > 0.01 = {(spread>0.01).sum()}/{len(spread)}")
worst = sorted(rows, key=lambda r: -r["abs_diff"])[:5]
for r in worst:
    print(r["dataset"], r["partition"], round(r["F_DBCV_hdbscanMST"], 6), round(r["DBCV_hdbscan"], 6))
print("Largest MST spread:")
for r in sorted(rows, key=lambda r: -r["MST_tie_spread"])[:5]:
    print(" ", r["dataset"], r["partition"], "hdbscan", round(r["DBCV_hdbscan"],3), "lex", round(r["F_DBCV_lex"],3), "prim", round(r["F_DBCV_prim"],3))
