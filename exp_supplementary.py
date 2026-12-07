"""Supplementary experiments: (a) MST ties: row-order test and count of structural ties (Experiment 1, Fig. 2),
(c) bridge experiment (Experiment 4, Fig. 4), (d) exact-integral values for Example 1, (e) large-n timing (Experiment 5).
Usage: python exp_supplementary.py acde"""
import sys, os, csv, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fuzzy_density_validity as F
import algorithms_and_indices as A
from scipy.spatial.distance import cdist
from sklearn import datasets
from sklearn.cluster import DBSCAN, KMeans
import hdbscan, hdbscan.validity as hv
import data_sets as E
def make_bridge(seed, n=300, nb=12, noise=0.05):
    rng = np.random.default_rng(seed)
    X, y = datasets.make_moons(n, noise=noise, random_state=seed)
    up, lo = X[y == 0], X[y == 1]
    tip = up[np.argmax(up[:, 0])]
    tgt = lo[np.argmin(np.linalg.norm(lo - tip, axis=1))]
    t = np.linspace(0, 1, nb + 2)[1:-1]
    B = tip + t[:, None] * (tgt - tip) + rng.normal(0, 0.01, (nb, 2))
    Xall = np.vstack([X, B])
    yall = np.concatenate([y, -np.ones(nb, int)])
    # argmax label: a bridge point goes to the nearest moon
    dB = cdist(B, X)
    near = y[np.argmin(dB, axis=1)]
    return Xall, yall, near

def U_family(y, near, t, shared):
    n = len(y); U = np.zeros((n, 2))
    U[y == 0, 0] = 1; U[y == 1, 1] = 1
    b = np.where(y < 0)[0]
    U[b, near] = t
    if shared:
        U[b, 1 - near] = 1 - t
    return U


OUT = os.path.join(HERE, "results")
part = sys.argv[1] if len(sys.argv) > 1 else "acde"


def crisp_sets():
    S = []
    for kind in ["moons", "circles", "vardens"]:
        for nf in [0.0, 0.1, 0.2]:
            X, y = E.synth2d(kind, nf, 1)
            S.append((f"{kind}_noise{int(nf*100)}", X, y))
    X, y = datasets.make_blobs(300, centers=4, n_features=5, random_state=5)
    S.append(("blobs5d", X, y))
    return S


def partitions(X, y):
    P = [("ground truth", y.copy())]
    P.append(("HDBSCAN", hdbscan.HDBSCAN(min_cluster_size=10).fit(X).labels_))
    P.append(("DBSCAN", DBSCAN(eps=np.median(A.knn_dist(cdist(X, X), 5)) * 2, min_samples=5).fit(X).labels_))
    P.append(("KMeans", KMeans(len(set(y) - {-1}), n_init=10, random_state=0).fit(X).labels_))
    return [(n, A._relabel(l)) for n, l in P if len(set(l) - {-1}) >= 2]


if "a" in part:
    rows, tie = [], []
    for nm, X, y in crisp_sets():
        for pn, lab in partitions(X, y):
            ok = np.array([(lab == k).sum() >= 2 if k >= 0 else True for k in lab])
            lab = np.where(ok, lab, -1); lab = A._relabel(lab)
            base = hv.validity_index(X, lab)
            vals = []
            for s in range(20):
                p = np.random.default_rng(s).permutation(len(X))
                vals.append(hv.validity_index(X[p], lab[p]))
            vals = np.array(vals)
            rows.append(dict(dataset=nm, partition=pn, DBCV_original_order=base, min=vals.min(), max=vals.max(),
                             range=vals.max() - vals.min(), std=vals.std()))
            # structural ties: how many MST edges equal the core distance of an end point
            D = cdist(X, X)
            for k in set(lab) - {-1}:
                idx = np.where(lab == k)[0]
                w = np.zeros(len(X)); w[idx] = 1
                c = F.weighted_core_distance(D, w, X.shape[1])[idx]
                Dj = D[np.ix_(idx, idx)]
                mr = np.maximum(Dj, np.maximum(c[:, None], c[None, :])); np.fill_diagonal(mr, 0)
                e = F.prim_mst(mr)
                a, b = e[:, 0].astype(int), e[:, 1].astype(int)
                eq = np.isclose(e[:, 2], np.maximum(c[a], c[b]))
                tie.append(dict(dataset=nm, partition=pn, cluster=k, size=len(idx), edges=len(e),
                                equal_to_core_distance=int(eq.sum())))
        print(nm, "a done", flush=True)
    for fn, R in [("exp1_row_order.csv", rows), ("exp1_mst_ties.csv", tie)]:
        with open(os.path.join(OUT, fn), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(R[0])); w.writeheader(); w.writerows(R)

if "c" in part:
    ts = [0.51, 0.55, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
    rows = []
    for seed in range(10):
        X, y, near = make_bridge(seed)
        D = cdist(X, X); m = 2
        for shared in [True, False]:
            for t in ts:
                U = U_family(y, near, t, shared)
                rows.append(dict(seed=seed, family="shared" if shared else "noisy", t=t,
                                 F_DBCV=F.f_dbcv(D, U, m), DBCV_argmax=hv.validity_index(X, F.defuzzify(U, 0.0))))
        lab = y.copy(); U = F.crisp_to_U(lab)
        rows.append(dict(seed=seed, family="crisp_noise", t=0.0, F_DBCV=F.f_dbcv(D, U, m),
                         DBCV_argmax=hv.validity_index(X, lab)))
    with open(os.path.join(OUT, "exp4_bridge.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    import pandas as pd
    df = pd.DataFrame(rows)
    txt = df.groupby(["family", "t"])[["F_DBCV", "DBCV_argmax"]].agg(["mean", "std"]).round(3).to_string()
    open(os.path.join(OUT, "exp4_bridge_summary.txt"), "w").write(txt); print(txt, flush=True)

if "d" in part:
    X, y, near = make_bridge(0)
    D = cdist(X, X)
    U1 = U_family(y, near, 0.95, True); U2 = U_family(y, near, 0.55, True)
    l1, l2 = F.defuzzify(U1, 0.0), F.defuzzify(U2, 0.0)
    txt = (f"identical argmax labels: {np.array_equal(l1, l2)}\n"
           f"DBCV(argmax) U1={hv.validity_index(X, l1):.6f} U2={hv.validity_index(X, l2):.6f}\n"
           f"F-DBCV exact integral U1={F.f_dbcv(D, U1, 2):.6f} U2={F.f_dbcv(D, U2, 2):.6f}\n"
           f"coverage U1={F.coverage(U1):.6f} U2={F.coverage(U2):.6f}\n")
    open(os.path.join(OUT, "example1.txt"), "w").write(txt); print(txt, flush=True)

if "e" in part:
    rt = []
    for n in [1000, 2000, 5000, 10000]:
        X, y = datasets.make_moons(n, noise=0.06, random_state=0)
        D = cdist(X, X)
        lab, U = A.fn_dbscan(D, 3 * np.median(A.knn_dist(D, 5)), 5.0)
        r = dict(n=n)
        t0 = time.time(); F.f_dbcv(D, U, 2, grid=20); r["F_DBCV_L20_s"] = time.time() - t0
        t0 = time.time(); hv.validity_index(X, A._relabel(F.defuzzify(U, 0.5))); r["DBCV_hdbscan_s"] = time.time() - t0
        rt.append(r); print(r, flush=True)
        del D
    with open(os.path.join(OUT, "exp5_runtime.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rt[0])); w.writeheader(); w.writerows(rt)
