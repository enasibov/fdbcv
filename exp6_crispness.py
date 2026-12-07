"""Experiment 6: evaluation with fuzziness decoupled from structure.
On every Experiment 2 data set with coordinates, crisp structural candidates (ground truth, K-means,
single/average/Ward linkage, DBSCAN, HDBSCAN) are generated. Each candidate is given at three crispness levels
by the same fuzzification operator: crisp (PC = 1) and PC = 0.90, 0.75 (beta chosen by bisection). Hence
(A) PC is constant among candidates of the same level, and (B) over all levels together crispness is
independent of structural quality (every structure appears at all three levels).
Fuzzification: r_ij = distance from x_i to the nearest point of C_j / median 5-NN distance; u_ij ∝ exp(-beta r_ij);
rows of noise-labelled points are multiplied by 0.5 (noise degree 0.5).
Usage: python exp6_crispness.py [workers]"""
import sys, os, csv, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fuzzy_density_validity as F
import algorithms_and_indices as A
import algorithms_extra as V
import exp2_3_candidates as R3
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import adjusted_rand_score

OUT = os.path.join(HERE, "results")
LEVELS = [1.0, 0.90, 0.75]


def structural_candidates(X, D, y):
    out = [("ground truth", y.copy())]
    for k in range(2, 9):
        out.append((f"KMeans k={k}", KMeans(k, n_init=10, random_state=0).fit_predict(X)))
    for link in ["single", "average", "ward"]:
        for k in range(2, 7):
            out.append((f"{link} k={k}", AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(X)))
    s = np.median(np.sort(D, axis=1)[:, 5])
    for f in [1.0, 1.5, 2.0, 3.0]:
        for mp in [5, 10]:
            out.append((f"DBSCAN eps={f}x mp={mp}", DBSCAN(eps=f * s, min_samples=mp, metric="precomputed").fit_predict(D)))
    import hdbscan
    for mcs in [5, 10, 20, 40]:
        out.append((f"HDBSCAN mcs={mcs}", hdbscan.HDBSCAN(min_cluster_size=mcs).fit_predict(X)))
    res, keys = [], []
    for nm, lab in out:
        lab = A._relabel(np.asarray(lab))
        if len([k for k in np.unique(lab) if k >= 0]) < 2:
            continue
        if any(adjusted_rand_score(lab, l2) > 0.999999 and ((lab < 0) == (l2 < 0)).all() for l2 in keys):
            continue
        keys.append(lab); res.append((nm, lab))
    return res


def fuzzify(D, lab, target_pc, scale, nu=0.5):
    ks = [k for k in np.unique(lab) if k >= 0]
    n = len(lab)
    Rm = np.zeros((n, len(ks)))
    for j, k in enumerate(ks):
        idx = np.where(lab == k)[0]
        Dj = D[:, idx].copy()
        Dj[idx, np.arange(len(idx))] = np.inf
        Rm[:, j] = Dj.min(axis=1) / scale
    noise = lab < 0

    def make(beta):
        E = np.exp(-beta * (Rm - Rm.min(axis=1, keepdims=True)))
        U = E / E.sum(axis=1, keepdims=True)
        U[noise] *= nu
        return U
    if target_pc >= 1.0:
        U = np.zeros((n, len(ks))); U[np.where(~noise)[0], lab[~noise]] = 1.0
        return U
    lo, hi = -4.0, 4.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if V.partition_coefficient(make(10 ** mid)) < target_pc:
            lo = mid
        else:
            hi = mid
    return make(10 ** ((lo + hi) / 2))


def evaluate(args):
    group, name, X, y, rel, Dg = args
    t0 = time.time()
    D = cdist(X, X); m = X.shape[1]; n = len(D)
    T = A.truth_matrix(y)
    scale = np.median(np.sort(D, axis=1)[:, 5])
    rows = []
    for cname, lab in structural_candidates(X, D, y):
        ari_s = adjusted_rand_score(y, lab)
        for lev in LEVELS:
            U = fuzzify(D, lab, lev, scale)
            if len(np.unique(U.argmax(axis=1)[U.max(axis=1) > 0])) < 2:
                continue
            r = dict(group=group, dataset=name, candidate=cname, level=lev, n=n)
            r["ARI_structure"] = ari_s
            r["FRI"] = A.fuzzy_rand(A.with_noise_column(U), T)
            lab5 = A._relabel(F.defuzzify(U, 0.5))
            r["ARI"] = adjusted_rand_score(y, lab5)
            r["F_DBCV"] = F.f_dbcv(D, U, m, grid=20)
            r["DBCV_t5"] = R3.safe_dbcv(X, D, lab5, False, m)
            r["DBCV_argmax"] = R3.safe_dbcv(X, D, A._relabel(F.defuzzify(U, 0.0)), False, m)
            r["FS"] = _safe(F.fuzzy_silhouette_euclid, D, U)
            r["Bedalli_FS"] = V.bedalli_silhouette(D, U)
            r["VIASCKDE"] = V.viasckde_official(X, lab5)
            r["PC"] = V.partition_coefficient(U)
            r["neg_PE"] = V.neg_partition_entropy(U)
            r["cov"] = F.coverage(U)
            rows.append(r)
    print(f"{group} {name}: n={n}, {len(rows)} candidates, {time.time()-t0:.0f}s", flush=True)
    return rows


def _safe(f, *a):
    try:
        return f(*a)
    except Exception:
        return np.nan


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    sets = [s for s in R3.datasets_exp2_full() if not s[4]]
    if os.environ.get("ONLY"):
        sets = [s for s in sets if s[1] in os.environ["ONLY"].split(",")]
    sets = sorted(sets, key=lambda s: -len(s[2]))
    from multiprocessing import Pool
    with Pool(workers) as p:
        res = p.map(evaluate, sets, chunksize=1)
    allrows = [r for rr in res for r in rr]
    with open(os.path.join(OUT, os.environ.get("OUTNAME", "exp6_candidates.csv")), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(allrows[0].keys())); w.writeheader(); w.writerows(allrows)
    print("done", len(allrows))
