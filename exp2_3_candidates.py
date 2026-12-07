"""Experiment 2 (43 data sets) and Experiment 3 (noise): candidate fuzzy partitions (FN-DBSCAN linear/exponential,
FJP, Bedalli et al. 2025, HDBSCAN soft membership, FCM) and index values (F-DBCV, thresholded DBCV, DCSI,
VIASCKDE, fuzzy silhouette, Bedalli silhouette, Xie-Beni, PC, PE). The Ienco-Bordogna candidates are added by
exp2_3_ienco_bordogna.py.
Usage: python exp2_3_candidates.py 2|3 [number of workers]"""
import sys, os, csv, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fuzzy_density_validity as F
import algorithms_and_indices as A
import algorithms_extra as V
import data_sets as E
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

OUT = os.path.join(HERE, "results")
BENCH = os.path.join(HERE, "data", "benchmark")
L_GRID = 20
BENCH_SETS = ["3-spiral", "aggregation", "compound", "flame", "jain", "pathbased", "smile1", "zelnik1",
              "2sp2glob", "atom", "chainlink", "lsun", "target", "tetra", "twodiamonds", "wingnut",
              "donutcurves"]


def strings_set(seed, noise):
    rng = np.random.default_rng(seed)
    alph = np.array(list("ACGT"))
    protos = ["".join(rng.choice(alph, 20)) for _ in range(3)]
    S, y = [], []
    for c, p in enumerate(protos):
        for _ in range(60):
            s = list(p)
            for _ in range(rng.integers(1, 5)):
                op = rng.integers(3); pos = rng.integers(len(s))
                if op == 0: s[pos] = rng.choice(alph)
                elif op == 1: s.insert(pos, rng.choice(alph))
                elif len(s) > 1: del s[pos]
            S.append("".join(s)); y.append(c)
    for _ in range(int(noise * 180)):
        S.append("".join(rng.choice(alph, 20))); y.append(-1)
    return V.levenshtein_matrix(S), np.array(y)


def datasets_exp2_full():
    out = [(g, n, X, y, rel, None) for (g, n, X, y, rel) in E.datasets_exp2()]
    for nm in BENCH_SETS:
        X, y = V.load_arff(os.path.join(BENCH, nm + ".arff"))
        if len(X) > 1000:
            idx = np.random.default_rng(0).choice(len(X), 1000, replace=False)
            X, y = X[idx], y[idx]
        X = StandardScaler().fit_transform(X)
        out.append(("DBCV benchmark", nm, X, y, False, None))
    for nm in ["glass", "ecoli"]:
        X, y = V.load_arff(os.path.join(BENCH, f"rw_{nm}.arff"))
        out.append(("Real", nm, StandardScaler().fit_transform(X), y, False, None))
    for nf in [0.0, 0.1]:
        D, y = strings_set(7, nf)
        out.append(("Relational", f"strings_Levenshtein_noise{int(nf*100)}", None, y, True, D))
    return out


def candidates(D, X, relational):
    c = A.fn_dbscan_grid(D) + V.fn_dbscan_exp_grid(D) + V.fjp_grid_real(D) + V.bedalli_grid(D)
    if not relational:
        c += A.hdbscan_soft_grid(X)
        c += [(f"FCM c={k}", U) for k in range(2, 11) for U in [A.fcm(X, k)]]
    return c


def safe_dbcv(X, D, lab, relational, m):
    lab = lab.copy()
    for k in np.unique(lab):
        if k >= 0 and (lab == k).sum() < 2:
            lab[lab == k] = -1
    lab = A._relabel(lab)
    if len([k for k in np.unique(lab) if k >= 0]) < 2:
        return np.nan
    import hdbscan.validity as hv
    return hv.validity_index(D, lab, metric="precomputed", d=m) if relational else hv.validity_index(X, lab)


def evaluate(args):
    group, name, X, y, relational, Dg = args
    t0 = time.time()
    if relational:
        D = Dg if Dg is not None else cdist(X, X, metric="cityblock")
        m = A.twonn_dimension(D)
    else:
        D = cdist(X, X); m = X.shape[1]
    T = A.truth_matrix(y)
    rows, seen = [], set()
    for cname, U in candidates(D, X, relational):
        if U.shape[1] < 2:
            continue
        lab_arg = F.defuzzify(U, 0.0)
        if len([k for k in np.unique(lab_arg) if k >= 0]) < 2:
            continue
        key = np.round(U, 6).tobytes()
        if key in seen:
            continue
        seen.add(key)
        r = dict(group=group, dataset=name, n=len(D), candidate=cname, k=U.shape[1], m=m)
        r["FRI"] = A.fuzzy_rand(A.with_noise_column(U), T)
        r["ARI"] = adjusted_rand_score(y, F.defuzzify(U, 0.5))
        r["F_DBCV"] = F.f_dbcv(D, U, m, grid=L_GRID)
        for tau in [0.3, 0.5, 0.7]:
            r[f"DBCV_t{int(tau*10)}"] = safe_dbcv(X, D, A._relabel(F.defuzzify(U, tau)), relational, m)
        lab5 = A._relabel(F.defuzzify(U, 0.5))
        r["DCSI"] = A.dcsi(D, lab5)
        r["VIASCKDE"] = np.nan if relational else V.viasckde_official(X, lab5)
        r["FS"] = F.fuzzy_silhouette_euclid(D, U)
        r["Bedalli_FS"] = V.bedalli_silhouette(D, U)
        xb = np.nan if relational else A.xie_beni(X, U)
        r["neg_XB"] = -xb if np.isfinite(xb) else np.nan
        r["PC"] = V.partition_coefficient(U)
        r["neg_PE"] = V.neg_partition_entropy(U)
        rows.append(r)
    print(f"{group} {name}: n={len(D)}, {len(rows)} candidates, {time.time()-t0:.0f}s", flush=True)
    return rows


if __name__ == "__main__":
    which = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    sets = datasets_exp2_full() if which == "2" else [s + (None,) for s in E.datasets_exp3()]
    sets = sorted(sets, key=lambda s: -(len(s[5]) if s[5] is not None else len(s[2])))
    from multiprocessing import Pool
    with Pool(workers) as p:
        res = p.map(evaluate, sets, chunksize=1)
    allrows = [r for rr in res for r in rr]
    keys = list(allrows[0].keys())
    with open(os.path.join(OUT, f"exp{which}_candidates.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(allrows)
    print("done", len(allrows))
