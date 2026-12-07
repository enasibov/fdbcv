"""Experiment 2, additional analyses.
The Experiment 2 candidates are regenerated (same as exp2_3_candidates + exp2_3_ienco_bordogna) and for each candidate:
  * reproducibility check: F_DBCV (original order) and DBCV_t5
  * ablations: F_DBCV_crisp_core (core distances from the tau=0.5 crisp clusters, cuts from U),
    cov (coverage), PCxDBCV_t5
  * further baselines: CDbw (cdbw 0.2, noise excluded; dimension <= 5), DCSI_def (eps as defined by Gauss et al.)
  * order-free rule: F_DBCV_lex, DBCV_lex_t5 (ties in d_mr broken by the raw distance)
  * row order: F_DBCV, DBCV_t3/t5/t7 under R random row orders (hdbscan rule)
Usage: python exp2_ablation_row_order.py [workers] [R]"""
import sys, os, csv, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fuzzy_density_validity as F
import algorithms_and_indices as A
import algorithms_extra as V
import exp2_3_candidates as R3
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree

OUT = os.path.join(HERE, "results")
NORD = 10


def dcsi_paper(D, lab, min_pts=5):
    """DCSI, Gauss et al. (2023) Definitions 3.1-3.6: eps_i = median within-cluster (2*MinPts)-NN distance,
    core: >= MinPts points of the cluster within eps_i; averaged over cluster pairs."""
    ks = [k for k in np.unique(lab) if k >= 0]
    cores, conn = {}, {}
    for k in ks:
        idx = np.where(lab == k)[0]
        if len(idx) <= 2 * min_pts:
            continue
        Dk = D[np.ix_(idx, idx)]
        eps = np.median(np.sort(Dk, axis=1)[:, 2 * min_pts])
        c = idx[(Dk <= eps).sum(axis=1) - 1 >= min_pts]
        if len(c) < 2:
            continue
        cores[k] = c
        conn[k] = minimum_spanning_tree(D[np.ix_(c, c)]).toarray().max()
    kk = list(cores)
    if len(kk) < 2:
        return np.nan
    vals = []
    for i in range(len(kk)):
        for j in range(i + 1, len(kk)):
            sep = D[np.ix_(cores[kk[i]], cores[kk[j]])].min()
            q = sep / max(conn[kk[i]], conn[kk[j]], 1e-12)
            vals.append(q / (1 + q))
    return float(np.mean(vals))


def cdbw_score(X, lab):
    from cdbw import CDbw
    lab = np.asarray(lab).copy()
    for k in np.unique(lab):
        if k >= 0 and (lab == k).sum() < 4:
            lab[lab == k] = -1
    if len([k for k in np.unique(lab) if k >= 0]) < 2:
        return np.nan
    try:
        return float(CDbw(X, lab, alg_noise="filter"))
    except Exception:
        return np.nan


def fdbcv_crisp_cores(D, U, m, tau=0.5, alpha0=0.5, grid=20):
    """Ablation: cuts from U, core distances from the crisp (tau) clusters."""
    U = np.asarray(U, float); n, k = U.shape
    lab = F.defuzzify(U, tau)
    cores = []
    for j in range(k):
        w = (lab == j).astype(float)
        cores.append(F.weighted_core_distance(D, w if w.sum() > 1 else U[:, j], m))
    levels = alpha0 + (1 - alpha0) * np.arange(1, grid + 1) / grid
    prev, total = alpha0, 0.0
    for a in levels:
        members = [np.where(U[:, j] >= a - 1e-12)[0] for j in range(k)]
        total += (a - prev) * F._level_score(D, members, cores, n, "hdbscan"); prev = a
    return total / (1 - alpha0)


def all_candidates(D, X, rel):
    main = R3.candidates(D, X, rel)
    return [main, V.ib_grid(D)]


def evaluate(args):
    group, name, X, y, rel, Dg = args
    t0 = time.time()
    if rel:
        D = Dg if Dg is not None else cdist(X, X, metric="cityblock"); m = A.twonn_dimension(D)
    else:
        D = cdist(X, X); m = X.shape[1]
    n = len(D)
    rng = np.random.default_rng(12345)
    perms = [rng.permutation(n) for _ in range(NORD)]
    rows = []
    for cands in all_candidates(D, X, rel):
        seen = set()
        for cname, U in cands:
            if U.shape[1] < 2:
                continue
            if len([k for k in np.unique(F.defuzzify(U, 0.0)) if k >= 0]) < 2:
                continue
            key = np.round(U, 6).tobytes()
            if key in seen:
                continue
            seen.add(key)
            r = dict(group=group, dataset=name, candidate=cname, n=n)
            lab5 = A._relabel(F.defuzzify(U, 0.5))
            r["F_DBCV"] = F.f_dbcv(D, U, m, grid=20)
            r["DBCV_t5"] = R3.safe_dbcv(X, D, lab5, rel, m)
            r["F_DBCV_crisp_core"] = fdbcv_crisp_cores(D, U, m)
            r["cov"] = F.coverage(U)
            r["PC"] = V.partition_coefficient(U)
            r["PCxDBCV_t5"] = r["PC"] * r["DBCV_t5"] if np.isfinite(r["DBCV_t5"]) else np.nan
            r["DCSI_def"] = dcsi_paper(D, lab5)
            r["CDbw"] = cdbw_score(X, lab5) if (not rel and X.shape[1] <= 5) else np.nan
            r["F_DBCV_lex"] = F.f_dbcv(D, U, m, grid=20, mst="lex")
            r["DBCV_lex_t5"] = F.dbcv_crisp(D, lab5, m, mst="lex") if len([k for k in np.unique(lab5) if k >= 0]) >= 2 else np.nan
            for o, p in enumerate(perms):
                Dp = D[np.ix_(p, p)]; Up = U[p]; Xp = None if X is None else X[p]
                r[f"F_DBCV_o{o}"] = F.f_dbcv(Dp, Up, m, grid=20)
                for tau in [0.3, 0.5, 0.7]:
                    r[f"DBCV_t{int(tau*10)}_o{o}"] = R3.safe_dbcv(Xp, Dp, A._relabel(F.defuzzify(Up, tau)), rel, m)
            rows.append(r)
    print(f"{group} {name}: n={n}, {len(rows)} candidates, {time.time()-t0:.0f}s", flush=True)
    return rows


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    if len(sys.argv) > 2:
        NORD = int(sys.argv[2])
    sets = R3.datasets_exp2_full()
    if os.environ.get("ONLY"):
        sets = [s for s in sets if s[1] in os.environ["ONLY"].split(",")]
    sets = sorted(sets, key=lambda s: -(len(s[5]) if s[5] is not None else len(s[2])))
    from multiprocessing import Pool
    with Pool(workers) as p:
        res = p.map(evaluate, sets, chunksize=1)
    allrows = [r for rr in res for r in rr]
    keys = list(allrows[0].keys())
    fn = os.environ.get("OUTNAME", "exp2_ablation_row_order.csv")
    with open(os.path.join(OUT, fn), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(allrows)
    print("done", len(allrows))
