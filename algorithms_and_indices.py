"""Fuzzy density-based algorithms, baseline indices and ground-truth quality measures for Experiments 2, 3 and 5.

Note: fjp_like, dcsi and viasckde here are re-implementations that were not checked against the original code
(the experiments use fjp, dcsi_paper and viasckde_official instead; see algorithms_extra.py and
exp2_ablation_row_order.py).
"""
import numpy as np
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import fuzzy_density_validity as F


# ------------------------------------------------------------------ helpers
def knn_dist(D, k):
    return np.sort(D, axis=1)[:, k]          # column 0 is the point itself


def twonn_dimension(D):
    s = np.sort(D, axis=1)
    r1, r2 = s[:, 1], s[:, 2]
    ok = (r1 > 0) & (r2 > 0)
    mu = r2[ok] / r1[ok]
    return ok.sum() / np.sum(np.log(mu))


def _relabel(lab):
    ks = [k for k in np.unique(lab) if k >= 0]
    mp = {k: i for i, k in enumerate(ks)}; mp[-1] = -1
    return np.array([mp[v] for v in lab])


# ------------------------------------------------------------------ FN-DBSCAN
def fn_dbscan(D, eps1, eps2):
    """Linear neighbourhood N_x(y) = max(0, 1 - d/eps1); core: sum_y N_x(y) >= eps2.
    Membership: 1 for core points, otherwise the largest neighbourhood degree to the cores of the cluster."""
    N = np.clip(1 - D / eps1, 0, None)
    core = N.sum(axis=1) >= eps2
    n = len(D)
    lab = -np.ones(n, int)
    ci = np.where(core)[0]
    if len(ci) == 0:
        return lab, np.zeros((n, 0))
    A = (N[np.ix_(ci, ci)] > 0)
    nc, comp = connected_components(A, directed=False)
    lab[ci] = comp
    nonc = np.where(~core)[0]
    U = np.zeros((n, nc))
    for j in range(nc):
        cj = ci[comp == j]
        U[cj, j] = 1.0
        if len(nonc):
            U[nonc, j] = N[np.ix_(nonc, cj)].max(axis=1)
    # border point: to the cluster with the largest membership
    if len(nonc):
        has = U[nonc].max(axis=1) > 0
        lab[nonc[has]] = U[nonc[has]].argmax(axis=1)
    s = U.sum(axis=1, keepdims=True)
    U = U / np.maximum(1.0, s)
    return lab, U


def fn_dbscan_grid(D):
    base = np.median(knn_dist(D, 5))
    out = []
    for f in [1.5, 2.0, 3.0, 4.0]:
        for e2 in [3.0, 5.0, 8.0]:
            lab, U = fn_dbscan(D, f * base, e2)
            out.append((f"FN-DBSCAN e1={f}x e2={e2}", U))
    return out


# ------------------------------------------------------------------ FJP-like (single-linkage hierarchy)
def fjp_like(D, k_target, min_size=5):
    """If mu(x,y) = 1 - d/dmax, its max-min transitive closure is 1 - d*/dmax, and the alpha-levels
    correspond to single-linkage cuts. Components smaller than min_size are noise (as in NRFJP).
    For a target k, the longest (most stable) alpha interval with k large components is chosen.
    Membership: 1 for cluster points; noise points get their minimax connection degree to the cluster,
    scaled linearly between alpha* and the root merge level."""
    n = len(D)
    Z = linkage(squareform(D, checks=False), method="single")
    heights = np.unique(Z[:, 2])
    best = None
    for i in range(len(heights) - 1, -1, -1):
        h_lo = heights[i - 1] if i > 0 else 0.0
        h = heights[i]
        # the cut is the same on (h_lo, h]; cut in the middle
        cut = (h_lo + h) / 2 if i > 0 else h / 2
        lab = fcluster(Z, cut, criterion="distance") - 1
        sizes = np.bincount(lab)
        big = np.where(sizes >= min_size)[0]
        if len(big) == k_target:
            width = h - h_lo
            if best is None or width > best[0]:
                best = (width, cut, lab, big)
    if best is None:
        return None
    _, cut, lab, big = best
    mp = {b: j for j, b in enumerate(big)}
    clab = np.array([mp.get(v, -1) for v in lab])
    U = np.zeros((n, len(big)))
    for j in range(len(big)):
        U[clab == j, j] = 1.0
    noise = np.where(clab < 0)[0]
    if len(noise):
        mr = D.copy()
        ds = F.minimax_distance(mr)
        dmax = ds.max()
        for j in range(len(big)):
            dj = ds[np.ix_(noise, np.where(clab == j)[0])].min(axis=1)
            # connected at level alpha* = 1, at the root level = 0
            U[noise, j] = np.clip((dmax - dj) / max(dmax - cut, 1e-12), 0, 1)
        s = U.sum(axis=1, keepdims=True)
        U = U / np.maximum(1.0, s)
        U[noise] *= 0.99      # a noise point must not count as a full member
    return U


def fjp_grid(D):
    out = []
    for k in [2, 3, 4, 5, 6]:
        U = fjp_like(D, k)
        if U is not None:
            out.append((f"FJP-like k={k}", U))
    return out


# ------------------------------------------------------------------ HDBSCAN soft membership
def hdbscan_soft_grid(X):
    import hdbscan
    out = []
    for mcs in [5, 10, 20, 40]:
        cl = hdbscan.HDBSCAN(min_cluster_size=mcs, prediction_data=True).fit(X)
        k = cl.labels_.max() + 1
        if k < 2:
            continue
        mv = hdbscan.all_points_membership_vectors(cl)
        U = mv * cl.probabilities_[:, None]
        out.append((f"HDBSCAN-soft mcs={mcs}", U))
    return out


# ------------------------------------------------------------------ FCM
def fcm(X, c, m=2.0, iters=200, seed=0):
    rng = np.random.default_rng(seed)
    U = rng.dirichlet(np.ones(c), size=len(X))
    for _ in range(iters):
        W = U ** m
        V = (W.T @ X) / W.sum(axis=0)[:, None]
        d = np.linalg.norm(X[:, None, :] - V[None], axis=2) + 1e-12
        inv = d ** (-2 / (m - 1))
        Un = inv / inv.sum(axis=1, keepdims=True)
        if np.abs(Un - U).max() < 1e-6:
            U = Un; break
        U = Un
    return U


def fcm_grid(X):
    return [(f"FCM c={c}", fcm(X, c)) for c in [2, 3, 4, 5, 6]]


# ------------------------------------------------------------------ baseline indices
def xie_beni(X, U):
    W = U ** 2
    if W.sum(axis=0).min() <= 0:
        return np.nan
    V = (W.T @ X) / W.sum(axis=0)[:, None]
    num = (W * ((X[:, None, :] - V[None]) ** 2).sum(axis=2)).sum()
    dv = ((V[:, None] - V[None]) ** 2).sum(axis=2)
    np.fill_diagonal(dv, np.inf)
    return num / (len(X) * dv.min())


def viasckde(X, lab):
    """Re-implementation of VIASCKDE (after the idea of Şenol, 2022): nearest-neighbour based
    silhouette-like score weighted by a within-cluster Gaussian KDE density. Noise is excluded."""
    from scipy.stats import gaussian_kde
    from scipy.spatial.distance import cdist
    ks = [k for k in np.unique(lab) if k >= 0]
    if len(ks) < 2:
        return np.nan
    total, cnt = 0.0, 0
    for k in ks:
        A = X[lab == k]; B = X[(lab >= 0) & (lab != k)]
        if len(A) < 3:
            continue
        dA = cdist(A, A); np.fill_diagonal(dA, np.inf)
        a = dA.min(axis=1); b = cdist(A, B).min(axis=1)
        asc = (b - a) / np.maximum(a, b)
        try:
            den = gaussian_kde(A.T)(A.T)
        except Exception:
            den = np.ones(len(A))
        den = den / den.max()
        total += (asc * den).sum() / den.sum() * len(A); cnt += len(A)
    return total / cnt if cnt else np.nan


def dcsi(D, lab, min_pts=5):
    """Re-implementation of DCSI (after the idea of Gauss et al., 2023). Core: >= min_pts neighbours of the
    cluster within radius eps; eps = 2 x median within-cluster min_pts-NN distance.
    Sep: shortest distance between the cores of two clusters; Conn: longest edge of the core MST.
    Mean of q/(1+q) over cluster pairs, q = Sep / max(Conn_i, Conn_j)."""
    ks = [k for k in np.unique(lab) if k >= 0]
    if len(ks) < 2:
        return np.nan
    cores, conn = {}, {}
    for k in ks:
        idx = np.where(lab == k)[0]
        if len(idx) <= min_pts:
            continue
        Dk = D[np.ix_(idx, idx)]
        kd = np.sort(Dk, axis=1)[:, min_pts]
        eps = 2 * np.median(kd)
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


# ------------------------------------------------------------------ ground-truth quality
def with_noise_column(U):
    U = np.asarray(U, float)
    return np.hstack([U, np.clip(1 - U.sum(axis=1, keepdims=True), 0, 1)])


def fuzzy_rand(P, Q):
    """Fuzzy Rand index of Hüllermeier et al. (2012). P, Q: n x k row-stochastic memberships."""
    def E(M):
        return 1 - 0.5 * np.abs(M[:, None, :] - M[None, :, :]).sum(axis=2)
    EP, EQ = E(P), E(Q)
    iu = np.triu_indices(len(P), 1)
    return 1 - np.abs(EP[iu] - EQ[iu]).mean()


def truth_matrix(y):
    ks = [k for k in np.unique(y) if k >= 0]
    T = np.zeros((len(y), len(ks)))
    for j, k in enumerate(ks):
        T[y == k, j] = 1
    return with_noise_column(T)
