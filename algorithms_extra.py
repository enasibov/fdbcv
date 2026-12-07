"""Further algorithms and indices: FJP, FN-DBSCAN with exponential neighbourhood, the fuzzy DBSCAN memberships
and silhouette of Bedalli et al. (2025), VIASCKDE as in the official code, PC/PE, edit distance,
Ienco-Bordogna fuzzy DBSCAN variants, Nemenyi critical difference, ARFF reader."""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import fuzzy_density_validity as F
from algorithms_and_indices import knn_dist


# ------------------------------------------------------------------ FJP (Nasibov and Ulutagay, 2007)
def fjp(D, eps1=0.9, eps2=0.8, n_top=1):
    """FJP algorithm with noise filter (FSS 158:2118-2133, Section 3).
    Conical fuzzy point (x, R), R = d_max/2; neighbourhood T(x,y) = 1 - d/(2R) = 1 - d/d_max.
    NoiseFilter: x is noise if card N(x,eps1) = sum_{y != x, T(x,y) >= eps1} T(x,y) < eps2
    (x itself is not counted; otherwise T(x,x) = 1 would make the paper's values eps2 < 1 meaningless).
    On the core set the max-min transitive closure is T^ = 1 - d*/d_max (d*: minimax / single-linkage distance);
    alpha-connected clusters are single-linkage cuts. Merge levels d_1 < ... < d_t,
    alpha_z = 1 - d_z/d_max (alpha_0 = 1, d_0 = 0). Step 8: the widest Delta alpha_z = alpha_z - alpha_{z+1}.
    The paper's offset eps = 0.01 min d_ij only places alpha inside the interval; here the cut is taken
    directly at d_z. If n_top > 1, the partitions of the n_top widest intervals are returned.
    Returns: [(z, k, alpha_z, alpha_{z+1}, crisp labels (after Steps 11-12), U)]."""
    n = len(D)
    dmax = D.max()
    T = 1 - D / dmax
    M = T >= eps1
    np.fill_diagonal(M, False)
    card = (T * M).sum(axis=1)
    core = card >= eps2
    ci = np.where(core)[0]
    if len(ci) < 3:
        return []
    Z = linkage(squareform(D[np.ix_(ci, ci)], checks=False), method="single")
    dz = np.concatenate([[0.0], np.unique(Z[:, 2])])
    gaps = dz[1:] - dz[:-1]                         # z = 0..t-1
    out = []
    for z in np.argsort(-gaps, kind="stable")[:n_top]:
        a_hi, a_lo = 1 - dz[z] / dmax, 1 - dz[z + 1] / dmax
        cl = fcluster(Z, dz[z], criterion="distance") - 1
        k = cl.max() + 1
        if k < 2 or k > len(ci) // 2:
            continue
        lab = -np.ones(n, int); lab[ci] = cl
        U = np.zeros((n, k)); U[ci, cl] = 1.0
        noise = np.where(~core)[0]
        if len(noise):
            # strongest link: max_{y in X_j} T(x,y) = 1 - dist_single_linkage(x, X_j)/d_max
            dist = np.column_stack([D[np.ix_(noise, ci[cl == j])].min(axis=1) for j in range(k)])
            lab[noise] = dist.argmin(axis=1)          # Step 12
            s = 1 - dist / dmax
            ut = np.clip((s - a_lo) / max(a_hi - a_lo, 1e-12), 0, 1)
            ut *= np.minimum(1.0, card[noise] / eps2)[:, None]   # graded noise degree
            U[noise] = ut / np.maximum(1.0, ut.sum(axis=1, keepdims=True))
        out.append((int(z), int(k), float(a_hi), float(a_lo), lab, U))
    return out


def fjp_grid_real(D):
    out = []
    for e1 in [0.90, 0.95]:
        for e2 in [0.8, 3.0]:
            for (z, k, ah, al, lab, U) in fjp(D, e1, e2, n_top=2):
                out.append((f"FJP e1={e1} e2={e2} z={z} k={k}", U))
    return out


# ------------------------------------------------------------------ FN-DBSCAN, exponential neighbourhood
def fn_dbscan_exp(D, eps1, eps2):
    """Exponential neighbourhood N_x(y) = exp(-(2 d/eps1)^2) for d <= eps1 (0 otherwise). The parametrisation
    is ours; everything else is as in the linear fn_dbscan."""
    N = np.where(D <= eps1, np.exp(-(2 * D / eps1) ** 2), 0.0)
    core = N.sum(axis=1) >= eps2
    n = len(D)
    ci = np.where(core)[0]
    if len(ci) == 0:
        return -np.ones(n, int), np.zeros((n, 0))
    nc, comp = connected_components(N[np.ix_(ci, ci)] > 0, directed=False)
    nonc = np.where(~core)[0]
    U = np.zeros((n, nc))
    for j in range(nc):
        cj = ci[comp == j]
        U[cj, j] = 1.0
        if len(nonc):
            U[nonc, j] = N[np.ix_(nonc, cj)].max(axis=1)
    U = U / np.maximum(1.0, U.sum(axis=1, keepdims=True))
    return F.defuzzify(U, 1e-12), U


def fn_dbscan_exp_grid(D):
    base = np.median(knn_dist(D, 5))
    out = []
    for f in [1.5, 2.0, 3.0, 4.0]:
        for e2 in [3.0, 5.0, 8.0]:
            out.append((f"FN-DBSCAN-exp e1={f}x e2={e2}", fn_dbscan_exp(D, f * base, e2)[1]))
    return out


# ------------------------------------------------------------------ Bedalli, Rada, Sinanaj (2025)
def bedalli_fuzzy_dbscan(D, eps, min_pts, wc=1.0, wb=0.55, wn=0.1):
    """DBSCAN (core: >= min_pts neighbours, the point included) + memberships of Bedalli et al. (2025), Eqs. 1-3.
    Core: 1. Border point, for cluster i (Eq. 2):
        mu_i = (wc N_ci + wb N_bi + wn N_n) / ((wc+wb+wn) (N_ci + N_bi + N_n))
    Noise point (Eq. 3): mu_i = (wb N_bi + wn N_n) / ((wb+wn)(N_bi + N_n)) if N_bi > 0, otherwise 0.
    N_ci, N_bi: number of core / border points of cluster i in the eps neighbourhood, N_n: number of noise
    neighbours (the point excluded). Rows whose sum exceeds 1 are normalised (our addition)."""
    n = len(D)
    Nb = D <= eps
    core = Nb.sum(axis=1) >= min_pts
    ci = np.where(core)[0]
    lab = -np.ones(n, int)
    if len(ci) == 0:
        return lab, np.zeros((n, 0))
    nc, comp = connected_components(Nb[np.ix_(ci, ci)], directed=False)
    lab[ci] = comp
    for x in np.where(~core)[0]:
        cn = ci[Nb[x, ci]]
        if len(cn):
            lab[x] = lab[cn[np.argmin(D[x, cn])]]
    border = (~core) & (lab >= 0)
    noise = lab < 0
    U = np.zeros((n, nc)); U[ci, comp] = 1.0
    A = Nb.copy(); np.fill_diagonal(A, False)
    Nn = (A & noise[None, :]).sum(axis=1)
    for j in range(nc):
        Ncj = (A & (core & (lab == j))[None, :]).sum(axis=1)
        Nbj = (A & (border & (lab == j))[None, :]).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mb = (wc * Ncj + wb * Nbj + wn * Nn) / ((wc + wb + wn) * (Ncj + Nbj + Nn))
            mn = np.where(Nbj > 0, (wb * Nbj + wn * Nn) / ((wb + wn) * (Nbj + Nn)), 0.0)
        bsel = border & ((Ncj + Nbj) > 0)
        U[bsel, j] = mb[bsel]
        U[noise, j] = mn[noise]
    U = U / np.maximum(1.0, U.sum(axis=1, keepdims=True))
    return lab, U


def bedalli_grid(D):
    base = np.median(knn_dist(D, 5))
    out = []
    for f in [1.0, 1.5, 2.0]:
        for mp in [5, 10]:
            out.append((f"Bedalli eps={f}x minPts={mp}", bedalli_fuzzy_dbscan(D, f * base, mp)[1]))
    return out


def bedalli_silhouette(D, U):
    """Our reading of the generalised silhouette of Bedalli et al. (2025): c = argmax cluster,
    a = sum_j mu_jc d(i,j) / sum_j mu_jc (j != i), b = the smallest such mean over the other clusters;
    points with all memberships 0 (noise) score 0; mean over the n points.
    The paper does not state a normalisation, so the weighted mean is used."""
    U = np.asarray(U, float)
    n, k = U.shape
    if k < 2:
        return np.nan
    num = D @ U
    den = U.sum(axis=0)[None, :] - U
    with np.errstate(invalid="ignore", divide="ignore"):
        M = np.where(den > 0, num / den, np.inf)
    c = U.argmax(axis=1); r = np.arange(n)
    a = M[r, c]; M2 = M.copy(); M2[r, c] = np.inf; b = M2.min(axis=1)
    mx = np.maximum(a, b)
    ok = np.isfinite(mx) & (mx > 0)
    s = np.where(ok, (b - a) / np.where(ok, mx, 1), 0.0)
    s[U.max(axis=1) == 0] = 0.0
    return float(s.mean())


# ------------------------------------------------------------------ VIASCKDE (same as the official code)
def viasckde_official(X, lab, bandwidth=0.05, kernel="gaussian"):
    """Same algorithm as VIASCKDE.score in PyPI viasckde 1.0.1 (Şenol): noise excluded, one KDE on all
    cluster points (sklearn, bandwidth 0.05), a/b = nearest-neighbour distance in the same/another cluster,
    weights from the min-max normalised density within each cluster, cluster means averaged with
    size weights. (Ported from the source code because the package could not be installed.)"""
    from sklearn.neighbors import KernelDensity
    from scipy.spatial.distance import cdist
    X = np.asarray(X); lab = np.asarray(lab)
    mask = lab != -1
    X, lab = X[mask], lab[mask]
    if X.size == 0 or len(np.unique(lab)) <= 1:
        return 0.0
    dens = np.exp(KernelDensity(bandwidth=bandwidth, kernel=kernel).fit(X).score_samples(X))
    d = cdist(X, X); np.fill_diagonal(d, np.inf)
    same = lab[:, None] == lab[None, :]
    a = np.where(same, d, np.inf).min(axis=1)
    b = np.where(~same, d, np.inf).min(axis=1)
    a = np.nan_to_num(a, posinf=1e12); b = np.nan_to_num(b, posinf=1e12)
    den = np.maximum(np.maximum(a, b), 1e-12)
    w = np.zeros(len(X))
    for k in np.unique(lab):
        idx = lab == k
        v = dens[idx]; rg = v.max() - v.min()
        w[idx] = (v - v.min()) / rg if rg > 0 else 0.0
    cod = w * (b - a) / den
    return float(sum((lab == k).sum() * cod[lab == k].mean() for k in np.unique(lab)) / len(X))


# ------------------------------------------------------------------ PC and PE (Bezdek)
def partition_coefficient(U):
    return float((np.asarray(U) ** 2).sum(axis=1).mean())


def neg_partition_entropy(U):
    U = np.asarray(U, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.where(U > 0, U * np.log(U), 0.0)
    return float(e.sum(axis=1).mean())        # -PE (larger is better)


# ------------------------------------------------------------------ edit distance
def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def levenshtein_matrix(strs):
    n = len(strs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = levenshtein(strs[i], strs[j])
    return D


# ------------------------------------------------------------------ Nemenyi
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
               10: 3.164, 11: 3.219, 12: 3.268}


def nemenyi_cd(k, N):
    """Critical difference of Demšar (2006), alpha = 0.05."""
    return NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6.0 * N))


# ------------------------------------------------------------------ ARFF
def load_arff(path):
    X, y, data = [], [], False
    for line in open(path, encoding="utf-8", errors="ignore"):
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if s.lower().startswith("@data"):
            data = True
            continue
        if data and not s.startswith("@"):
            parts = [p.strip().strip("'\"") for p in s.split(",")]
            X.append([float(v) for v in parts[:-1]]); y.append(parts[-1])
    X = np.array(X)
    _, yi = np.unique(np.array(y), return_inverse=True)
    return X, yi.astype(int)


# ------------------------------------------------------------------ Ienco and Bordogna (2018)
def _mu_minp(nhat, mmin, mmax):
    """Eq. 1: n <= Mmin -> 0, n >= Mmax -> 1, linear in between."""
    if mmax <= mmin:
        return (nhat > mmin).astype(float)
    return np.clip((nhat - mmin) / (mmax - mmin), 0.0, 1.0)


def _mu_dist(D, emin, emax):
    """Eq. 3: d <= emin -> 1, d >= emax -> 0, linear in between."""
    if emax <= emin:
        return (D <= emin).astype(float)
    return np.clip((emax - D) / (emax - emin), 0.0, 1.0)


def _finish(U):
    """Border points of the fuzzy DBSCAN variants can get memberships in several clusters summing to more
    than 1; for the definition of a fuzzy partition the row sum is reduced to 1 (our addition)."""
    return U / np.maximum(1.0, U.sum(axis=1, keepdims=True))


def ib_fuzzy_core(D, eps, mpts_min, mpts_max):
    """Fuzzy Core DBSCAN (Ienco and Bordogna, 2018, Section 4.1, Alg. 3-4).
    n^ = |{q : d(p,q) < eps}| (p included, as in regionQuery); Fuzzycore(p) = mu_minP(n^) (Eq. 1);
    p is not a core point if n^ <= Mpts_min. Core points are linked by d < eps.
    Border: mu_c(p) = min over the core neighbours of fuzzycore (Eq. 2). The algorithm assigns a border
    point to one cluster (disjoint supports); to avoid order dependence the cluster of the nearest core is used."""
    n = len(D)
    A = D < eps
    nhat = A.sum(axis=1)
    fc = _mu_minp(nhat, mpts_min, mpts_max)
    core = nhat > mpts_min
    ci = np.where(core)[0]
    if len(ci) == 0:
        return np.zeros((n, 0))
    k, comp = connected_components(A[np.ix_(ci, ci)], directed=False)
    U = np.zeros((n, k)); U[ci, comp] = fc[ci]
    for p in np.where(~core)[0]:
        nb = ci[A[p, ci]]
        if len(nb):
            c = comp[np.searchsorted(ci, nb[np.argmin(D[p, nb])])]
            nbc = nb[comp[np.searchsorted(ci, nb)] == c]
            U[p, c] = fc[nbc].min()
    return _finish(U)


def ib_fuzzy_border(D, eps_min, eps_max, min_pts):
    """Fuzzy Border DBSCAN (Section 4.2, Alg. 5-6). Core: |{q : d <= eps_min}| > MinPts
    (Alg. 5, line 6). Core points are linked by mu_dist = 1 (d <= eps_min) and have membership 1.
    A border point p gets, for each cluster c, mu_c(p) = min_{core pi in c, mu_dist(p,pi) > 0}
    mu_dist(p,pi) (Eq. 4); it can belong to several clusters."""
    n = len(D)
    M = _mu_dist(D, eps_min, eps_max)
    core = (D <= eps_min).sum(axis=1) > min_pts
    ci = np.where(core)[0]
    if len(ci) == 0:
        return np.zeros((n, 0))
    k, comp = connected_components(D[np.ix_(ci, ci)] <= eps_min, directed=False)
    U = np.zeros((n, k)); U[ci, comp] = 1.0
    nc = np.where(~core)[0]
    for j in range(k):
        cj = ci[comp == j]
        Mj = M[np.ix_(nc, cj)]
        pos = Mj > 0
        U[nc, j] = np.where(pos.any(axis=1), np.where(pos, Mj, np.inf).min(axis=1), 0.0)
    return _finish(U)


def ib_fuzzy_dbscan(D, eps_min, eps_max, mpts_min, mpts_max):
    """Fuzzy DBSCAN (Section 4.3, Alg. 7-8). dens(p) = sum_{d(p,pi) < eps_max} mu_dist(p,pi)
    (Eq. 5, p included); Fuzzycore(p) = mu_minP(dens(p)); core points with mu_minP > 0 are
    linked by mu_dist > 0. Border: mu_b(p) = min over the neighbouring fuzzy cores pi in c of
    min(fuzzycore(pi), mu_dist(p,pi)) (Eq. 6); clusters may overlap."""
    n = len(D)
    M = _mu_dist(D, eps_min, eps_max)
    dens = np.where(D < eps_max, M, 0.0).sum(axis=1)
    fc = _mu_minp(dens, mpts_min, mpts_max)
    core = fc > 0
    ci = np.where(core)[0]
    if len(ci) == 0:
        return np.zeros((n, 0))
    k, comp = connected_components(M[np.ix_(ci, ci)] > 0, directed=False)
    U = np.zeros((n, k)); U[ci, comp] = fc[ci]
    nc = np.where(~core)[0]
    for j in range(k):
        cj = ci[comp == j]
        Mj = M[np.ix_(nc, cj)]
        V = np.minimum(fc[cj][None, :], Mj)
        pos = Mj > 0
        U[nc, j] = np.where(pos.any(axis=1), np.where(pos, V, np.inf).min(axis=1), 0.0)
    return _finish(U)


def ib_grid(D):
    base = np.median(knn_dist(D, 5))
    out = []
    for f in [1.5, 2.0, 3.0]:
        for (a, b) in [(3, 8), (5, 15)]:
            out.append((f"IB-FCore eps={f}x Mpts=({a},{b})", ib_fuzzy_core(D, f * base, a, b)))
    for f in [1.5, 2.0]:
        for mp in [5, 10]:
            out.append((f"IB-FBorder eps=({f}x,{2*f}x) MinPts={mp}", ib_fuzzy_border(D, f * base, 2 * f * base, mp)))
    for f in [1.5, 2.0]:
        for (a, b) in [(3, 10), (5, 20)]:
            out.append((f"IB-FDBSCAN eps=({f}x,{2*f}x) Mpts=({a},{b})", ib_fuzzy_dbscan(D, f * base, 2 * f * base, a, b)))
    return out
