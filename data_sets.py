"""Data sets: the synthetic, high-dimensional, real and relational sets of Experiment 2 and the noise sets of Experiment 3."""
import sys, os, csv, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuzzy_density_validity as F
import algorithms_and_indices as A
from scipy.spatial.distance import cdist
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
import hdbscan.validity as hv

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
L_GRID = 20


def add_noise(X, y, frac, rng):
    k = int(round(frac * len(X)))
    if k == 0:
        return X, y
    lo, hi = X.min(0), X.max(0)
    return np.vstack([X, rng.uniform(lo, hi, size=(k, X.shape[1]))]), np.concatenate([y, -np.ones(k, int)])


def synth2d(kind, nf, seed):
    rng = np.random.default_rng(seed)
    if kind == "moons":
        X, y = datasets.make_moons(300, noise=0.06, random_state=seed)
    elif kind == "circles":
        X, y = datasets.make_circles(300, noise=0.05, factor=0.45, random_state=seed)
    else:
        X, y = datasets.make_blobs(300, centers=[[0, 0], [4, 0], [2, 3.5]], cluster_std=[0.3, 0.8, 0.5], random_state=seed)
    return add_noise(X, y, nf, rng)


def datasets_exp2():
    out = []
    for kind in ["moons", "circles", "vardens"]:
        for nf in [0.0, 0.1, 0.2]:
            X, y = synth2d(kind, nf, 1)
            out.append(("Synthetic 2-D", f"{kind}_noise{int(nf*100)}", X, y, False))
    for dim in [5, 10, 20]:
        for nf in [0.0, 0.1]:
            rng = np.random.default_rng(dim)
            X, y = datasets.make_blobs(300, centers=4, n_features=dim, cluster_std=[0.6, 1.0, 1.4, 1.0], random_state=dim)
            X, y = add_noise(X, y, nf, rng)
            out.append(("High-dimensional", f"blobs{dim}d_noise{int(nf*100)}", X, y, False))
    for name, loader in [("iris", datasets.load_iris), ("wine", datasets.load_wine), ("breast_cancer", datasets.load_breast_cancer)]:
        d = loader()
        X = StandardScaler().fit_transform(d.data)
        out.append(("Real", name, X, d.target.astype(int), False))
    for kind in ["moons", "circles", "vardens"]:
        X, y = synth2d(kind, 0.1, 1)
        out.append(("Relational", f"{kind}_noise10_L1", X, y, True))
    d = datasets.load_iris(); X = StandardScaler().fit_transform(d.data)
    out.append(("Relational", "iris_L1", X, d.target.astype(int), True))
    return out


def datasets_exp3():
    out = []
    for kind in ["moons", "circles", "vardens"]:
        for nf in [0.0, 0.05, 0.1, 0.2, 0.3]:
            for seed in [1, 2, 3]:
                X, y = synth2d(kind, nf, seed)
                out.append(("Noise", f"{kind}_noise{int(nf*100)}_s{seed}", X, y, False))
    return out


def safe_dbcv(X, D, lab, relational, m):
    """hdbscan DBCV; singleton clusters are turned into noise (same rule as F-DBCV)."""
    lab = lab.copy()
    for k in np.unique(lab):
        if k >= 0 and (lab == k).sum() < 2:
            lab[lab == k] = -1
    lab = A._relabel(lab)
    if len([k for k in np.unique(lab) if k >= 0]) < 2:
        return np.nan
    return hv.validity_index(D, lab, metric="precomputed", d=m) if relational else hv.validity_index(X, lab)
