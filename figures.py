"""Figures of the F-DBCV paper: Fig. 1 (17 DBCV benchmark sets), Fig. 2 (row order and DBCV),
Fig. 3 (Friedman-Nemenyi average ranks), Fig. 4 (bridge experiment). Run analysis.py first.
Usage: python figures.py [output folder]  (default: figures/)"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
KOD = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, KOD)
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(KOD, "figures"); os.makedirs(OUT, exist_ok=True)
S = os.path.join(KOD, "results")
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7a5cd6", "#8c6d31", "#17becf", "#b5445a"]
NOISE = "#9a9994"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": "white",
                     "font.family": "DejaVu Sans"})
from sklearn import datasets
from sklearn.preprocessing import StandardScaler

def add_noise(X, y, frac, rng):
    k = int(round(frac * len(X)))
    if k == 0: return X, y
    lo, hi = X.min(0), X.max(0)
    return np.vstack([X, rng.uniform(lo, hi, size=(k, X.shape[1]))]), np.concatenate([y, -np.ones(k, int)])

def synth2d(kind, nf, seed):
    rng = np.random.default_rng(seed)
    if kind == "moons": X, y = datasets.make_moons(300, noise=0.06, random_state=seed)
    elif kind == "circles": X, y = datasets.make_circles(300, noise=0.05, factor=0.45, random_state=seed)
    else: X, y = datasets.make_blobs(300, centers=[[0, 0], [4, 0], [2, 3.5]], cluster_std=[0.3, 0.8, 0.5], random_state=seed)
    return add_noise(X, y, nf, rng)

def scat(a, X, y, s=4, proj3d=False):
    ks = [k for k in np.unique(y) if k >= 0]
    for i, k in enumerate(ks):
        P = X[y == k]
        a.scatter(*P.T, s=s, color=C[i % len(C)], linewidths=0, alpha=0.9)
    if (y < 0).any():
        a.scatter(*X[y < 0].T, s=s, color=NOISE, marker="x", linewidths=0.6, alpha=0.8)

def clean(a):
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for sp in a.spines.values(): sp.set_visible(True); sp.set_color(GRID)

# ---- Fig. 1: benchmark sets
from algorithms_extra import load_arff
B = ["3-spiral", "aggregation", "compound", "flame", "jain", "pathbased", "smile1", "zelnik1",
     "2sp2glob", "lsun", "target", "twodiamonds", "wingnut", "donutcurves", "atom", "chainlink", "tetra"]
fig = plt.figure(figsize=(7.2, 4.6))
for i, nm in enumerate(B):
    X, y = load_arff(os.path.join(KOD, "data", "benchmark", nm + ".arff"))
    if len(X) > 1000:
        idx = np.random.default_rng(0).choice(len(X), 1000, replace=False); X, y = X[idx], y[idx]
    X = StandardScaler().fit_transform(X)
    is3 = X.shape[1] == 3
    a = fig.add_subplot(3, 6, i + 1, projection="3d" if is3 else None)
    scat(a, X, y, s=2.2 if not is3 else 1.6)
    if is3:
        a.set_xticks([]); a.set_yticks([]); a.set_zticks([]); a.grid(False)
        for p in (a.xaxis, a.yaxis, a.zaxis): p.pane.set_edgecolor(GRID); p.pane.fill = False
        a.view_init(elev=22, azim=35)
        a.set_title(f"{nm} (3-D, n={len(X)})", fontsize=7, color=INK, pad=-2)
    else:
        clean(a); a.set_title(f"{nm} (n={len(X)})", fontsize=7, color=INK)
fig.tight_layout(pad=0.4, w_pad=0.2, h_pad=0.5); fig.savefig(os.path.join(OUT, "fig1_data_benchmark.png"), dpi=220); plt.close(fig)

# ---- Fig. 2: row order
r = pd.read_csv(os.path.join(S, "exp1_row_order.csv"))
r["partition"] = r.partition.replace({"KMeans": "K-means"})
r["label"] = r.dataset.str.replace("_noise", " ", regex=False) + "% · " + r.partition
r = r.sort_values("range").reset_index(drop=True)
fig, a = plt.subplots(figsize=(7.2, 5.4))
yy = np.arange(len(r))
a.hlines(yy, r["min"], r["max"], color=C[0], lw=2.2, label="Range over 20 random row orders")
a.scatter(r.DBCV_original_order, yy, s=22, color="white", edgecolor=INK, zorder=3, linewidths=1, label="Original row order")
a.set_yticks(yy); a.set_yticklabels(r.label, fontsize=6.5); a.grid(axis="y", visible=False)
a.set_xlabel("hdbscan.validity_index (DBCV)")
a.set_title("Same data and labels, only the row order changes (38 crisp partitions)", fontsize=9, color=INK)
a.legend(fontsize=7.5, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_row_order.png"), dpi=220); plt.close(fig)

# ---- Fig. 4: bridge

from sklearn import datasets as dsets
rng = np.random.default_rng(0)
X, y = dsets.make_moons(300, noise=0.05, random_state=0)
up, lo = X[y == 0], X[y == 1]
tip = up[np.argmax(up[:, 0])]; tgt = lo[np.argmin(np.linalg.norm(lo - tip, axis=1))]
tt = np.linspace(0, 1, 14)[1:-1]
Bp = tip + tt[:, None] * (tgt - tip) + rng.normal(0, 0.01, (12, 2))
df = pd.read_csv(os.path.join(S, "exp4_bridge.csv"))
d = df[df.family == "shared"].groupby("t")[["F_DBCV", "DBCV_argmax"]].mean()
sd = df[df.family == "shared"].groupby("t").F_DBCV.std()
dn = df[df.family == "noisy"].groupby("t").F_DBCV.mean()
cn = df[df.family == "crisp_noise"].F_DBCV.mean()
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
a = ax[0]; a.grid(False)
a.scatter(*X[y == 0].T, s=7, color=C[0], label="Moon 1 (u = 1)", linewidths=0)
a.scatter(*X[y == 1].T, s=7, color=C[1], label="Moon 2 (u = 1)", linewidths=0)
a.scatter(*Bp.T, s=26, facecolor="white", edgecolor=INK, linewidths=1.0, label="Bridge (u = t, 1 − t)", zorder=3)
a.set_xticks([]); a.set_yticks([]); a.set_title("(a) Data: two moons and a 12-point bridge", fontsize=9, color=INK)
a.legend(fontsize=7, frameon=False, loc="lower left")
a = ax[1]
a.fill_between(d.index, d.F_DBCV - sd, d.F_DBCV + sd, color=C[0], alpha=0.12, lw=0, label="F-DBCV ± 1 s.d. over seeds")
a.plot(d.index, d.F_DBCV, color=C[0], lw=2, marker="o", ms=4.5, label="F-DBCV (shared family)")
a.plot(dn.index, dn.values, color=C[1], lw=1.6, ls="--", marker="s", ms=3.5, label="F-DBCV (noisy family)")
a.plot(d.index, d.DBCV_argmax, color=INK2, lw=2, marker="D", ms=4, label="DBCV (argmax)")
a.axhline(cn, color=C[2], lw=1, ls=":", label="Bridge as crisp noise")
a.set_xlabel("Membership t of bridge points in the nearer moon"); a.set_ylabel("Index value (mean of 10 seeds)")
a.set_title("(b) Indices with fixed argmax labels", fontsize=9, color=INK)
a.set_xlim(0.48, 1.02); a.legend(fontsize=6.5, frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_bridge.png"), dpi=220); plt.close(fig)

# ---- Fig. 3: Nemenyi
NEM = ["F_DBCV", "DBCV_t5", "DCSI", "VIASCKDE", "FS", "Bedalli_FS", "neg_XB", "PC", "neg_PE"]

import analysis as Z
from algorithms_extra import nemenyi_cd
dfa = pd.read_csv(os.path.join(S, "exp2_candidates_merged.csv"))
names = {"F_DBCV": "F-DBCV", "DBCV_t5": "DBCV (τ = 0.5)", "DCSI": "DCSI",
         "VIASCKDE": "VIASCKDE", "FS": "Fuzzy silhouette", "Bedalli_FS": "Bedalli silhouette",
         "neg_XB": "Xie–Beni", "PC": "PC", "neg_PE": "−PE"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
for a, truth, ttl in [(ax[0], "FRI", "(a) Ground truth: fuzzy Rand index"), (ax[1], "ARI", "(b) Ground truth: ARI")]:
    R = Z.rho_frame(dfa, NEM, truth, by=("group", "dataset")).dropna(subset=NEM)
    rk = R[NEM].rank(axis=1, ascending=False).mean().sort_values(ascending=False)
    cd = nemenyi_cd(len(NEM), len(R)); best = rk.min()
    cols = [C[0] if k == "F_DBCV" else ("#b8b7b2" if v - best >= cd else C[3]) for k, v in rk.items()]
    a.barh(range(len(rk)), rk.values, color=cols, height=0.62, zorder=2)
    print(ttl, len(R), round(cd, 2), rk.round(2).to_dict())
    a.axvspan(best, best + cd, color=C[0], alpha=0.08, zorder=0)
    a.axvline(best + cd, color=INK2, lw=1, ls="--", zorder=0)
    a.set_yticks(range(len(rk))); a.set_yticklabels([names[k] for k in rk.index], fontsize=7.5)
    for i, v in enumerate(rk.values):
        a.text(v + 0.12, i, f"{v:.2f}", va="center", fontsize=7, color=INK, zorder=3,
               bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    a.set_xlim(0, 9); a.grid(axis="y", visible=False)
    a.set_xlabel(f"Average rank (1 = best), {len(R)} data sets"); a.set_title(ttl, fontsize=9, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_nemenyi.png"), dpi=220); plt.close(fig)
print("ok")
