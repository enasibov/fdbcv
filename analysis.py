"""All statistics of the F-DBCV paper. Input: the candidate CSVs in results/.
Parts: A Experiment 2 (Table 3, Friedman-Nemenyi, Wilcoxon + Holm, partial correlation given PC, selection; Table 5),
B ablations, order-free rule and row order (Table 4), C Experiment 3 (Table 6), D Experiment 6 (Table 7),
E Experiments 1 and 4, F Experiment 5. Holm families: the comparisons of F-DBCV with the other indices for one ground truth.
Output: results/summary.txt
Usage: python analysis.py [parts, default abcdef]"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon, friedmanchisquare
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results")
sys.path.insert(0, HERE)
from algorithms_extra import nemenyi_cd

IDX = ["F_DBCV", "DBCV_t3", "DBCV_t5", "DBCV_t7", "DCSI", "VIASCKDE", "FS", "Bedalli_FS", "neg_XB", "PC", "neg_PE"]
NEM = ["F_DBCV", "DBCV_t5", "DCSI", "VIASCKDE", "FS", "Bedalli_FS", "neg_XB", "PC", "neg_PE"]
GROUPS = ["Synthetic 2-D", "High-dimensional", "DBCV benchmark", "Real", "Relational"]
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); LOG.append(s); print(s)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def rho(d, c, truth):
    ok = d[c].notna() & d[truth].notna()
    if ok.sum() < 5 or d.loc[ok, c].nunique() < 2 or d.loc[ok, truth].nunique() < 2:
        return np.nan
    return spearmanr(d.loc[ok, c], d.loc[ok, truth])[0]


def partial_rho(d, c, truth, z):
    ok = d[[c, truth, z]].notna().all(axis=1)
    g = d.loc[ok, [c, truth, z]].rank()
    if len(g) < 5 or g.nunique().min() < 2:
        return np.nan
    C = g.corr().values
    den = np.sqrt((1 - C[0, 2] ** 2) * (1 - C[1, 2] ** 2))
    return (C[0, 1] - C[0, 2] * C[1, 2]) / den if den > 1e-12 else np.nan


def rho_frame(df, cols, truth, by=("dataset",), fn=rho, **kw):
    rows = []
    for key, d in df.groupby(list(by), sort=False):
        r = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        r.update({c: fn(d, c, truth, **kw) for c in cols})
        rows.append(r)
    return pd.DataFrame(rows)


def wil_table(R, pairs, title):
    res = []
    for a, b in pairs:
        ok = R[[a, b]].dropna()
        if len(ok) < 6 or (ok[a] - ok[b]).abs().sum() == 0:
            continue
        res.append((a, b, len(ok), np.median(ok[a] - ok[b]), np.mean(ok[a] - ok[b]), wilcoxon(ok[a], ok[b]).pvalue))
    T = pd.DataFrame(res, columns=["a", "b", "n", "median_diff", "mean_diff", "p"])
    T["p_Holm"] = holm(T.p)
    say(f"\n{title}\n" + T.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    return T


def build_exp2_table():
    """exp2_candidates.csv (main indices) + exp2_ablation_row_order.csv (DCSI_def, CDbw, cov, PCxDBCV_t5) -> exp2_candidates_merged.csv"""
    b = pd.read_csv(os.path.join(OUT, "exp2_candidates.csv"))
    e = pd.read_csv(os.path.join(OUT, "exp2_ablation_row_order.csv"))[["dataset", "candidate", "DCSI_def", "CDbw", "cov", "PCxDBCV_t5"]]
    m = b.merge(e, on=["dataset", "candidate"]).drop(columns=["DCSI"]).rename(columns={"DCSI_def": "DCSI"})
    m.to_csv(os.path.join(OUT, "exp2_candidates_merged.csv"), index=False)
    return m


def part_a():
    m = build_exp2_table()
    say(f"## A. Experiment 2 ({m.dataset.nunique()} data sets, {len(m)} candidates)")
    for truth in ["FRI", "ARI"]:
        R = rho_frame(m, IDX + ["CDbw"], truth, by=("group", "dataset"))
        R.to_csv(os.path.join(OUT, f"exp2_rho_{truth}.csv"), index=False)
        G = R.groupby("group")[IDX + ["CDbw"]].mean().reindex(GROUPS); G.loc["All"] = R[IDX + ["CDbw"]].mean()
        G.loc["Mean rank (11)"] = R[IDX].rank(axis=1, ascending=False).mean()
        G.loc["Data sets"] = R[IDX + ["CDbw"]].notna().sum()
        say(f"\nTable 3 ({truth})\n" + G.T.round(3).to_string())
        full = R.dropna(subset=NEM)
        st = friedmanchisquare(*[full[c] for c in NEM])
        rk = full[NEM].rank(axis=1, ascending=False).mean().sort_values()
        cd = nemenyi_cd(len(NEM), len(full))
        say(f"Friedman ({len(full)} data sets, {len(NEM)} indices): chi2={st.statistic:.2f}, p={st.pvalue:.2g}; CD={cd:.3f}; "
            + ", ".join(f"{k}={v:.2f}" for k, v in rk.items()))
        say("Within CD of the best: " + ", ".join(k for k, v in rk.items() if v - rk.iloc[0] < cd))
        say("Significantly worse than F-DBCV: " + ", ".join(k for k, v in rk.items() if v - rk["F_DBCV"] >= cd))
        wil_table(R, [("F_DBCV", c) for c in IDX[1:] + ["CDbw"]], f"Wilcoxon + Holm (F-DBCV family), {truth}")
        cols = ["F_DBCV", "DBCV_t3", "DBCV_t5", "DBCV_t7", "Bedalli_FS", "neg_PE", "FS"]
        Rpc = rho_frame(m, cols, "PC")
        say("Mean correlation with PC: " + ", ".join(f"{c}={Rpc[c].mean():.3f}" for c in cols))
        P = rho_frame(m, cols, truth, fn=partial_rho, z="PC")
        say(f"Partial rho given PC ({truth}): " + ", ".join(f"{c}={P[c].mean():.3f}" for c in cols))
        wil_table(P, [("F_DBCV", c) for c in cols[1:]], f"Partial rho (PC fixed) Wilcoxon + Holm, {truth}")
    # by algorithm family (FRI); data sets with at least 5 candidates; the three Ienco-Bordogna variants pooled
    fam = m.candidate.str.split(" ").str[0]
    fam = fam.where(~fam.str.startswith("IB-"), "Ienco-Bordogna (all three)")
    rows = []
    for name, mm in [(f, m[fam == f]) for f in fam.unique()] + [("IB-FCore", m[m.candidate.str.startswith("IB-FCore")])]:
        R = rho_frame(mm, ["F_DBCV", "DBCV_t5", "PC", "Bedalli_FS"], "FRI")
        R = R[mm.groupby("dataset").size().reindex(R.dataset).values >= 5]
        rows.append(dict(family=name, dataset=len(R), **R[["F_DBCV", "DBCV_t5", "PC", "Bedalli_FS"]].mean().round(3).to_dict()))
    say("\nMean rho by family (FRI)\n" + pd.DataFrame(rows).to_string(index=False))
    # selection (Table 5)
    S = []
    for v, d in m.groupby("dataset"):
        r = dict(dataset=v, best_ARI=d.ARI.max())
        for c in IDX + ["CDbw"]:
            dd = d.dropna(subset=[c]); r[c] = dd.loc[dd[c].idxmax(), "ARI"] if len(dd) else np.nan
        S.append(r)
    S = pd.DataFrame(S)
    say(f"\nTable 5 (selection). Data sets with a candidate > 0.95: {(S.best_ARI > 0.95).sum()}, mean best ARI {S.best_ARI.mean():.3f}")
    for c in IDX + ["CDbw"]:
        x = S[[c, "best_ARI"]].dropna()
        say(f"  {c}: n={len(x)}, >0.95={(x[c] > 0.95).sum()}, >0.80={(x[c] > 0.8).sum()}, "
            f"mean ARI={x[c].mean():.3f}, regret={(x.best_ARI - x[c]).mean():.3f}")
    rng = np.random.default_rng(0); rows = []
    for b in ["DBCV_t5", "DBCV_t7", "DBCV_t3", "PC", "neg_PE"]:
        ok = S[["F_DBCV", b]].dropna(); dlt = (ok.F_DBCV - ok[b]).values
        bs = [rng.choice(dlt, len(dlt)).mean() for _ in range(10000)]
        rows.append((b, dlt.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), wilcoxon(ok.F_DBCV, ok[b]).pvalue))
    T = pd.DataFrame(rows, columns=["b", "mean_diff", "CI_low", "CI_high", "p"]); T["p_Holm"] = holm(T.p)
    say("Selection difference (F-DBCV - b)\n" + T.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    # relation of the noise-excluding indices with coverage
    Rc = rho_frame(m, ["DCSI", "VIASCKDE", "CDbw", "FRI"], "cov")
    say("Mean correlation with cov: " + ", ".join(f"{c}={Rc[c].mean():.3f}" for c in Rc.columns[1:]))


def part_b():
    e = pd.read_csv(os.path.join(OUT, "exp2_ablation_row_order.csv"))
    b = pd.read_csv(os.path.join(OUT, "exp2_candidates.csv"))
    m = b.merge(e, on=["dataset", "candidate"], suffixes=("", "_v4"))
    say(f"\n## B. Ablations and row order ({len(m)} candidates)")
    say(f"Reproduction: max|F_DBCV - F_DBCV_v4| = {np.nanmax(np.abs(m.F_DBCV - m.F_DBCV_v4)):.2e}")
    cols = ["F_DBCV", "F_DBCV_crisp_core", "DBCV_t5", "cov", "PCxDBCV_t5", "PC", "F_DBCV_lex", "DBCV_lex_t5"]
    ords = sorted({int(c.split("_o")[1]) for c in m.columns if c.startswith("F_DBCV_o")})
    m["F_DBCV_mean"] = m[[f"F_DBCV_o{o}" for o in ords]].mean(axis=1)
    m["DBCV_t5_mean"] = m[[f"DBCV_t5_o{o}" for o in ords]].mean(axis=1)
    m["DBCV_t7_mean"] = m[[f"DBCV_t7_o{o}" for o in ords]].mean(axis=1)
    for truth in ["FRI", "ARI"]:
        R = rho_frame(m, cols + ["F_DBCV_mean", "DBCV_t5_mean"], truth, by=("group", "dataset"))
        G = R.groupby("group")[cols + ["F_DBCV_mean", "DBCV_t5_mean"]].mean().reindex(GROUPS)
        G.loc["All"] = R[cols + ["F_DBCV_mean", "DBCV_t5_mean"]].mean()
        say(f"\nTable 4 ({truth})\n" + G.T.round(3).to_string())
        wil_table(R, [("F_DBCV", "F_DBCV_crisp_core"), ("F_DBCV_crisp_core", "DBCV_t5"), ("F_DBCV", "cov"),
                      ("F_DBCV", "PCxDBCV_t5"), ("F_DBCV_lex", "DBCV_lex_t5"), ("F_DBCV_lex", "F_DBCV")],
                  f"Ablation Wilcoxon + Holm ({truth})")
        R2 = rho_frame(m, ["F_DBCV_mean", "DBCV_t5_mean", "DBCV_t7_mean", "F_DBCV"], truth)
        wil_table(R2, [("F_DBCV_mean", "DBCV_t5_mean"), ("F_DBCV_mean", "DBCV_t7_mean"), ("F_DBCV_mean", "F_DBCV")],
                  f"Row-order mean Wilcoxon + Holm ({truth})")
    Rc = rho_frame(m, ["F_DBCV", "DBCV_t5"], "cov")
    P = rho_frame(m, ["F_DBCV", "DBCV_t5"], "FRI", fn=partial_rho, z="cov")
    say("Partial rho given cov (FRI): " + ", ".join(f"{c}={P[c].mean():.3f}" for c in ["F_DBCV", "DBCV_t5"]))
    wil_table(P, [("F_DBCV", "DBCV_t5")], "Partial rho (cov fixed)")
    rng_f = m[[f"F_DBCV_o{o}" for o in ords] + ["F_DBCV"]].agg(lambda r: r.max() - r.min(), axis=1)
    rng_d = m[[f"DBCV_t5_o{o}" for o in ords] + ["DBCV_t5"]].agg(lambda r: r.max() - r.min(), axis=1)
    say(f"\nRow order ({len(ords)} random orders + original): range per candidate, F_DBCV median {rng_f.median():.3f}, "
        f"90% {rng_f.quantile(.9):.3f}, max {rng_f.max():.3f}; DBCV_t5 median {rng_d.median():.3f}, "
        f"90% {rng_d.quantile(.9):.3f}, max {rng_d.max():.3f}")
    rows = []
    for o in ords:
        cs = {f"F_DBCV_o{o}": "F_DBCV", f"DBCV_t5_o{o}": "DBCV_t5", f"DBCV_t7_o{o}": "DBCV_t7", f"DBCV_t3_o{o}": "DBCV_t3"}
        mm = m.drop(columns=list(cs.values())).rename(columns=cs)
        for truth in ["FRI", "ARI"]:
            R = rho_frame(mm, list(cs.values()) + ["PC"], truth)
            r = dict(order=o, truth=truth, **{c: R[c].mean() for c in R.columns[1:]})
            for bb in ["DBCV_t5", "DBCV_t7", "DBCV_t3", "PC"]:
                ok = R[["F_DBCV", bb]].dropna(); r[f"p_{bb}"] = wilcoxon(ok.F_DBCV, ok[bb]).pvalue
            rows.append(r)
    O = pd.DataFrame(rows); O.to_csv(os.path.join(OUT, "exp2_row_order_stats.csv"), index=False)
    for truth in ["FRI", "ARI"]:
        Ot = O[O.truth == truth]
        say(f"{truth}: " + ", ".join(f"{c}: {Ot[c].min():.3g}..{Ot[c].max():.3g}" for c in O.columns if c not in ("order", "truth")))


def part_c():
    df = pd.read_csv(os.path.join(OUT, "exp3_candidates.csv"))
    df["noise"] = df.dataset.str.extract(r"_noise(\d+)").astype(float)
    say(f"\n## C. Experiment 3 ({df.dataset.nunique()} data sets, {len(df)} candidates)")
    cols = ["F_DBCV", "DBCV_t3", "DBCV_t5", "DBCV_t7", "PC", "neg_PE", "FS", "Bedalli_FS", "VIASCKDE"]
    R = rho_frame(df, cols, "FRI").merge(df.groupby("dataset").noise.first().reset_index(), on="dataset")
    T = R.groupby("noise")[cols].mean()
    T.loc["Slope per 10%"] = [np.polyfit(T.index[:5] / 10, T[c].iloc[:5], 1)[0] for c in cols]
    say("Table 6: mean rho (FRI)\n" + T.round(3).to_string())
    P = rho_frame(df, ["F_DBCV", "DBCV_t3", "DBCV_t5", "DBCV_t7"], "FRI", fn=partial_rho, z="PC")
    P = P.merge(df.groupby("dataset").noise.first().reset_index(), on="dataset")
    say("Partial rho given PC (FRI)\n" + P.groupby("noise").mean(numeric_only=True).round(3).to_string())


def part_d():
    d = pd.read_csv(os.path.join(OUT, "exp6_candidates.csv"))
    say(f"\n## D. Experiment 6 ({d.dataset.nunique()} data sets, {len(d)} candidates)")
    say("Mean PC by level: " + d.groupby("level").PC.mean().round(3).to_string().replace("\n", "; "))
    cols = ["F_DBCV", "DBCV_t5", "DBCV_argmax", "VIASCKDE", "Bedalli_FS", "FS", "neg_PE", "PC", "cov"]
    for lev in sorted(d.level.unique(), reverse=True):
        R = rho_frame(d[d.level == lev], cols, "ARI_structure")
        say(f"Table 7, level {lev} (ARI_structure): " + ", ".join(f"{c}={R[c].mean():.3f}" for c in cols))
    for truth in ["ARI_structure", "FRI"]:
        R = rho_frame(d, cols, truth, by=("group", "dataset"))
        G = R.groupby("group")[cols].mean().reindex(GROUPS[:4]); G.loc["All"] = R[cols].mean()
        say(f"\nTable 7, three levels pooled ({truth})\n" + G.T.round(3).to_string())
        wil_table(R, [("F_DBCV", c) for c in cols[1:]], f"Experiment 6 Wilcoxon + Holm, {truth}")


def part_e():
    say("\n## E. Experiments 1 and 4")
    d1 = pd.read_csv(os.path.join(OUT, "exp1_crisp_reduction.csv"))
    say(f"Experiment 1: {len(d1)} crisp partitions, max|F-DBCV - hdbscan DBCV| = {d1.abs_diff.max():.2e}; "
        f"MST spread > 0.01: {(d1.MST_tie_spread > 0.01).sum()}/{len(d1)}, median {d1.MST_tie_spread.median():.3f}, "
        f"max {d1.MST_tie_spread.max():.3f}")
    s = pd.read_csv(os.path.join(OUT, "exp1_row_order.csv"))
    say(f"hdbscan DBCV, 20 row orders: {len(s)} partitions, range median {s.range.median():.2f}, max {s.range.max():.2f}, "
        f"std median {s['std'].median():.3f}")
    t = pd.read_csv(os.path.join(OUT, "exp1_mst_ties.csv"))
    say(f"MST edges equal to a core distance: {t.equal_to_core_distance.sum()}/{t.edges.sum()} "
        f"({t.equal_to_core_distance.sum() / t.edges.sum():.1%}), at least {(t.equal_to_core_distance / t.edges).min():.0%} per cluster, {len(t)} clusters")
    k = pd.read_csv(os.path.join(OUT, "exp4_bridge.csv"))
    say("Experiment 4 (Fig. 4), mean and std:\n" + k.groupby(["family", "t"])[["F_DBCV", "DBCV_argmax"]].agg(["mean", "std"]).round(3).to_string())


def part_f():
    say("\n## F. Experiment 5 (sensitivity and runtime)")
    g = pd.read_csv(os.path.join(OUT, "exp5_grid.csv"))
    say(f"Grid L=20 against the exact integral: mean absolute error {np.abs(g.L20 - g.exact).mean():.3f}, max {np.abs(g.L20 - g.exact).max():.3f}")
    a = pd.read_csv(os.path.join(OUT, "exp5_alpha0.csv"))
    say("Mean rho by alpha0 (FRI)\n" + a.groupby(["group", "alpha0"]).rho.mean().unstack().round(3).to_string())
    m = pd.read_csv(os.path.join(OUT, "exp5_m.csv"))
    say("Mean rho by m (FRI)\n" + m.groupby(["group", "m_type"]).rho.mean().unstack().round(3).to_string())
    say("TwoNN estimates (2-D): " + ", ".join(f"{v:.2f}" for v in m[(m.group == "Synthetic 2-D") & (m.m_type == "TwoNN")].m))
    t = pd.read_csv(os.path.join(OUT, "exp5_runtime.csv"))
    say("Runtime (s)\n" + t.round(2).to_string(index=False))


if __name__ == "__main__":
    for p in sys.argv[1] if len(sys.argv) > 1 else "abcdef":
        globals()[f"part_{p}"]()
    with open(os.path.join(OUT, "summary.txt"), "w") as fh:
        fh.write("\n".join(LOG) + "\n")
