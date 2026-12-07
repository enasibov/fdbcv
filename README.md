# F-DBCV: a membership-aware validity index for fuzzy density-based clustering

Code, raw results and figures for the manuscript *A membership-aware validity index for fuzzy density-based clustering* (F-DBCV). F-DBCV generalises DBCV to fuzzy density-based partitions: it computes DBCV on the α-cuts of the memberships, with membership-weighted core distances, and integrates the level scores over α.

## Using the index

```python
import numpy as np
from scipy.spatial.distance import cdist
from fuzzy_density_validity import f_dbcv

D = cdist(X, X)                  # n x n distance matrix (any dissimilarity)
U = ...                          # n x k memberships, row sums <= 1 (1 - row sum = noise degree)
score = f_dbcv(D, U, m=X.shape[1], alpha0=0.5, grid=20)   # grid=None: exact integral
```

`f_dbcv(..., mst="hdbscan")` (default) uses the MST construction of `hdbscan.validity`, so F-DBCV equals `hdbscan.validity_index` on crisp labels. `mst="lex"` gives the order-independent tie-breaking rule R_lex.

## Repository layout

| Path | Contents |
|---|---|
| `fuzzy_density_validity.py` | F-DBCV (`weighted_core_distance`, `_level_score`, `f_dbcv`), crisp DBCV, coverage, fuzzy silhouette, helpers |
| `algorithms_and_indices.py`, `algorithms_extra.py` | Candidate algorithms (FN-DBSCAN, FJP, Bedalli et al., Ienco–Bordogna, HDBSCAN soft, FCM) and compared indices (DCSI, VIASCKDE, Xie–Beni, PC, PE, Bedalli silhouette, fuzzy Rand index), Levenshtein distance, Nemenyi CD, ARFF reader |
| `data_sets.py` | Synthetic, high-dimensional, real and relational data sets of Experiments 2–3 |
| `data/benchmark/` | ARFF files from the `deric/clustering-benchmark` repository |
| `results/` | Raw per-candidate results (CSV) and the statistics summary `summary.txt` |
| `figures/` | Figures 1–4 of the manuscript |

## Manuscript ↔ scripts

| Manuscript | Script | Output in `results/` |
|---|---|---|
| Experiment 1: crisp reduction, MST ties | `exp1_crisp_reduction.py` | `exp1_crisp_reduction.csv` |
| Experiment 1: row order (Fig. 2), structural ties | `exp_supplementary.py a` | `exp1_row_order.csv`, `exp1_mst_ties.csv` |
| Experiment 2: 43 data sets, 1,994 candidates (Tables 3, 5; Fig. 3) | `exp2_3_candidates.py 2`, then `exp2_3_ienco_bordogna.py 2` (adds the Ienco–Bordogna candidates) | `exp2_candidates.csv` |
| Experiment 2: ablations, CDbw, DCSI, R_lex, 10 row orders (Table 4) | `exp2_ablation_row_order.py [workers] [orders]` | `exp2_ablation_row_order.csv` |
| Experiment 3: noise (Table 6) | `exp2_3_candidates.py 3`, then `exp2_3_ienco_bordogna.py 3` | `exp3_candidates.csv` |
| Experiment 4: bridge (Fig. 4); Example 1 | `exp_supplementary.py c`, `exp_supplementary.py d` | `exp4_bridge.csv`, `example1.txt` |
| Experiment 5: sensitivity; running time | `exp5_sensitivity.py`; `exp_supplementary.py e` | `exp5_grid.csv`, `exp5_alpha0.csv`, `exp5_m.csv`; `exp5_runtime.csv` |
| Experiment 6: crispness independent of structure (Table 7) | `exp6_crispness.py [workers]` | `exp6_candidates.csv` |
| All statistics (Spearman ρ, Friedman–Nemenyi, Wilcoxon with Holm, partial correlations, selection) | `analysis.py` | `summary.txt`, `exp2_candidates_merged.csv`, `exp2_rho_FRI.csv`, `exp2_rho_ARI.csv`, `exp2_row_order_stats.csv` |
| Figures 1–4 | `figures.py` (after `analysis.py`) | `figures/` |

Holm families: for one ground truth (FRI or ARI), all comparisons of F-DBCV with the other indices.

### Main columns of the result files

| Column | Meaning |
|---|---|
| `group`, `dataset`, `candidate` | Data-set group, data set, candidate partition (algorithm and parameters) |
| `FRI`, `ARI` | Fuzzy Rand index and ARI against the ground truth |
| `F_DBCV` | F-DBCV (α0 = 0.5, L = 20) |
| `DBCV_t3`, `DBCV_t5`, `DBCV_t7` | DBCV of the partition thresholded at τ = 0.3, 0.5, 0.7 |
| `neg_XB`, `neg_PE` | −Xie–Beni and −partition entropy (larger is better for every index) |
| `cov` | Coverage (mean total membership) |
| `F_DBCV_o{i}`, `DBCV_t5_o{i}` | Values under random row order *i* |
| `level`, `ARI_structure` (Exp. 6) | Target PC of the fuzzified candidate; ARI of its crisp structure |
| `noise` in data-set names | Percentage of uniform noise points, e.g. `moons_noise10` |

## Reproducing

```bash
pip install -r requirements.txt
python analysis.py     # statistics from the stored CSVs (seconds)
python figures.py      # figures
```

Re-running the experiments regenerates the CSVs; Experiments 2, 3 and 6 take hours (`exp2_3_candidates.py`, `exp2_ablation_row_order.py` and `exp6_crispness.py` accept a number of worker processes). The stored results were produced with `hdbscan` 0.8.44 and `cdbw` 0.2; the row-order dependence of DBCV studied in the paper means that a different MST construction gives different DBCV and F-DBCV values.

## License

The code is released under the MIT License (see `LICENSE`). The benchmark data files in `data/benchmark/` come from `deric/clustering-benchmark` and keep the terms of their original sources.
