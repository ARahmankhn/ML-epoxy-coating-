# ML-epoxy-coating-
ML in corrosion protection and epoxy coating development

Data and scripts for the manuscript "What can small-data machine learning reliably tell us about
self-healing epoxy coating design? A re-analysis of published impedance data" (A. Rahman).

## Data
`data/liu2024_measured.csv` - all 67 measured lg|Z|0.01Hz values (mean and SD) from Tables 2-4 of
Liu et al., npj Mater. Degrad. 8, 11 (2024), CC BY 4.0, with stage, round and rank; for the 30
model-proposed coatings also the predicted mean and SD reported in the source.
Transcription check: the main-effects ANOVA on the 32 initial runs reproduces 31.5 / 22.2 / 20.0 / 1.3 %
of the sum of squares (p = 0.001 / 0.006 / 0.010 / 0.80), and the reported-uncertainty coverage is 23% / 60%.

## Scripts (Python 3, numpy, scipy, pandas, scikit-learn, matplotlib)
| Script | What it does |
|---|---|
| `src/common.py` | data loading, GP (Matern-5/2 ARD + noise), RF, grouped CV, metrics |
| `src/reproduce.py` | reproduces the GP and RF pooled CV results (R2 0.834 / 0.696) and GP length scales |
| `src/new_analyses.py` | per-point-noise GP, one-hot M_Wc, calibration, Shapley with both backgrounds, Wilson CIs, interaction tests |
| `src/shapley_initial.py` | Shapley values from models trained on the 32 initial runs |
| `src/sobol_grid.py` | first-order and total variance shares over the 256-point grid |
| `src/confounding.py` | canonical correlations between UPy-D400 and the M_Wc x r interaction in the design |
| `src/benchmark.py` | semi-synthetic selection benchmark: `python3 src/benchmark.py 100 results/al_benchmark_final.csv` (~30 min on 2 cores) |
| `src/bench_summary.py` | final-round table, paired Wilcoxon tests vs random |
| `src/figures_1_2_4.py`, `src/figure6.py` | Figures 1, 2, 4 and 6 |

Run from the repository root, e.g. `python3 src/new_analyses.py`. Outputs go to `results/` and `figs/`.

## Contents of this repository
- `code` - early exploratory Colab notebook (32-run initial design only).

## Note
The nine-model comparison, protocol-sensitivity and prospective-test scripts named in the paper
(src/01_models.py to src/05_figures.py) are not in this package and should be added before submission.
