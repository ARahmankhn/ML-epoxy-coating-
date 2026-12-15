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

## Scripts (Python 3; `pip install -r requirements.txt`)
Run from the repository root, in this order. Outputs go to `results/` and `figs/`.

| Script | Paper item |
|---|---|
| `src/common.py`, `src/models9.py` | shared code: data loading, GP, RF, grouped CV; the nine models and their tuning grids (Table S2) |
| `src/01_models.py` | Table 3, Figure 2a,b (nine models, 10 x grouped 10-fold CV) |
| `src/02_protocol.py` | Table 2, Figures 2c and S1 (validation-protocol sensitivity) |
| `src/03_prospective_calibration.py` | Table 4, Figure 3 (prospective test); Table 5, Figure 4 (calibration); reported-uncertainty check |
| `src/04_interpretation.py` | Table 6 (ANOVA), Shapley values, GP surfaces, in-range optimum (Figure S2) |
| `src/new_analyses.py` | per-point-noise GP, one-hot M_Wc, calibration intervals, Shapley with grid background, interaction tests |
| `src/shapley_initial.py`, `src/sobol_grid.py`, `src/confounding.py` | Shapley on the 32 initial runs, variance shares, design confounding |
| `src/benchmark.py`, `src/bench_summary.py` | selection benchmark, Table 7 (`python3 src/benchmark.py 100 results/al_benchmark_final.csv`, about 30 min on 2 cores) |
| `src/05_figures.py` | Figures 1-6 and S1 |
| `src/06_key_results.py` | collects every number in the paper into `results/KEY_RESULTS.md` |
| `src/reproduce.py` | quick check: GP and RF cross-validation (about 40 s) |

## Contents of this repository
- `code` - early exploratory Colab notebook (32-run initial design only).

