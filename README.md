# Persistence of miscoverage in online-calibrated day-ahead electricity price intervals

Code for the manuscript *"Persistence of miscoverage in online-calibrated day-ahead electricity price intervals"* . The repository is anonymized for peer review.

The study measures **persistence of miscoverage**, the recurrence of a miss in the same delivery hour on consecutive days, by

  Δ = p₁₁ − p₀₁,

the difference between the probability of miscoverage after a miscoverage and after a coverage, pooled over the 24 delivery hours. It proposes two remedies: a **lagged miscoverage term** in online quantile tracking (OQT) and **persistence-constrained tuning** (Algorithm 1 of the paper). The evaluation covers six base models in Germany and Spain and two in France (July 2021 – September 2025), with confirmation in Belgium and in the twelve months October 2025 – September 2026.

Code comments are partly written in Chinese. Function names, command-line options and all outputs used in the paper are in English or explained below.

## 1. Where the methods are

| Paper                                                                 | Code                                                                                                                                                                                 |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Scaled two-sided scores, Eqs. (1)–(2)                                 | `calib.py` (`calibrate`), `exp1.py` (`run_method`)                                                                                                                                   |
| Persistence measure Δ, Eq. (3)                                        | `posthoc/t23_temporal_effect.py` (`miss_matrix`, `transitions`, `clustering`); daily transition counts in `posthoc/t33_benchmark_frontier.py`                                        |
| Online quantile tracking, Eqs. (4)–(6)                                | basic OQT: `posthoc/t20_hour_only.py` (`hour_only`); shared intercept / state terms: `calib.py` (`mgoqt_asym`, `mgoqt_pooled_asym`), `posthoc/t32_pareto_frontier.py` (`run_config`) |
| Lagged miscoverage term, Eq. (7)                                      | `posthoc/lagmiss.py` (`hour_lag1`, `calibrate_lag1`)                                                                                                                                 |
| Persistence-constrained tuning, Algorithm 1                           | `posthoc/t36_forward_selection.py` (`pick_rule`, `choose`, `forward`)                                                                                                                |
| Benchmarks: rolling CQR, ACI, Mondrian CQR, shrinkage, MVP            | `calib.py`, `groups_learned.py`, via `exp1.run_method`                                                                                                                               |
| CPI (conformal PI control)                                            | `calib_ext.py` (`calibrate_cpid`)                                                                                                                                                    |
| AgACI, DtACI, SPCI, PID control with a scorecaster                    | `posthoc/agaci.py`, `posthoc/dtaci.py`, `posthoc/spci.py`, `posthoc/cpid_sc.py`                                                                                                      |
| Interval score, coverage tests, block bootstrap, Diebold–Mariano test | `evalstats.py`, `posthoc/sets.py`                                                                                                                                                    |

## 2. Requirements

- Python ≥ 3.10 (the results were produced with Python 3.12).
- Packages: see `requirements.txt`; `requirements-lock.txt` lists the exact versions of the original environment.
- A GPU is recommended for the neural base models (TFT, TCN, MLP, DDNN). LEAR re-estimation and the calibrators run on CPU and can be parallelized with `--n-jobs` / `--jobs`.
- An ENTSO-E Transparency Platform API token in the environment variable `ENTSOE_TOKEN`. No token is stored in the code.

## 3. Repository layout

| Path                                                                                                                                                               | Content                                                                                                                                        |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `download_entsoe.py`                                                                                                                                               | Downloads prices, load, wind and solar forecasts and net positions from ENTSO-E into `data/raw/`                                               |
| `build_panel.py`                                                                                                                                                   | Hourly panel per market: alignment to local delivery days, aggregation of 15-minute series, derived variables                                  |
| `dataset.py`, `periods.py`                                                                                                                                         | Information-set rules (what is known at gate closure on day t−1), time partition from `data/splits/periods.yaml`, conservative information set |
| `lear.py`, `run_lear.py`                                                                                                                                           | LEAR re-estimated daily on four calibration windows; QRA on a 182-day window                                                                   |
| `nets.py`, `tft_dev.py`, `run_tft.py`, `select_backbone.py`                                                                                                        | Multi-quantile TFT, TCN and MLP: hyperparameter selection, monthly retraining, choice of the main base model                                   |
| `dnn.py`, `run_dnn.py`                                                                                                                                             | DDNN (Johnson's SU distributional network, four-member ensemble)                                                                               |
| `cache.py`                                                                                                                                                         | Append-only cache of base forecasts (`data/cache/<market>/<information set>/<method>/`)                                                        |
| `calib.py`, `calib_ext.py`, `groups_learned.py`                                                                                                                    | Calibrators and market-state groups                                                                                                            |
| `exp1.py`, `bench_ext.py`, `bench_deep.py`, `bench_base.py`                                                                                                        | Default settings (development period) and evaluation of the calibrators on each base model                                                     |
| `evalstats.py`                                                                                                                                                     | Coverage, Kupiec and Christoffersen tests, block bootstrap, Diebold–Mariano test                                                               |
| `run_test.py`                                                                                                                                                      | Integrity checks and the single evaluation of the test period for Germany and Spain                                                            |
| `confirm_market.py`                                                                                                                                                | France and Belgium: data download, quality gate, sealed runs                                                                                   |
| `posthoc/`                                                                                                                                                         | Analyses on the saved forecasts (numbered tasks); entry point `python -m posthoc.run`                                                          |
| `posthoc/t45_oot.py`                                                                                                                                               | Twelve months after the test period (October 2025 – September 2026)                                                                            |
| `make_table1.py`                                                                                                                                                   | Market-state group construction (Appendix A.2)                                                                                                 |
| `battery.py`, `audit_ga.py`, `edge_sens.py`, `diag_base.py`, `sim_exp2.py`, `sim_summary.py`, `summarize_preview.py`, `make_data_figures.py`, `make_v12_tables.py` | Diagnostics and analyses of earlier development stages, kept because registered runs and tests import them                                     |
| `tests/`                                                                                                                                                           | Unit and integration tests                                                                                                                     |
| `make_figures.py`                                                                                                                                                  | All figures of the paper, from `results/` (or from the task outputs in a full project)                                                         |
| `tools/collect_results.py`                                                                                                                                         | Copies the result tables of the paper from a full project into `results/`                                                                      |
| `tools/extract_fig1_window.py`                                                                                                                                     | Cuts the excerpt of the task-33 daily array that Fig. 1 needs                                                                                  |
| `data/splits/`                                                                                                                                                     | Frozen configuration files (time partition, state groups, selected settings)                                                                   |
| `results/`                                                                                                                                                         | Result tables of every analysis reported in the paper, with `MANIFEST.csv` (source run and SHA-256)                                            |

Raw data, panels and forecast caches are not included (they are large and can be rebuilt with the scripts below). ENTSO-E data are subject to the terms of use of the Transparency Platform.

## 4. Where each table and figure comes from

Task numbers refer to `posthoc/run.py`; the outputs of each task are in `results/<task>/`. All figures are drawn by `make_figures.py`, which only reads these outputs: `python make_figures.py` writes them to `figures/`. The daily arrays of task 33 are not included because of their size; Fig. 1 (a, b) reads a 91-day excerpt instead.

### Main text

| Item    | Content                                                                       | Source                                                                                                                                                                                                                 |
| ------- | ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Fig. 1  | Miscoverage in actual and random order (ACI, German TFT); p₀₁, p₁₁            | task 33 (`configs.csv`, `family_summary.csv`, `fig1_window_DE_tft_full.npz`)                                                                                                                                           |
| Fig. 2  | Framework                                                                     | PPTX                                                                                                                                                                                                                   |
| Table 1 | Base models                                                                   | `run_lear.py`, `run_tft.py`, `run_dnn.py`                                                                                                                                                                              |
| Table 2 | Calibrators and grids                                                         | `posthoc/t33_benchmark_frontier.py` (`configs`), `data/splits/`                                                                                                                                                        |
| Table 3 | Persistence of the benchmarks at default settings; tuned ACI and CPI families | task 29 (`metrics_all_bases.csv`), task 33 (`configs.csv`, `family_summary.csv`)                                                                                                                                       |
| Fig. 3  | (a) Δ in the 14 cases; (b) ACI in 2021–2022 against 2023–2025                 | tasks 33 and 34 (`periods.csv`)                                                                                                                                                                                        |
| Fig. 4  | (a) inheritance from the raw quantiles; (b, c) step-size path                 | task 34 (`transmission.csv`, `transmission_paths.csv`), task 36 (`paths_P1_D2.csv`)                                                                                                                                    |
| Fig. 5  | Persistence against interval score, TFT                                       | task 33 (`configs.csv`), task 36 (`forward_metrics.csv`)                                                                                                                                                               |
| Table 4 | Rolling selection; lag term; SPCI, PID, DtACI; conservative information set   | task 36 (`forward_metrics.csv`, rows with `info_set = conservative` for Panel C; `lag_compare.csv`), task 38 (`d_forward_metrics.csv`), task 42 (`dtaci_compare.csv`); intervals of medians: task 40 (`median_ci.csv`) |
| Fig. 6  | Weekly repetition and runs                                                    | task 37 (`multiday_risk.csv`)                                                                                                                                                                                          |
| Table 5 | Confirmation in Belgium                                                       | task 39 (`verdict.json`, `forward_metrics.csv`)                                                                                                                                                                        |

### Supplementary material

| Item                 | Source                                                                         |
| -------------------- | ------------------------------------------------------------------------------ |
| Fig. A.1             | panels from `build_panel.py`                                                   |
| Table A.1            | `dataset.py` (input definitions)                                               |
| Table A.2            | `tft_dev.py`, `data/splits/tft_dev_*.json`                                     |
| Table A.3, Table A.4 | task 15 (`base_accuracy.csv`, `state_group_sizes.csv`)                         |
| Table A.5            | `exp1.py tune`, `bench_ext.py tune`, `data/splits/exp1_calib_*`, `bench_ext_*` |
| Tables B.1–B.2       | task 29 (`metrics_all_bases.csv`), task 33                                     |
| Table B.3            | task 34 (`periods.csv`, `stratified.csv`)                                      |
| Table B.4            | task 34 (`transmission.csv`), task 36 (`paths_P1_D2.csv`)                      |
| Fig. B.1, Table B.5  | task 41 (`sim_mean.csv`, `sim_is_optimum.csv`)                                 |
| Tables B.6–B.8       | task 36 (`forward_metrics.csv`, `forward_choices.csv`, `fold_delta.csv`)       |
| Fig. B.2             | task 33 (`fig_frontiers_all_families`)                                         |
| Table B.9            | task 36 (`forward_metrics.csv`, rows with `info_set = conservative`)           |
| Table B.10           | task 36 (`lag_compare.csv`, `lag_theta_by_fold.csv`), task 40                  |
| Table B.11           | task 38 (`d_compare.csv`, `d_forward_metrics.csv`)                             |
| Table B.12           | task 42 (`dtaci_compare.csv`)                                                  |
| Table B.13           | task 43 (`delta_k.csv`)                                                        |
| Table B.14           | task 37 (`multiday_risk.csv`)                                                  |
| Table B.15           | task 44 (`decisions.csv`, `median_changes.csv`)                                |
| Tables B.16–B.18     | task 39; Belgian rows of tasks 42 and 44                                       |
| Table B.19           | task 45 (`results/t45_oot/`)                                                   |

## 5. Reproducing the results

Each script refuses to overwrite cached forecasts produced with a different configuration. Run the steps in this order.

### 5.1 Data

```
export ENTSOE_TOKEN=<your token>
python download_entsoe.py --markets DE ES
python build_panel.py --markets DE ES
```

France and Belgium are downloaded and built inside `confirm_market.py` (Section 5.5).

### 5.2 Base models

```
# LEAR and QRA (QRA needs 182 days of LEAR forecasts before its first month)
python run_lear.py lear --market DE --start 2019-04 --end 2025-09 --n-jobs 8
python run_lear.py qra  --market DE --start 2019-10 --end 2025-09

# Multi-quantile networks: hyperparameter selection, then monthly retraining
python tft_dev.py --market DE --kind TFT --jobs 8
python tft_dev.py --market DE --kind TCN --jobs 8
python tft_dev.py --market DE --kind MLP --jobs 8
python run_tft.py --market DE --kind TFT
python run_tft.py --market DE --kind TFT --stop-grad      # TFT variant (no gradients from auxiliary heads)
python run_tft.py --market DE --kind TCN
python run_tft.py --market DE --kind MLP
python select_backbone.py                                 # main base model (after DE and ES)

# DDNN
python run_dnn.py --market DE
```

Repeat each command with `--market ES`.

### 5.3 Default settings of the calibrators (July – December 2020)

```
python exp1.py tune --market DE
python exp1.py lock --market DE
python bench_ext.py tune --market DE      # CPI, tuned version
```

Repeat with `--market ES`. France and Belgium use the German values.

### 5.4 Test period, Germany and Spain

```
python run_test.py --check --run-tests
python run_test.py --confirm-test
```

### 5.5 France and Belgium

```
python download_entsoe.py --markets FR
python confirm_market.py gate
python confirm_market.py run --n-jobs 8 --jobs 8
python confirm_market.py open
```

Belgium follows the same steps with `--market BE` (`gate`, `run`, `open`); its `run` ends with task 39.

### 5.6 Analyses

```
python -m posthoc.run --list                                              # describes every task
python -m posthoc.run --tasks 3,15,20,21,23 --markets DE ES FR
python -m posthoc.run --tasks 28,29 --markets DE ES FR
python -m posthoc.run --tasks 30 --markets DE ES
python -m posthoc.run --tasks 32,33,34,36,37 --markets DE ES FR
python -m posthoc.run --tasks 38,40 --markets DE ES FR --n-jobs 8
python -m posthoc.run --tasks 41
python -m posthoc.run --tasks 42,43,44 --markets DE ES FR BE --n-jobs 8
python -m posthoc.run --tasks 15 --markets BE
```

Tasks run in their numbered order within one call. Each task writes to its own directory `data/meta/runs/posthoc/<task>_<time>_posthoc/` and appends a record (command, git commit, SHA-256 of the analysis code) to `data/meta/POSTHOC.json`. Several tasks recompute intervals from the cached forecasts and stop if they differ from the saved ones. The rule identifiers in comments and outputs (for example `R124`) refer to the internal analysis notes that fixed each analysis before it was run; these notes are not part of this repository, and the option `--protocol` can be omitted.

### 5.7 Twelve months after the test period

```
python -m posthoc.t45_oot panel --markets DE ES FR BE
python -m posthoc.t45_oot lear  --market DE --n-jobs 8     # repeat for ES, FR, BE
python -m posthoc.t45_oot qra   --market DE --n-jobs 8
python -m posthoc.t45_oot tft   --market DE
python -m posthoc.t45_oot calib --market DE
python -m posthoc.t45_oot judge
```

All outputs are written to `data/oot/`; the existing panels and caches are only read.

## 6. Tests

```
python -m pytest tests -q
```

Most tests use synthetic data. `tests/test_dataset.py`, `tests/test_invariants.py` and part of `tests/test_lear.py` check the built panels and report a failure, not a pass, until `build_panel.py` has been run. The scripts `tests/repro_epftoolbox.py`, `tests/repro_brusaferri.py`, `tests/repro_brusaferri_dnn.py` and `tests/compare_published.py` compare our implementations of LEAR, CPI and the DDNN with published reference code; they need that code and its data and are not part of the test suite.

## 7. License

Code: MIT License (see `LICENSE`). Data: ENTSO-E Transparency Platform, not redistributed here.
