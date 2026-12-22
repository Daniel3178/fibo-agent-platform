# Research task board

Checked against `origin/main` at `ff7a56f` on 2026-12-22. The team's TODO list is the authority on assignees and deadlines; ask the user when it matters. This file records what the code says about each task. **Update a row when its task lands**, in the same feature as the work.

Code locations are in `experiments/neural_SDE/` unless a path says otherwise. **(open PR)** means it is in the stacked PRs 31, 32, 33 and 34, which are not merged yet and must be merged in that order.

The IDs G4, S9 and S13 do not exist in the TODO.

## Setup

| Task | State |
|---|---|
| Merge multi-asset pipeline into `main` | **Done** (PRs 26, 27, 29) |
| Merge evaluation and preprocessing work into `main` | **Done** for PRs 25 and 30 (`end_to_end/`, `analysis/synthetic_futures/`). The older branches `data-analysis` (PR 22), `multi-asset-fibonacci` and `multiasset-portfolio-extention` hold portfolio analysis scripts that were never merged |
| Define T1-T2 and conditioning windows | Open. Proposal in `fibo:experiment-protocol`, and as `PERIODS["proposal"]` in `experiments/research/config.py` (open PR) |
| Common evaluation and metrics framework | `experiments/research/` (open PR): one configuration, split, generator interface, run folder, metrics and report. Its README explains how to add a generator, metric or experiment |

## Gating interpretability (skill: `sde-gating`)

| ID | Task | What exists |
|---|---|---|
| G1 | Rollouts with gate probabilities | `gating_diagnostics/temporal.py` (Exp 4). `analysis/synthetic_futures/rollouts.py` |
| G2 | Plot gates next to synthetic prices | `gating_diagnostics/temporal_plots.py`. `analysis/synthetic_futures/plots.py` |
| G3 | Independent event labels | `fibonacci_state_detection.py`. Bounce and Break labels need 9 future days |
| G5 | Confusion matrix, macro-F1, precision, recall | `end_to_end/measurements.py` `confusion_metrics` gives macro-F1 and balanced accuracy. Missing: event-vs-gate wiring in the paper's train/test layout |
| G6 | Ablation of gate features | Done for the single-asset gate, 3 seeds: `study/gate_input_features_results.md`. Missing: joint model, more seeds |
| G7 | Ablation of regularisers | Done with 1 seed. `mutual_info` has no reported result. Missing: more seeds |

## Statistical fidelity (skill: `stat-fidelity`)

| ID | Task | What exists |
|---|---|---|
| S1 | TimeGAN | Nothing |
| S2 | QuantGAN | Nothing |
| S3 | Correlated GBM | `amgm/data/neural_SDE_multi.py` `SyntheticCorrelatedGBMDataset` is a training data set with known truth, **not** a calibrated baseline. Calibrated: `gbm_train` and `gbm_history` in `experiments/research/generators/` (open PR) |
| S4 | Rollouts of all models over the same periods | `Run.rollouts()` in `experiments/research/runs.py` (open PR) for the Neural SDEs, GBM and Vasicek, on test origins. Missing: TimeGAN, QuantGAN. `evaluate_multi.py` uses origins inside the training period |
| S5 | Mean and standard deviation | Code ready (open PR): `experiments/research/notebooks/04_univariate_fidelity.ipynb`. Missing: the full-size run, after T1-T2 is decided |
| S6 | Skewness, kurtosis, distributions | Same notebook |
| S7 | Return autocorrelation | Same notebook, lags 1-20 with RMSE |
| S8 | Volatility clustering | Same notebook, on absolute and squared returns |
| S10 | Correlation matrices | `path_metrics.correlation_error` |
| S11 | Matrix differences | Same: MAE and Frobenius. The paper asks for off-diagonal RMSE |
| S12 | Lead-lag | `path_metrics.cross_correlation`, lags -5 to 5 |
| S14 | Equal-weight portfolios | Nothing |
| S15 | Portfolio returns and volatility | Nothing |
| S16 | Drawdown | `path_metrics.max_drawdown`, per asset |
| S17 | Portfolio tail risk | `path_metrics.tail_dependence` is related but pairwise |

## Financial utility (skill: `fin-utility`)

| ID | Task | What exists |
|---|---|---|
| F1-F3 | Mean-reversion, drawdown-sensitive, relative-value strategies | Nothing |
| F4 | Trading assumptions, costs, sizing | In progress in the team. Ask for the current version before assuming any. `TradingRules` in `experiments/research/strategies/base.py` (open PR) holds placeholders |
| F5-F10 | Run and compare strategies | Nothing |
| no ID | 14-day cross-asset hedging | Protocol file in `PAPER`. No code |

## Paper (skill: `paper`)

| ID | Task | State |
|---|---|---|
| P1 | Setup and implementation | In progress |
| P2-P4 | Results sections | Waiting for the experiments |
| P5 | Tables and figures | Open |
| P6-P7 | Integration and final review | Open |

## Open questions for the team

- Is Chronos a baseline? The paper lists it, the TODO does not.
- Is hedging, the strategy comparison, or both the main financial-utility result?
