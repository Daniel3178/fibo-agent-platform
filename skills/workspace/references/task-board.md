# Research task board

Checked against `origin/main` at `8cbf973` on 2026-12-22. The team's TODO list is the authority on assignees and deadlines; ask the user when it matters. This file records what the code says about each task. **Update a row when its task lands**, in the same feature as the work.

Code locations are in `experiments/neural_SDE/` unless a path says otherwise. **(unmerged)** means it is only on `feat/synthetic-futures-analysis`, which contains open PR 25 and merges into `main` without conflicts.

The IDs G4, S9 and S13 do not exist in the TODO.

## Setup

| Task | State |
|---|---|
| Merge multi-asset pipeline into `main` | **Done** (PRs 26, 27, 29) |
| Merge evaluation and preprocessing work into `main` | Open: `feat/synthetic-futures-analysis`. The older branches `data-analysis` (PR 22), `multi-asset-fibonacci` and `multiasset-portfolio-extention` hold portfolio analysis scripts that were never merged |
| Define T1-T2 and conditioning windows | Open. Proposal in `fibo:experiment-protocol` |
| Common evaluation and metrics framework | Partly there: `path_metrics.py`, `evaluate_multi.py`, and `end_to_end/` (unmerged) |

## Gating interpretability (skill: `sde-gating`)

| ID | Task | What exists |
|---|---|---|
| G1 | Rollouts with gate probabilities | `gating_diagnostics/temporal.py` (Exp 4). `analysis/synthetic_futures/rollouts.py` (unmerged) |
| G2 | Plot gates next to synthetic prices | `gating_diagnostics/temporal_plots.py`. `analysis/synthetic_futures/plots.py` (unmerged) |
| G3 | Independent event labels | `fibonacci_state_detection.py`. Bounce and Break labels need 9 future days |
| G5 | Confusion matrix, macro-F1, precision, recall | `end_to_end/measurements.py` `confusion_metrics` (unmerged) gives macro-F1 and balanced accuracy. Missing: event-vs-gate wiring in the paper's train/test layout |
| G6 | Ablation of gate features | Done for the single-asset gate, 3 seeds: `study/gate_input_features_results.md`. Missing: joint model, more seeds |
| G7 | Ablation of regularisers | Done with 1 seed. `mutual_info` has no reported result. Missing: more seeds |

## Statistical fidelity (skill: `stat-fidelity`)

| ID | Task | What exists |
|---|---|---|
| S1 | TimeGAN | Nothing |
| S2 | QuantGAN | Nothing |
| S3 | Correlated GBM | `amgm/data/neural_SDE_multi.py` `SyntheticCorrelatedGBMDataset` is a training data set with known truth, **not** a calibrated baseline. A single-asset GBM reference is in `analysis/synthetic_futures/` (unmerged) |
| S4 | Rollouts of all models over the same periods | `evaluate_multi.py` does this for the joint configs and Vasicek, but on origins inside the training period |
| S5 | Mean and standard deviation | `path_metrics.simple_returns`. The paper specifies log returns |
| S6 | Skewness, kurtosis, distributions | `path_metrics.ks_distance`. Missing: skewness, excess kurtosis, Wasserstein-1 |
| S7 | Return autocorrelation | `path_metrics.lag1_autocorr`. Missing: lags 1-20 and the RMSE |
| S8 | Volatility clustering | Same, on absolute returns |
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
| F4 | Trading assumptions, costs, sizing | In progress in the team. Ask for the current version before assuming any |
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
