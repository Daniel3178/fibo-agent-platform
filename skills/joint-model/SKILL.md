---
name: joint-model
description: The multi-asset (joint, portfolio) Neural SDE in fibonacci_neural_sde. Use to understand, train, sample, evaluate or change the model for several assets, including the shared portfolio context, the learned correlation matrix R and its Cholesky factor, the multivariate Gaussian likelihood, Experiment 3 configurations (exp3_independent, exp3_corr_only, exp3_context_only, exp3_full), portfolios or baskets, correlated rollouts, and evaluate_multi / path_metrics. Builds on sde-gating.
---

# Joint multi-asset Neural SDE

On `main` since December 2026. Paths are relative to the root of `fibonacci_neural_sde`, line numbers refer to `8cbf973`. Read `fibo:sde-gating` for the experts and the gate, which are the same here.

## 1. The model

`NeuralSDEMoEMultiAsset` in `amgm/models/mlp_multi.py`. N assets, one shared set of weights for encoder, gate and experts.

| Step | Formula | Shape | Line |
|---|---|---|---|
| Encode each asset alone | `Z_i = Encoder(x_i)` | (B, N, 16) | 123 |
| Portfolio context | `c = mean_i Z_i`, zeros if `use_context=False` | (B, N, 16) | 126-128 |
| Asset state | `h_i = [Z_i ‖ f_i ‖ c]` | (B·N, 39) | 131 |
| Gate | `π_i = softmax(gate(h_i) / T)`, or its own features via `gate_inputs` | (B, N, 3) | 141 |
| Mixing | `μ_i = Σ_m π_im μ_im`, `σ_i² = Σ_m π_im σ_im²` | (B, N) | 154, 165 |
| Correlation | `R = L_R L_Rᵀ`, `L_R` = lower triangle of a parameter with rows scaled to unit norm | (N, N) | 86-94 |
| Covariance factor | `C = diag(σ) L_R`, so `Σ = C Cᵀ` | (B, N, N) | 171 |

Shapes are for the default `hidden_sizes=[32, 16]`.

**Loss** (`amgm/models/neural_SDE/multi_runner.py`, `_step_nll`, 29-50): the multivariate Gaussian NLL of the joint next-day move, using a triangular solve and never an explicit inverse:

`½ [ N log 2π + 2 Σ_i log L_ii + ‖L⁻¹(Δx − μ dt)‖² ]`, with `L = C √dt + ε I`

Gate reward and balance loss are the single-asset ones, on gates flattened over assets.

**Differences that matter**
- The joint NLL includes `N log 2π`; the single-asset NLL drops its constant. **Never compare their values.** Compare joint configurations with each other.
- `R` is constant in time. Only the volatilities change from day to day.
- The order of assets fixes the meaning of `L_R`. Keep the order in `basket_issue_ids` when loading and plotting.
- Prices are scaled per asset and window. Correlations survive this, covariances do not: convert to prices or returns before computing anything financial.
- Dates missing for any asset in the basket are dropped for all.

## 2. Experiment 3

| Config | Context | Learned R |
|---|---|---|
| `exp3_independent` | no | no (R = I) |
| `exp3_corr_only` | no | yes |
| `exp3_context_only` | yes | no |
| `exp3_full` | yes | yes |

Portfolios, periods and seeds are constants in `run_exp3_multi.py`: `concentrated` (IT), `diversified` (four sectors), `high-correlation` (homebuilders); 2015-2017, 2018-2020, 2014-2020; seeds 42-47.

```bash
PY=.venv/bin/python   # in a worktree: source .fibo-env, then PY=python
$PY experiments/neural_SDE/train_neural_SDE_multi.py --trainer_cfg exp3_full --seed 42 --run-name NAME \
    --start-date 2014-12-31 --end-date 2017-12-31 --issue-ids ID ID ID ID [--gate regional_variance_features]
$PY experiments/neural_SDE/compare_ablations_multi.py          # compare the four configs
$PY experiments/neural_SDE/run_exp3_multi.py --gates baseline  # full grid, 216 runs, skips finished ones
$PY -m experiments.neural_SDE.evaluate_multi --periods 2015-2017  # Exp 4 and 5, needs the grid's checkpoints
$PY -m pytest -q tests/test_multi_asset_config.py tests/test_path_metrics.py
```

Gate variants are in `trainer_cfg/neural_SDE/US_Stocks_Multi.py` (`GATE_VARIANTS`).

## 3. What is known

Change in best validation NLL against the independent model, 6 seeds, period 2018-2020 (README §8, PR 29):

| Portfolio | Mean corr. | Ceiling | Corr. only | Context only | Full |
|---|---|---|---|---|---|
| Concentrated | 0.48 | 0.56 | −0.36 ± 0.13 | −0.01 ± 0.04 | −0.43 ± 0.13 |
| Diversified | 0.41 | 0.46 | −0.35 ± 0.09 | +0.06 ± 0.04 | −0.31 ± 0.07 |
| High correlation | 0.77 | 1.62 | −1.43 ± 0.10 | +0.04 ± 0.14 | −1.47 ± 0.09 |

- The learned correlation gives the gain, and the gain grows with the correlation of the data. "Ceiling" is `−½ log det R` of the training increments.
- The portfolio context adds little.
- **Use the README numbers in the paper.** The course report has older ones: its 2018-2020 period did not start a year early, so those windows lacked a full history.

## 4. Pitfalls

Details in `references/known-issues.md` of `fibo:sde-gating`.

- **Not out of sample:** random split of overlapping windows (KI-M2), and rollouts start inside the training period (KI-M3).
- **R starts from all windows**, including validation (KI-M1).
- **Temperature is lost when sampling** (KI-G7): `_load_multi_checkpoint` never restores it, so `regional_variance` gates are sampled at T = 1 instead of 0.5.
- **Reported per-asset volatility is wrong** for all assets but the first (KI-M4). Use `chol_sigma.norm(dim=-1)`, not the diagonal.
- **The default gate can collapse** onto Hover (KI-M5). Look at the mean gate weights of every run.
- **Overfits after a few epochs**, hence early stopping with patience 4. Do not remove it when changing the number of epochs.

## 5. Changing the model

1. Add a switch in `model_cfg` whose default keeps the old behaviour, so that old checkpoints still load.
2. Keep `forward` returning `(mu, chol_sigma, pi)`; the runner, sampling and evaluation depend on it.
3. Test: unit diagonal of R, `R = I` with `learn_corr=False`, NLL equal to `torch.distributions.MultivariateNormal`, and correlation recovery on `synthetic_gbm_multi`.
4. Ablate against `exp3_full` with the same seeds, and update the paper's equations through `fibo:paper`.

Ideas with some support: time-varying R, attention instead of the mean as context, context only in the gate.
