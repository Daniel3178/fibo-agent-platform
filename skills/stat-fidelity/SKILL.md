---
name: stat-fidelity
description: Statistical fidelity of synthetic price paths, tasks S1-S17. Covers the baseline generators TimeGAN, QuantGAN, Chronos and correlated GBM behind one common interface, and the comparison of real and synthetic data at univariate level (mean, volatility, skewness, kurtosis, Wasserstein, autocorrelation, volatility clustering), cross-asset level (correlation matrices, lead-lag) and portfolio level (equal weights, drawdown, VaR, CVaR). Use when implementing a baseline or metric, producing fidelity results, or judging whether synthetic data looks like real data.
---

# Statistical fidelity (S1-S17)

Read `fibo:experiment-protocol` first: it sets the periods, origins, seeds and tests. `fibo:workspace` lists what exists per task. **Extend `experiments/neural_SDE/path_metrics.py`; do not start a second metrics module.**

## 1. One interface for every generator (S1-S4)

```python
class PathGenerator(Protocol):
    name: str
    conditional: bool   # does it use the history?
    joint: bool         # does it model dependence between assets?

    def fit(self, prices: np.ndarray, *, seed: int) -> None:
        """prices: (T, N) training prices only."""

    def sample(self, history: np.ndarray, horizon: int, n_paths: int, *, seed: int) -> np.ndarray:
        """history: (252, N) real prices up to the origin.
        Returns (n_paths, horizon + 1, N) prices with [:, 0] == history[-1]."""
```

Real prices in, real prices out: each adapter hides its own scaling. This is also the shape the hedging protocol expects. The model's adapter wraps `_rollout_sde_multi` from `generate_samples_multi.py`.

**Adapter tests:** output shape, first step equals the last real price, same seed gives the same paths, `fit` never receives test dates, scenario `m` is the same scenario for all assets.

| Generator | Notes |
|---|---|
| Correlated GBM (S3) | Simplest and most important. Daily log returns `~ N(m, Σ)`. Report two calibrations: on the training period, and on the 252-day history. The second is the harder opponent: on single stocks it already matches the model's forecast error. |
| QuantGAN (S2) | Temporal convolutional GAN on log returns, with the authors' Lambert W step for heavy tails. Defined for one asset. Extending it to N output channels is our adaptation, so call it that. |
| TimeGAN (S1) | Embedding, supervisor and GAN on multivariate sequences. Published with short sequences (24 steps), so 252 steps needs care and a check on validation data. |
| Chronos | In the paper's list, not in the TODO. Ask before building it. Forecasts per series, so it has no joint paths. |

- TimeGAN and QuantGAN are unconditional: they produce returns that are applied to the last real price. Mark this in every table.
- Give baselines a fair chance: the same training data, tuning on validation, and an equal tuning budget. Record it. An untuned baseline is not evidence.
- Prefer the authors' code. Check its licence and note the commit used.

## 2. Metrics

Exact definitions are in [references/metrics.md](references/metrics.md). Use **log returns**, as the paper specifies. Existing code uses simple returns, so state which one a table shows.

| Level | Tasks | Metrics |
|---|---|---|
| One asset | S5, S6 | mean, standard deviation, skewness, excess kurtosis, Wasserstein-1, KS |
| One asset over time | S7, S8 | ACF of `r` and of `abs(r)` and `r²`, lags 1-20, RMSE to real |
| Between assets | S10-S12 | off-diagonal RMSE of the correlation matrix, lead-lag for lags −5 to 5 |
| Portfolio | S14-S17 | equal weights: return, volatility, maximum drawdown, VaR, CVaR |
| Always | | share of invalid paths, number of real windows |

## 3. Compare against the right yardstick

A synthetic path never matches one real window exactly, and neither does another real window.

1. **Real against real.** Compute each metric between separate real windows too. A model is good when its distance to real data is similar to that, not when it is zero.
2. **Same length.** Autocorrelation, kurtosis and drawdown depend on the window length. Use 252 steps on both sides.
3. **Per path, then summarise.** Compute the metric on each path and compare distributions. Pooling returns over paths hides differences in volatility between paths.
4. **1000 paths are not 1000 observations.** They reduce simulation noise only. A p-value from 1000 paths against one real window means little; test over stocks and date blocks.

## 4. What to expect

Known weaknesses, from earlier single-asset runs on held-out data (course report):

| | Real | Best model | GBM |
|---|---|---|---|
| Excess kurtosis (median, 100 days) | 2.14 | 0.22 | −0.12 |
| ACF of `abs(r)`, lag 1 | 0.105 | 0.052 | −0.011 |

- The model's tails are far too thin and volatility clustering is about half of the real level. Report this plainly.
- Vasicek is a weak baseline: it pulls prices to the middle. Beating it says little. Beating the GBM is the real test.
- Noise scales with the window's range, so a shock raises later noise. Check long rollouts for growing volatility.

## 5. Deliverables

- Code in `path_metrics.py` and a runner beside `evaluate_multi.py`, with a test on data where the answer is known (for instance GBM with a given correlation).
- One long CSV: `model, seed, portfolio, asset, origin, metric, value`. Tables and figures are built from it, never by hand.
- A manifest per run, and an updated task board.
- Hand the paper section over through `fibo:paper`.
