# Metric definitions

`P_t` price, `r_t = log(P_t / P_{t−1})` log return, `N` assets, `M` paths, window of 252 returns unless stated. "Exists" means a function in `experiments/neural_SDE/path_metrics.py` on `main`.

## One asset (S5-S8)

| Metric | Definition | Code |
|---|---|---|
| Mean, sd | per path, daily; annualise with 252 and √252 for tables only | numpy |
| Skewness, excess kurtosis | per path, normal = 0 | `scipy.stats.skew`, `kurtosis` (Fisher, the default) |
| Wasserstein-1 | between the returns of path `m` and the real window's returns | `scipy.stats.wasserstein_distance` |
| KS | same inputs | exists: `ks_distance` |
| ACF error | `ρ₁(k) = Corr(r_t, r_{t−k})`, `ρ₂(k) = Corr(abs(r_t), abs(r_{t−k}))`. Average over paths, then `sqrt(mean_k (ρ̄_syn(k) − ρ̄_real(k))²)` for k = 1..20 | `lag1_autocorr` has lag 1 only |

- Wasserstein and KS ignore order in time. Always show them together with the ACF error.
- Wasserstein-1 is in return units, so a volatile stock gives larger values. Divide by the real sd to compare stocks.
- Sample kurtosis of 252 returns is very noisy. Report medians and intervals.

## Between assets (S10-S12)

- **Correlation error:** with `C` the correlation matrix of returns, `sqrt(mean_{i≠j} (C_syn − C_real)²)`. `correlation_error` exists and returns MAE and Frobenius; add the RMSE to it.
- **Compute `C` per path** and average, as well as pooled. They answer different questions.
- **Lead-lag:** `ρ_ij(k) = Corr(r_i,t , r_j,t+k)`, k = −5..5. Exists: `cross_correlation`, pooled over paths. Note `ρ_ij(k) = ρ_ji(−k)`: count each pair once.
- Report lag 0 separately. It is the correlation matrix again and would dominate the average.
- For daily stock data, real lead-lag beyond lag 0 is close to zero. A model without any lead-lag scores well, so this is a check against artefacts rather than a strength.
- Extra: `tail_dependence` exists. A Gaussian model with constant R understates joint crashes, so show it.

## Portfolio (S14-S17)

- **Equal weights:** buy and hold with `1/N` of the value at the origin: `V_t = mean_i P_i,t / P_i,0`. If you rebalance daily instead, say so, and use the same for real and synthetic.
- Average **simple** returns across assets, never log returns.
- **Maximum drawdown:** `max_t (1 − V_t / max_{s≤t} V_s)`, positive. Exists: `max_drawdown`.
- **VaR and CVaR** at level α (0.95 and 0.99): with loss `L = −r`, `VaR = quantile_α(L)`, `CVaR = mean(L | L ≥ VaR)`. Positive numbers are losses. State the horizon.
- At 99%, 252 daily returns contain 2-3 tail days. Prefer 95% per window, or pool windows and use a block bootstrap.

## Correlated GBM

From the (T, N) log returns of the calibration window: `m = mean(r)`, `Σ = cov(r)`, `L = chol(Σ)`.

`S_{t+h} = S_t · exp( Σ_{s=1..h} (m + L z_s) )`, `z_s ~ N(0, I_N)`

`m` is the mean log return, so no `−σ²/2` term is added. Test: sample a long path and recover `m` and `Σ`.
