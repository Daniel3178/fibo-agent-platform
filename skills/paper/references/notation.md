# Notation: paper to code

Paths in `fibonacci_neural_sde`, lines at `8cbf973`.

## Gate (`sec:enhanced_gating`)

| Paper | Code |
|---|---|
| `x_{[t-w,t]}`, `w` | `x_hist`, `lookback_window` = 252. The window holds 252 prices, `x_{t-251}` to `x_t` |
| `F_t^{(k)}`, `r_k`, `δ_t` | `calculate_fibLevels` in `amgm/utils/common.py`; `FIB_RATIOS` |
| `D_t` | `features` / `f_t`: `(x_t − F^{(k)}) / δ_t` |
| `d^{vol}_{t,k}`, `a_t`, `v_t^{(q)}`, `ρ^{vol}`, `ρ^{range}`, `z^{zone}` | `dist_vol_k`, `approach`, `vel_q`, `log_vol_ratio`, `log_range_vol`, `zone_days` in `gate_features.py`, clip `c` = 5 |
| `g_t`, `g_t^{vol}` | feature sets `price_v1` (14), `vol_only` (2) |
| `ν_t^{(q)}` | `_std(dx, q)`, population standard deviation |
| `h_t = [Z_t ‖ D_t]`, `u_t` | `h`, `gate_in` in `NeuralSDEMoE.forward`; `gate_inputs` |
| `q_t`, `q̃_t`, `ℓ_t` | `GateHead`: `norm1`, `norm2`, `out_proj` |
| `T_g` | `gate_temperature` |
| `R_ent`, `R_adapt`, `R_var`, `R_MI` | `GATE_REGULARIZERS`: `entropy`, `adaptive_entropy`, `regional_variance`, `mutual_info` |
| `β`, `c_adapt`, `λ_bal` | `entropy_beta` (scheduled), `adaptive_entropy_clip` = 0.1, `expert_balance_lambda` |

## Joint model (`sec:multi_asset_nsde`)

| Paper | Code (`amgm/models/mlp_multi.py`) |
|---|---|
| `Z_t^{(n)}`, `c_t`, `H_t^{(n)}` | `Z`, `context`, `h` |
| `s_bounce`, `s_break` | `bounce_sign`, `break_sign`; zero counts as +1 |
| `γ` = 0.05 | constant in `mu_hover` |
| `A`, `L_R`, `R` | `chol_corr_param`, `_normalized_chol()`, `correlation_matrix()` |
| `Σ_t`, `C_t` | `C_t` is `chol_sigma` |
| `L_NLL` | `_step_nll` in `multi_runner.py` |

## Differences between paper and code

| Paper | Code |
|---|---|
| The joint model uses only entropy regularisation | All four regularisers, temperature and gate features are available through `--gate` (PR 26). The published grid used the default entropy gate |
| Does not give layer sizes | Encoder 32-16 in the default configs, 64-32 in the runs of the end-to-end pipeline (the white paper's sizes). State which one produced each result |
| Single-asset `L_SDE` is not written out | It drops the constant `½ log 2π`; the joint NLL keeps `N log 2π` |
| "R is initialised from an empirical estimate when available" | It is computed from all windows, including validation (KI-M1) |
