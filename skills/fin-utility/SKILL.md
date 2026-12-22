---
name: fin-utility
description: Financial utility of synthetic price paths. Covers the multi-day cross-asset hedging experiment from the paper (minimum-variance hedge, hedging effectiveness, block bootstrap) and the trading-strategy comparison of tasks F1-F10 (mean reversion, drawdown-sensitive, cross-asset relative value; Sharpe, Sortino, drawdown, VaR, CVaR, turnover). Use when implementing or evaluating hedges, trading strategies, backtests, transaction costs or position sizing on real or generated data.
---

# Financial utility

There are two experiments. **The team has not decided which is the main one**, so do not rank them in code, results or text.

| | A. Hedging | B. Trading strategies |
|---|---|---|
| Source | Paper, "Financial utility", and `financial_utility_multiday_hedging_protocol.md` in the paper project | Task board F1-F10, and the end of the same paper section |
| Question | Do decisions based on generated data work on real data? | Do strategies perform similarly on generated and real data? |
| Judged on | Real future prices | Distribution of results, synthetic against real |
| Primary number | Hedging effectiveness (HE), paired difference to the historical hedge | Distance between metric distributions |

**If the request does not say which one is meant, ask.** "F1"-"F10", "strategy" or "Sharpe" mean B. "Hedge", "HE" or "H-day" mean A.

Both need the common generator interface from `fibo:stat-fidelity` §1 and the rules in `fibo:experiment-protocol`.

## A. Hedging

The protocol file is the specification. Read it in full before implementing; this is only the outline.

```bash
less "$(bash ${CLAUDE_SKILL_DIR}/../../scripts/workspace.sh PAPER)/financial_utility_multiday_hedging_protocol.md"
```

1. Fix a target basket (3-5 stocks) and 2 hedge stocks outside it, using training data only.
2. At each origin `t`: sample M = 1000 joint paths over H = 14 days, and take **terminal simple returns** per scenario.
3. Solve `min_h Var(Y − hᵀR_Q)` with `h ≥ 0` and `Σh ≤ 1`, using a quadratic solver. Clipping the unconstrained solution is wrong for more than one hedge asset.
4. Hold for H days and record the real result `Z = Y_real − hᵀR_Q,real`.
5. Report `HE = 1 − Var(Z) / Var(Y_real)` over the origins, and its paired difference to the rolling historical hedge with a date-block bootstrap.

- **Methods:** unhedged, static historical, rolling historical, correlated GBM, Neural SDE with and without learned R and context. A generator without joint paths cannot take part.
- **Few observations:** 2018-2020 has about 53 separate 14-day periods. Expect wide intervals and report them.
- Required tests are in section 13 of the protocol. Do at least: no leakage, known covariance, sign convention, zero hedge gives HE = 0.

## B. Trading strategies (F1-F10)

**F4 first.** Costs, sizing and timing must be the same for every strategy and data source. F4 is being worked on in the team, so ask for the current version. Until then use these placeholders, in one config object, marked as provisional:

| Setting | Provisional value |
|---|---|
| Decision and trade | decide at close `t`, earn the return from `t` to `t+1` |
| Cost | 5 basis points of traded value, per side |
| Gross exposure | at most 1 |
| Risk-free rate | 0 |
| Warm-up | the 252 real days before the origin, never traded |

Strategies are functions from past prices to weights, `(t+1, N) → (N,)`, with fixed parameters:

| ID | Strategy | Rule (default to confirm with the user) |
|---|---|---|
| F1 | Mean reversion | position against the 20-day z-score, enter beyond 2, exit at 0 |
| F2 | Drawdown-sensitive | long the basket, reduce exposure as drawdown grows, none beyond 20%, re-enter by a fixed rule |
| F3 | Relative value | long and short a pair by the z-score of its log-price spread, hedge ratio from training data |

**Evaluation (F5-F10)**
- Run the same code on real and synthetic paths, with the same length and origins.
- Per path: Sharpe, Sortino, maximum drawdown, VaR, CVaR (definitions in `fibo:stat-fidelity`), and turnover `mean_t Σ_i |w_t,i − w⁻_t,i|`, where `w⁻` are the weights after price drift.
- Compare **distributions** of these numbers, with real-against-real as the yardstick. The aim is similar behaviour, not a profitable strategy.
- Also check the **ranking**: does the strategy that is best on synthetic data also win on real data?
- Never tune a strategy on the test period, and do not search for the parameters that make the model look best.

**Traps**
- Sharpe is undefined when nothing was traded. Count such paths, do not set them to 0.
- A mean-reversion rule profits from any generator that pulls prices to the middle, such as Vasicek. A good Sharpe on synthetic data can be an artefact.
- Relative value depends on cointegration. The joint model has correlated shocks but no force that pulls spreads together, so expect F3 to differ from real data.

## Results

One row per origin, method and seed, with weights or hedge, realised result, and settings. Real and synthetic in the same table. Say "similar behaviour on these stocks and dates", never "profitable" or "reduces risk" in general.
