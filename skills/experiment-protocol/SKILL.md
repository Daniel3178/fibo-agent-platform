---
name: experiment-protocol
description: Rules for running and comparing experiments in the Fibonacci Neural SDE project so that results can go into the paper. Covers evaluation periods (T1, T2), chronological splits, conditioning windows, forecast origins, leakage checks, seeds, run manifests, statistical tests, and CPU and memory limits on this machine. Use before training, sampling, benchmarking, running an ablation or comparing models, when defining the experimental setup, and when checking whether a result can be trusted.
---

# Experiment protocol

Many existing results are in-sample. They rank variants against each other, but they do not support claims in the paper. Follow this protocol for anything new.

## 1. Write it down before running

In the feature-tracker file or the PR, before the first run:
- **Question** and the one primary metric that answers it.
- **Arms**, including the baseline and any control. Change one thing per arm.
- **Data**: period, stocks, seeds, number of origins.
- **Decision rule**: which result would make you say yes, and which no.

Do not pick the metric, period or seeds after seeing test results. If you must change the plan, say so next to the result.

## 2. Periods

The team has not fixed T1-T2 yet. Until it does, use this split, which the end-to-end pipeline and the held-out evaluation already use, and mark it as a proposal:

| Part | Target dates | Use |
|---|---|---|
| Train | 2014-12-31 to 2016-12-31 | fitting, scaling, R, baseline calibration |
| Validation | 2017 | early stopping, hyperparameters |
| **Test, T1-T2** | 2018-01-01 to 2020-12-31 | final numbers only |

- The data runs from 2014-12-31 to 2020-12-31, at most 1515 days per stock.
- A window belongs to the part that contains its **target** day. Its 252 input days may reach back into an earlier part, as they would in real use.
- The test period contains the 2020 crash. Report 2018-2019 and 2020 separately as well.
- **The test period is short.** Per asset it has 3 non-overlapping 252-day windows, or about 53 non-overlapping 14-day periods. Many simulated paths do not add real observations. State the number of real windows next to every result.

## 3. Conditioning and origins

- Every generator gets the same 252 real days ending at the origin `t`, and nothing after `t`.
- All models use the same origins, horizon and number of paths. Default: non-overlapping origins, 1000 paths, horizon 252 (fidelity) or 14 (hedging).
- Unconditional generators (TimeGAN, QuantGAN) cannot use the history. Say so in the table.
- Keep invalid paths out of the statistics if you must, but always report their share per model. Dropping them silently favours the model that produces them.

## 4. Leakage checks

Run these before trusting a result:

- [ ] Change all prices after `t`. The forecast at `t` must not change (same seed).
- [ ] No scaler, correlation matrix, stock selection or hyperparameter has seen validation or test data. Known offender: the starting value of R (KI-M1).
- [ ] Stocks were not picked by how complete or interesting their test period is.
- [ ] Checkpoints were chosen on `val/loss_sde`, not `val/loss` and not a test metric.
- [ ] Event labels that look 9 days ahead are used for scoring only, never as model input.
- [ ] The sampled gate uses the trained temperature (KI-G7).

## 5. Seeds and statistics

- Same seeds and same stocks in every arm, so that comparisons are **paired**.
- 3 seeds to explore, at least 6 for a claim. With 3 seeds, "all in the same direction" has p = 0.25.
- The independent unit is the **stock or the date block**, not the window, the day or the simulated path. Resample those.
- Report the paired difference with a 95% interval, not two separate means. Correct for many comparisons with Holm.
- Existing helpers in `end_to_end/measurements.py` (unmerged): `interval`, `sign_permutation`, `holm`.
- Report results that go against the hypothesis with the same prominence.

## 6. Run manifest

Every run folder gets a `manifest.json`:

```bash
.venv/bin/python -I ${CLAUDE_SKILL_DIR}/scripts/manifest.py RUN_DIR --config config.json --seed 42 \
    --period test=2018-01-01:2020-12-31 --note "what this run is for"
```

It records commit, uncommitted changes, configuration hash, seeds, periods, package versions and time. **A number without a manifest does not go into the paper.** Commit the code before the final runs, so that the manifest points at something others can check out.

## 7. This machine

16 cores, 15 GB of memory, no GPU.

- **One training job or grid at a time**, with at most 4 workers. Set `OMP_NUM_THREADS=4` when running several processes.
- One joint training run (4 stocks, 3 years) takes about 15 seconds and 2 GB of memory once `cache.pkl` exists. Build that cache once before starting parallel runs, or they all build it.
- Do a smoke run first: 2 stocks, 1 seed, few steps. Then time one real run, multiply, and tell the user the estimate before starting anything longer than an hour.
- Run long jobs in the background, writing to a log, and make them skip finished runs.
- Outputs go under `workspace/neural_SDE/<experiment>/`. Do not commit them.
