---
name: sde-gating
description: The single-asset Fibonacci Neural SDE and its mixture-of-experts gate in fibonacci_neural_sde. Use to understand, diagnose or change the model, the gate, its input features (price_v1, vol_only), regularisers (entropy, adaptive entropy, temperature, regional variance, mutual information), expert collapse and specialisation, Fibonacci features, event labels, the gating diagnostics (Exp 1, 2, 4), training or single-asset sampling, and for the gating interpretability tasks G1-G7. For several assets at once, also use joint-model.
---

# Fibonacci Neural SDE: model and gate

Paths are relative to the root of `fibonacci_neural_sde` (get it from `fibo:workspace`). Run everything from that root with `.venv/bin/python`. Line numbers refer to `origin/main` at `8cbf973`.

## 1. What problem this is

**Conditional generative modelling of daily stock prices**: a path-dependent Neural SDE `X_{t+1} = X_t + μ + σε` (dt = 1, normalised units), trained by **one-step Gaussian maximum likelihood**.
- **Inputs:** a 252-day price window, min-max scaled, plus 7 distances to Fibonacci retracement levels.
- **μ and σ:** a **dense soft mixture of 3 constrained experts**:
  - **Bounce** pushes away from the nearest level.
  - **Break** follows the latest move.
  - **Hover** has small drift and low σ.
- **Gate:** a softmax over the experts. It reads the experts' input `h`, its own features `g_t`, or both. Mixing is by moments: `μ = Σπμ_k`, `σ² = Σπσ_k²`.
- **Generation:** autoregressive Monte Carlo rollouts.

**State of knowledge.** The gate is not semantic:
- Entropy-style regularisers give near-uniform gates.
- `regional_variance` gives sharp, balanced gates, and with `price_v1` features the same split on every seed. The split follows price bands, not Fibonacci events.
- On held-out data the gate's match with events is at chance, although calibration improves.
- The likely remaining cause is the objective, not the regulariser or the inputs.

Details and numbers: `references/gating.md` §6-8.

## 2. Repo map (in reading order)

1. `amgm/models/mlp.py`: `NeuralSDEMoE` (169-297), `GateHead` (140-167), `ExpertHead` (127-138).
2. `amgm/models/neural_SDE/gate_features.py`: the gate's own inputs.
3. `amgm/models/neural_SDE/gate_regularizers.py`: `gate_reward` modes and `balance_loss`.
4. `amgm/models/neural_SDE/runner.py`: NLL (166-174), loss (185-212), β and temperature schedules.
5. `amgm/data/neural_SDE.py`: windows, scaling, Fibonacci features. `amgm/utils/common.py`: `calculate_fibLevels`, `sanity_check_path`.
6. `experiments/neural_SDE/trainer_cfg/neural_SDE/US_Stocks.py`: all settings. Gate settings have no command-line flags.
7. `experiments/neural_SDE/`: `train_neural_SDE.py`, `generate_samples.py`, `fibonacci_state_detection.py` (event labels), `gating_diagnostics/`.

## 3. Commands

```bash
PY=.venv/bin/python
# Train. Checkpoints go to workspace/neural_SDE/logs/train_neural_SDE/US_Stocks/checkpoints/
$PY experiments/neural_SDE/train_neural_SDE.py --trainer_cfg US_Stocks
# Train with Exp 1 and 2 diagnostics (seed defaults to 1)
$PY experiments/neural_SDE/train_neural_SDE.py --trainer_cfg US_Stocks --gating-diagnostics [--diagnostics-dir DIR]
# Exp 2: gate on real paths. Exp 4: real vs synthetic switching
$PY -m experiments.neural_SDE.analyze_gating --training-run RUN_DIR
$PY -m experiments.neural_SDE.analyze_temporal_gating --training-run RUN_DIR --paths-per-origin 100 --seed 1
# Health summary of one run or a folder of variants
$PY -I ${CLAUDE_SKILL_DIR}/scripts/gate_health.py RUN_OR_BENCHMARK_DIR
# Synthetic samples
$PY experiments/neural_SDE/generate_samples.py --trainer_cfg US_Stocks --checkpoint-name NAME --mode mc --batch-size 1000
# Tests
$PY -m pytest -q tests/test_gate_features.py tests/test_gating_diagnostics.py tests/test_temporal_gating.py
```

`gate_collapse_benchmark.ipynb` trains the variants; the overrides are in its variant cells. In a worktree, run `source .fibo-env` first.

## 4. Workflows

### Understand or explain something
Read the relevant section of `references/architecture.md` or `references/gating.md`, then open the cited lines to confirm them, because line numbers drift. Prefer the CSVs and `gate_health.py` output over the narrative in the notebooks (KI-G11).

### Diagnose a gate (any run or checkpoint)
1. Make sure Exp 1 and Exp 2 outputs exist: train with `--gating-diagnostics`, or run `analyze_gating --checkpoint ...`.
2. Run `gate_health.py`. Read its verdict using the taxonomy in `gating.md` §5:

   | Verdict | Meaning |
   |---|---|
   | `hard-collapse` | one expert wins nearly every window |
   | `starved-expert` | one expert almost never wins |
   | `uniform-soft` | gates are near-uniform and barely depend on the input |
   | `non-semantic` | gates are sharp or balanced but don't match Fibonacci events |
   | `healthy` | none of the above |

   Also check two columns:
   - `val_mi_input_expert`: ≈0 means the gate ignores its input.
   - `real_sign_agree`: the share of windows where Bounce and Break push the same way.
3. Go deeper with `references/analysis-protocol.md`: leakage audit, stability across seeds, alignment probes, expert knockout and oracle routing, regime slicing.
4. Run Exp 4 if temporal behaviour matters.

### Improve the gate
1. Do the prerequisites in `references/improving-gating.md` §0 first, following `fibo:experiment-protocol`:
   - checkpoint on `val/loss_sde`;
   - fixed seeds and stock list, ≥3 seeds (6 for a claim);
   - a chronological split.
2. Pick the next item from `references/improving-gating.md`. The inputs (item 2) are done. Next are the **mixture likelihood** (item 1) and **Break as the opposite of Bounce** (item 3). The probe in `references/classifier-gating.md` found the event labels close to unpredictable, so supervision is a low priority.
3. Change one thing at a time. Add new regulariser modes to `GATE_REGULARIZERS`. Add new gate features as a set in `gate_features.py`; they are computed inside the model, so sampling and diagnostics follow. If you change the experts' features `f_t`, mirror the change in `generate_samples._compute_features` and `gating_diagnostics/statistics.window_features`.
4. Compare variants on **`val/loss_sde`, never `val/loss`**, plus `gate_health` metrics, all over multiple seeds (`analysis-protocol.md` step 7).
5. Always include the `vol_only` control. A gate counts as Fibonacci-aware only if `price_v1` beats `vol_only` on both event metrics on every seed.
6. Commit following `fibo:git-flow`.

### Tasks G1-G7
See `fibo:workspace` for what exists per task. For the paper's confusion matrix (G3, G5):
- Label events on the price path with the state machine, never from the gate.
- Read the gate one step before the move it generated, as `analysis/synthetic_futures/metrics.py` (unmerged) does.
- Report macro-F1 and balanced accuracy next to chance (0.333), and the share of windows that have a label (about 3%).
- Compare train and held-out matrices, and bootstrap over stocks, not windows.

### Evaluate synthetic data
Use `fibo:stat-fidelity`. Background and literature: `references/evaluation.md`.

## 5. Pitfalls checklist

The full list, with file:line references, is in `references/known-issues.md`.

- **Fibonacci features:** they equal `pos_in_range − r_k` whatever the scaling (KI-G1). Only `price_v1` gives the gate more.
- **Gate gradient:** it is dominated by σ (|μ| is about 1–3% of σ). The gate acts as a volatility selector.
- **Bounce vs Break:** their drift signs agree on 45.7% of windows (KI-G12).
- **Loss comparability:** `val/loss` includes −R, so it can't be compared across modes (KI-G6).
- **Sampling temperature:** `generate_samples` ignores the trained temperature (KI-G7).
- **Leakage:** validation is in-sample (random split of overlapping windows), and Exp 2 (2018-20) overlaps training (KI-D1, KI-D2).
- **Few seeds:** Experiment A has 1 seed, Experiment B has 3 (KI-G8).
- **FSM labels:** they need 9 days of hindsight, cover only about 3% of windows, and are scaled differently from the gate's inputs (KI-G13, KI-G14).
- **No logger:** single-asset training uses `logger=False`, so `self.log` metrics are lost. Rely on the diagnostics CSVs and `val_metrics.json`.
- **Paper vs code:** they disagree on data range, number of stocks and Vasicek calibration. The saved Wilcoxon results don't support the paper's claim (KI-D5, KI-D6).

## 6. References

| File | Use it for |
|---|---|
| `references/architecture.md` | data → features → model → loss → rollout, with file:line map |
| `references/gating.md` | gate design, regulariser formulas, diagnostics outputs, collapse taxonomy, current benchmark numbers |
| `references/analysis-protocol.md` | step-by-step gate analysis with formulas, source files and how to interpret each result |
| `references/improving-gating.md` | ranked, research-backed changes, with where to implement them and how to evaluate |
| `references/classifier-gating.md` | whether a dedicated classifier or supervised gate helps: verdict, designs A–D, probe test |
| `references/evaluation.md` | evaluating the generator, baselines and splits |
| `references/known-issues.md` | verified bugs and discrepancies (KI-G, KI-D, KI-M, KI-T) |
| `references/literature.md` | citations behind all of the above |
