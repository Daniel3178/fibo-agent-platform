---
name: workspace
description: Map of the sebx research workspace. Which repo holds what, which Overleaf project is active, how to set up and run the code, and the research task board with the status and existing code of every task ID (G1-G7 gating, S1-S17 statistical fidelity, F1-F10 financial utility, P1-P7 paper). Use at the start of any work in fibonacci_neural_sde, fibo-agent-platform, fibo-research-overleaf or fibo-overleaf, when a task ID such as "S10" is mentioned, or when unsure where something belongs or whether it already exists.
---

# The sebx workspace

Get paths from the script instead of guessing them. It works from any repo, subfolder or worktree:

```bash
bash ${CLAUDE_SKILL_DIR}/../../scripts/workspace.sh          # all paths
bash ${CLAUDE_SKILL_DIR}/../../scripts/workspace.sh PAPER    # one path
```

| Key | Folder | What it is | May it be changed? |
|---|---|---|---|
| `SDE` | `fibonacci_neural_sde` | Model, experiments, tests. Shared with the team on GitHub, default branch `main`. | Yes, on a branch (`fibo:git-flow`) |
| `PAPER` | `fibo-research-overleaf/<id>` | **The active research paper.** New results are reported here. | Yes (`fibo:paper`) |
| `COURSE_REPORT` | `fibo-overleaf/<id>` | The finished course report. A source for earlier results and wording. | **No, read only** |
| `PLATFORM` | `fibo-agent-platform` | These skills and agents, study notes, `feature-tracker/`, `visualizations/`. **Public on GitHub.** | Yes, on a branch |

"The paper", "the report" or "Overleaf" without further detail means `PAPER`. `Fibonacci_Neural_SDE.pdf` in `SDE` is the original white paper that the project extends.

## The project in five lines

- A path-dependent Neural SDE generates synthetic daily stock prices from a 252-day window.
- Drift and volatility are a soft mixture of three experts around Fibonacci retracement levels: Bounce, Break and Hover. A gate sets the weights.
- The joint model adds a shared portfolio context and a learned correlation between the assets' shocks.
- The paper asks whether the experts mean what their names say, and whether the synthetic data is statistically faithful and financially useful.
- Known answer so far: the gate can be made sharp, balanced and reproducible, but **it does not recognise Fibonacci events** out of sample. Never write as if it did.

## Which skill for what

| Work | Skill |
|---|---|
| Branch, commit, worktree, PR, merge, Overleaf sync | `fibo:git-flow` |
| A task with several parts that can run in parallel | `fibo:orchestrate` |
| Single-asset model, gate, G1-G7 | `fibo:sde-gating` |
| Multi-asset model | `fibo:joint-model` |
| Anything that trains, samples or compares | `fibo:experiment-protocol` |
| S1-S17 | `fibo:stat-fidelity` |
| F1-F10 and hedging | `fibo:fin-utility` |
| P1-P7 | `fibo:paper` |
| Interactive picture of the network | `fibo:network-viz` |

## Before starting a task

1. Find it in [references/task-board.md](references/task-board.md). Much of the code already exists, some of it on a branch that is not merged yet.
2. Run `git fetch` and look at `origin/main`. The local checkout may be on an old branch.
3. Follow the skill in the table above.

## Running the code

```bash
cd "$(bash ${CLAUDE_SKILL_DIR}/../../scripts/workspace.sh SDE)"
.venv/bin/python -m pytest -q                     # tests
.venv/bin/python -m experiments.neural_SDE.<module>
```

- **No `.venv`?** Create it with `uv venv --python 3.12 .venv` and `VIRTUAL_ENV=$PWD/.venv uv pip install --torch-backend=cpu -e '.[dev]'`. This machine has no GPU.
- **In a worktree**, run `source .fibo-env` first. Otherwise `python experiments/...` imports `amgm` from the main checkout and tests the wrong code.
- **Tests on `main`:** `tests/test_gate_regularizers.py` fails on import there (KI-T1). Pass `--ignore=tests/test_gate_regularizers.py` until the fix on `feat/synthetic-futures-analysis` is merged.
- **Checkpoints that fail with `No module named 'pathlib._local'`** were saved by Python 3.13. See KI-T8 in `fibo:sde-gating`.
- Raw data is in `Data/data-20250505/`. The first load writes a `cache.pkl` of several hundred MB next to it, which git ignores.
