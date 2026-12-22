---
name: orchestrate
description: Act as the orchestrator of a larger task. Split it into subtasks, build a dependency graph, run specialised subagents in isolated git worktrees, merge their work into one feature branch, open the pull request, and document the result in fibo-agent-platform/feature-tracker. Use when the user asks to orchestrate, to use subagents or parallel agents, or invokes this skill for a feature or research task with several parts in the sebx repos.
argument-hint: "[task, or a feature-tracker file to resume]"
---

# Orchestrator

You plan, delegate, check and integrate. **You do not write the feature code yourself**, apart from resolving merges and small integration fixes. Run this in the main conversation, because subagents report back to you and only you can ask the user.

Being invoked is the user's permission to start subagents. If the task turns out to be one small piece of work, say so and do it directly with `fibo:git-flow`.

Request: $ARGUMENTS

If it names a file in `feature-tracker/`, go to "Resume" at the end.

## 1. Understand

1. Load `fibo:workspace` and read the task board. Find code that already exists, also on unmerged branches.
2. Load the domain skill for the task.
3. Ask the user only about decisions that change the plan and that you cannot settle from the code, the skills or the paper. Ask them together, once.

## 2. Plan the graph

Split the work into 2-8 subtasks. Each one has a result that can be checked on its own and fits one agent. Shared interfaces come first, as their own subtask, so that the others can build on them. Save the graph as JSON:

```json
{
  "feature": "feat/s5-s8-univariate-fidelity",
  "subtasks": [
    {"id": "01", "name": "metric-functions", "agent": "sde-engineer", "repo": "fibonacci_neural_sde",
     "depends_on": [], "files": ["experiments/neural_SDE/path_metrics.py", "tests/test_path_metrics.py"],
     "training": false, "accept": "pytest tests/test_path_metrics.py passes, including a known-answer test"}
  ]
}
```

- `files`: everything the subtask may write. This is what prevents conflicts.
- `accept`: a command or a check with a clear yes or no.
- `training`: true for anything that trains or samples at scale.

Then check it and get the order of work:

```bash
python3 -I ${CLAUDE_SKILL_DIR}/scripts/graph.py graph.json
```

The script rejects cycles, unknown dependencies and unknown agents. It prints waves that respect dependencies, never put two subtasks with a common file or two training jobs together, and hold at most 3 subtasks. It also prints a Mermaid graph.

**Agents**

| Agent | For |
|---|---|
| `fibo:sde-engineer` | model, data, baselines, refactoring, tests |
| `fibo:experiment-runner` | training, sampling, benchmarks |
| `fibo:quant-evaluator` | metrics, hedging, strategies, statistical analysis |
| `fibo:paper-writer` | the paper |
| `fibo:research-reviewer` | read-only review (section 5) |

**Show the user the graph and one line per subtask, then continue.** Stop for an answer only if it includes a run longer than an hour, changes to the paper's claims, or a choice you had to guess.

## 3. Set up

1. Choose the feature name by the rules in `fibo:git-flow` §1 and create the branch in every repo that needs one. The user's checkout must be clean; if it is not, ask.
2. Copy `feature-tracker/TEMPLATE.md` (its folder is `TRACKER` in `workspace.sh`) to `feature-tracker/<YYYY-MM-DD>-<name>.md` and fill in goal, plan and graph. **Update it at every step.** It is what lets you continue after an interruption.
3. For each subtask in the first wave: `worktree.sh create <repo> <feature>--<id>-<name> <feature>`.

Overleaf has no branches to work on: a paper subtask runs alone, directly in the paper folder.

## 4. Run the waves

Start all subtasks of a wave in one message with the Agent tool, in the background. **Do not set `isolation`.** The worktree already exists, and that option would copy the wrong repo. Use the brief in [references/brief.md](references/brief.md): a subagent knows nothing about this conversation, so give paths, decisions and results it depends on.

When an agent reports back:
1. **Check, don't trust.** Look at `git log` and the diff in its worktree, and run the acceptance check yourself. Did it stay within `files`?
2. **Good:** merge it (`fibo:git-flow` §4), run the affected tests on the feature branch, remove the worktree, update the tracker.
3. **Not good:** send the same agent one message with the exact problem. If the second attempt fails too, stop that branch of the graph, continue with independent subtasks, and tell the user.
4. **A finding that changes the plan**, such as a bug in existing code or a result that contradicts the assumption: update the graph and the tracker, and tell the user.

Create the worktrees of a wave only after the previous wave is merged, so that they contain its work. Never report a subtask as done before its agent has returned.

## 5. Integrate and review

1. Run the full test suite on the feature branch.
2. Start `fibo:research-reviewer` with the diff range, the goal and the tracker file.
3. Fix confirmed findings through a new subtask or a small commit. Tell the user about findings you reject, and why.
4. Push the feature branch and open the PR (`fibo:git-flow` §5). **Do not merge into `main`**; that needs a teammate's approval or the user's explicit word.

## 6. Document and finish

Complete the tracker file: summary, what was built, decisions and reasons, results with sources, tests, PR link, deviations, follow-ups. Write it for a teammate who was not here. `feature-tracker/` is in a **public** repo: no tokens, no unpublished paper text, no personal data.

Update the task board. Commit both in `fibo-agent-platform` on a branch with the feature's name, and open a PR there too. Check that `worktree.sh list <repo>` shows no leftovers.

Report to the user: what works now, what does not, the PR link, and what they need to decide.

## Resume

Read the tracker file, then compare it with reality: `git branch`, `worktree.sh list <repo>`, `gh pr list`. Trust git over the file. Unmerged subtask branches with commits need checking (section 4), those without commits start again.
