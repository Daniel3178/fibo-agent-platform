---
name: git-flow
description: Git and GitHub rules for the sebx repos. Branch naming, Conventional Commits, the 200-line commit limit, isolated worktrees for parallel subtasks, merging subtask branches, opening, reviewing and merging pull requests, and syncing the Overleaf paper. Use before any code change, branch, worktree, commit, push, PR or merge in fibonacci_neural_sde, fibo-agent-platform or an Overleaf project, and whenever subagents work in parallel.
---

# Git flow

```
origin/main ──► feature branch ──────────────► push ► PR ► review ► main
                  ├─► subtask branch 01 ─┐ merge --no-ff
                  └─► subtask branch 02 ─┘ (local only, never pushed)
```

Scripts are in `${CLAUDE_SKILL_DIR}/scripts/`.

## 1. Branches

Never commit on `main`, and never push to it directly.

```bash
git fetch origin
git switch --no-track -c <branch> origin/main
```

`--no-track` matters: otherwise the new branch tracks `origin/main`.

**Feature branch: `<type>/<name>`**, lower case, hyphens, a few words.
- Take the type from the commit table in section 2, and the name from what the work does: `refactor/split-rollout-module`, `fix/sampling-temperature`.
- If the work is a task on the board in `fibo:workspace`, put its ID first: `feat/s5-univariate-fidelity`. For several tasks use the range: `feat/s5-s8-univariate-fidelity`.
- If no task matches, leave the ID out. Do not invent one, and do not ask the user for one.
- Use the same name for the subtask branches and the feature-tracker file, and as the basis of the PR title.

**Subtask branch: `<feature-branch>--<nn>-<name>`**, e.g. `feat/s5-univariate-fidelity--02-acf-metrics`. Git cannot hold both `feat/x` and `feat/x/y`, hence the `--`. Use one only when subtasks run in parallel; for a single line of work, commit on the feature branch.

If you are already on a feature branch for the same task, stay there. If there are uncommitted changes you did not make, ask before touching them.

## 2. Commits

```
<type>(<optional scope>): <summary>

<optional body: why, not how>
```

Imperative, lower case, no full stop, at most 72 characters.

| Type | Use for |
|---|---|
| `feat` | new capability |
| `fix` | bug fix |
| `refactor` | restructuring, same behaviour |
| `perf` | faster, same behaviour |
| `test` | tests only |
| `docs` | documentation only |
| `chore` | maintenance, configuration |
| `build`, `ci`, `style`, `revert` | as named |

- Good: `feat(gating): add temperature annealing to expert router`
- Bad: `Added diagnostics` (no type, past tense)
- Bad: `feat: add regional variance, annealing and entropy` (three changes)

**At most 200 changed lines per commit.** Stage one logical step, then check:

```bash
bash ${CLAUDE_SKILL_DIR}/scripts/check-commit-size.sh
```

If it fails, unstage and split the work (`git add <files>` or `git add -p`). Generated files and vendored libraries may exceed the limit in a commit of their own. If anything else cannot be split, ask the user.

Never commit raw data, `cache.pkl`, checkpoints, tokens or generated results. Look at `git status` before `git add`; do not use `git add -A` in `fibonacci_neural_sde`.

## 3. Worktrees for parallel subtasks

```bash
W=${CLAUDE_SKILL_DIR}/scripts/worktree.sh
bash $W create <repo> <subtask-branch> <feature-branch>   # last output line is the path
bash $W list   <repo>
bash $W remove <repo> <subtask-branch>
```

- In `fibonacci_neural_sde` the worktree leaves out about 390 MB of data and links the raw data instead. **Run `source .fibo-env` in every shell before Python**, or `amgm` is imported from the main checkout.
- `Data/Synthetic` is empty in a worktree. Copy in what the subtask needs.
- One worktree per subtask. Do not edit the main checkout while subtasks run.
- Do not use the Agent tool's `isolation: "worktree"`. It copies the repo the session started in, which is often a different one, and has none of the setup above.
- `remove` stops if there is uncommitted work or untracked output. Save what matters. Use `KEEP_NOTHING=1` only for output you know is disposable.

## 4. Merging subtasks into the feature branch

One at a time, in dependency order, from the checkout that has the feature branch:

```bash
git merge --no-ff <subtask-branch> -m "merge: <subtask name>"
```

1. Before merging, the subtask's tests pass in its worktree and `git log <feature>..<subtask>` shows only its own commits.
2. After merging, run the affected tests on the feature branch. If they fail, fix that before the next merge.
3. On a conflict, understand both sides. If they disagree on behaviour, not only on text, ask.
4. Remove the worktree and delete the merged branch with `git branch -d`, never `-D`.

## 5. Pull requests

Only the feature branch is published. Before pushing, bring in `origin/main` with a merge (no rebase once pushed), run the full tests and read the whole diff.

```bash
git push -u origin <feature-branch>
gh pr create --base main --title "<type>(<scope>): <summary>" --body-file <file>
```

Use [references/pr-template.md](references/pr-template.md) for the body. Rules:
- Results state seeds, data period and whether they are in-sample. Never paste a number that has no run behind it.
- The repo has no CI, so paste the local test command and its last line.
- Open it as a draft if anything is unfinished.

When the user asked for work that ends in a PR, or runs `fibo:orchestrate`, pushing the feature branch and opening the PR is part of the job. Otherwise ask first.

**Review comments:** `gh pr view <n> --comments` and `gh api repos/{owner}/{repo}/pulls/<n>/comments`. Fix in new commits, do not force-push, and answer each comment with what changed. If you disagree, say why and leave the decision to the reviewer.

## 6. Merging into `main`

Only when **one** of these holds:
- a teammate approved the PR, checked with `gh pr view <n> --json reviewDecision,reviews,mergeable`;
- the user explicitly told you to merge this PR.

`main` has no branch protection, so GitHub will not stop a wrong merge. Your own review, or another agent's, does not count as approval. Commits pushed after an approval need a new look: tell the user what changed.

```bash
gh pr merge <n> --merge --delete-branch
```

Use merge commits; squashing would undo the small commits. Afterwards update the task board in `fibo:workspace` and the feature-tracker file.

## 7. Overleaf

Overleaf has one branch, `main`, and no pull requests. Co-authors edit the same files live.

```bash
O=${CLAUDE_SKILL_DIR}/scripts/overleaf.sh
bash $O status     # are there new edits on Overleaf?
bash $O pull       # always before editing
bash $O push       # only after the user agreed to this push
```

- Commit small and touch only the lines you need, so co-authors' edits merge cleanly.
- If a pull conflicts, show both versions to the user. Never overwrite a co-author's text.
- The script reads the token from its file. Never print that file, copy the token into a command, URL, config or document, or use `git push` with a token yourself.
- The course report is read only.
