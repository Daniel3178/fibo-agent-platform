#!/usr/bin/env bash
# Isolated git worktrees for subtasks.
#   worktree.sh create <repo> <branch> <base>   prints the worktree path on the last line
#   worktree.sh list   <repo>
#   worktree.sh remove <repo> <branch>          refuses if there is uncommitted work
# <repo> is a path to a main checkout. Worktrees go to <workspace>/.worktrees/<repo>/<branch with / as +>.
#
# For fibonacci_neural_sde, large tracked folders are left out of the checkout (about 390 MB) and the raw
# data is linked to the main checkout. Source <worktree>/.fibo-env before running Python: without its
# PYTHONPATH, `python experiments/...` imports amgm from the MAIN checkout.
set -euo pipefail

usage() { sed -n '2,10p' "$0" >&2; exit 2; }
[[ $# -ge 2 ]] || usage
cmd=$1
repo=$(git -C "$2" rev-parse --path-format=absolute --git-common-dir)
repo=$(dirname "$repo")
path_for() { echo "$(dirname "$repo")/.worktrees/$(basename "$repo")/${1//\//+}"; }

RAW=Data/data-20250505

create() {
  local branch=$1 base=$2 wt
  wt=$(path_for "$branch")
  [[ ! -e "$wt" ]] || { echo "worktree.sh: $wt already exists" >&2; exit 1; }
  git -C "$repo" rev-parse --verify -q "$base^{commit}" >/dev/null || { echo "worktree.sh: unknown base '$base'" >&2; exit 1; }
  mkdir -p "$(dirname "$wt")"
  if git -C "$repo" show-ref -q --verify "refs/heads/$branch"; then
    git -C "$repo" worktree add -q --no-checkout "$wt" "$branch" >&2
  else
    git -C "$repo" worktree add -q --no-checkout --no-track -b "$branch" "$wt" "$base" >&2
  fi
  if [[ -d "$repo/$RAW" ]]; then
    git -C "$wt" sparse-checkout set --no-cone '/*' '!/Data/' >&2
    # Without this, git sees the linked data folder and reports every file behind it as deleted.
    git -C "$wt" config --worktree sparse.expectFilesOutsideOfPatterns true
    git -C "$wt" checkout -q >&2
    mkdir -p "$wt/Data/Synthetic" "$wt/workspace"
    ln -s "$repo/$RAW" "$wt/$RAW"
    cat > "$wt/.fibo-env" <<ENV
export PYTHONPATH="$wt"
export PATH="$repo/.venv/bin:\$PATH"
ENV
    # info/exclude is shared by all worktrees of the repo and never committed.
    local exclude="$repo/.git/info/exclude"
    grep -qxF '/.fibo-env' "$exclude" 2>/dev/null || echo '/.fibo-env' >> "$exclude"
  else
    git -C "$wt" checkout -q >&2
  fi
  echo "$wt"
}

remove() {
  local wt; wt=$(path_for "$1")
  [[ -d "$wt" ]] || { echo "worktree.sh: no worktree at $wt" >&2; exit 1; }
  local changes
  # Untracked files in the output folders are handled below, as outputs.
  changes=$(git -C "$wt" status --porcelain --untracked-files=all | grep -vE '^\?\? "?(Data/Synthetic|workspace|Results)/' || true)
  if [[ -n "$changes" ]]; then
    echo "worktree.sh: uncommitted work in $wt; commit it or ask the user" >&2
    echo "$changes" >&2
    exit 1
  fi
  # Untracked files (synthetic data, checkpoints, logs) would be lost, so report them first.
  local outputs
  outputs=$(find "$wt/Data/Synthetic" "$wt/workspace" "$wt/Results" -type f 2>/dev/null \
    | while read -r f; do git -C "$wt" ls-files --error-unmatch "$f" >/dev/null 2>&1 || echo "$f"; done || true)
  if [[ -n "$outputs" && "${KEEP_NOTHING:-}" != 1 ]]; then
    echo "worktree.sh: untracked outputs would be deleted; move them, or rerun with KEEP_NOTHING=1:" >&2
    head -20 <<< "$outputs" >&2
    exit 1
  fi
  [[ ! -L "$wt/$RAW" ]] || rm "$wt/$RAW"   # remove the link only, never the data behind it
  git -C "$repo" worktree remove --force "$wt"
  echo "removed $wt (branch $1 kept)"
}

case $cmd in
  create) [[ $# -eq 4 ]] || usage; create "$3" "$4" ;;
  list)   git -C "$repo" worktree list ;;
  remove) [[ $# -eq 3 ]] || usage; remove "$3" ;;
  *)      usage ;;
esac
