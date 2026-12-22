#!/usr/bin/env bash
# Print the paths of the sebx workspace as KEY=value lines. Works from any repo, subfolder or worktree.
#   workspace.sh            all keys
#   workspace.sh SDE        one value (exit 1 if that repo is missing)
#   eval "$(workspace.sh)"  load them as shell variables
# Set SEBX_ROOT to override detection.
set -euo pipefail

is_root() { [[ -d "$1/fibonacci_neural_sde" && -d "$1/fibo-agent-platform" ]]; }

find_root() {
  if [[ -n "${SEBX_ROOT:-}" ]]; then echo "$SEBX_ROOT"; return; fi
  local start dir common
  # In a worktree, --git-common-dir leads back to the main checkout.
  common=$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)
  for start in "$PWD" "${common:+$(dirname "$common")}" "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; do
    dir=$start
    while [[ -n "$dir" && "$dir" != / ]]; do
      if is_root "$dir"; then echo "$dir"; return; fi
      dir=$(dirname "$dir")
    done
  done
  echo "workspace.sh: cannot find the sebx workspace; set SEBX_ROOT" >&2
  return 1
}

# Overleaf projects sit one level down, in a folder named after the project id.
overleaf() { local f; for f in "$1"/*/main.tex; do [[ -f "$f" ]] && dirname "$f" && return; done; true; }

ROOT=$(find_root)
declare -A P=(
  [ROOT]="$ROOT"
  [PLATFORM]="$ROOT/fibo-agent-platform"
  [SDE]="$ROOT/fibonacci_neural_sde"
  [PAPER]="$(overleaf "$ROOT/fibo-research-overleaf")"
  [COURSE_REPORT]="$(overleaf "$ROOT/fibo-overleaf")"
  [OVERLEAF_TOKEN_FILE]="$ROOT/fibo-overleaf/repo-token.txt"
  [WORKTREES]="$ROOT/.worktrees"
  [TRACKER]="$ROOT/fibo-agent-platform/feature-tracker"
)

if [[ $# -gt 0 ]]; then
  [[ -n "${P[$1]:-}" ]] || { echo "workspace.sh: no path for '$1'" >&2; exit 1; }
  echo "${P[$1]}"
else
  for key in ROOT PLATFORM SDE PAPER COURSE_REPORT OVERLEAF_TOKEN_FILE WORKTREES TRACKER; do
    printf '%s=%q\n' "$key" "${P[$key]}"
  done
fi
