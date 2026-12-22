#!/usr/bin/env bash
# Run a git network command on an Overleaf project, authenticated with the token file.
#   overleaf.sh fetch|pull|status           on the active research paper
#   overleaf.sh push                        only after the user agreed to this push
#   PROJECT=COURSE_REPORT overleaf.sh pull  the old course report (never pushed)
# The token is read inside the credential helper: it is never printed, stored or put on a command line.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
ws="$here/../../../scripts/workspace.sh"
project=${PROJECT:-PAPER}
dir=$("$ws" "$project")
OVERLEAF_TOKEN_FILE=$("$ws" OVERLEAF_TOKEN_FILE)
export OVERLEAF_TOKEN_FILE
[[ -r "$OVERLEAF_TOKEN_FILE" ]] || { echo "overleaf.sh: token file missing: $OVERLEAF_TOKEN_FILE" >&2; exit 1; }

helper='!f() { [ "$1" = get ] || exit 0; echo username=git; printf "password=%s\n" "$(tr -d "[:space:]" < "$OVERLEAF_TOKEN_FILE")"; }; f'
g() { GIT_TERMINAL_PROMPT=0 git -C "$dir" -c credential.helper= -c credential.helper="$helper" "$@"; }

case ${1:-} in
  fetch)  g fetch origin ;;
  pull)   g pull --rebase origin main ;;
  status) g fetch -q origin; git -C "$dir" status -sb; git -C "$dir" log --oneline HEAD..origin/main ;;
  push)
    [[ "$project" == PAPER ]] || { echo "overleaf.sh: the course report is read-only" >&2; exit 1; }
    [[ "$(git -C "$dir" branch --show-current)" == main ]] || { echo "overleaf.sh: Overleaf only accepts main" >&2; exit 1; }
    g fetch -q origin
    git -C "$dir" merge-base --is-ancestor origin/main HEAD || { echo "overleaf.sh: Overleaf has newer edits; pull first" >&2; exit 1; }
    g push origin main ;;
  *) sed -n '2,6p' "$0" >&2; exit 2 ;;
esac
