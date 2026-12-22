#!/usr/bin/env bash
# Compile an Overleaf project outside its folder and list the problems.
#   compile.sh [OUTPUT_DIR]            the active paper (default output: a new temporary folder)
#   PROJECT=COURSE_REPORT compile.sh   the course report
# Exit code 0 only if LaTeX reported no errors.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
src=$("$here/../../../scripts/workspace.sh" "${PROJECT:-PAPER}") || exit 1
out=${1:-$(mktemp -d)}
mkdir -p "$out"; out=$(cd "$out" && pwd -P)
cd "$src" || exit 1
timeout 180 latexmk -pdf -interaction=nonstopmode -file-line-error -outdir="$out" main.tex > "$out/build.log" 2>&1
status=$?

echo "== Errors"
grep -hE '^(\./)?[^ :]+\.tex:[0-9]+:|^! ' "$out/build.log" | sed 's#^\./##' | sort -t: -k2,2n -u
echo "== Undefined references and citations"
grep -hE "(Reference|Citation) \`[^']+' .*undefined" "$out/main.log" 2>/dev/null | sort -u
echo "== Overfull lines wider than 10pt"
grep -hE 'Overfull \\hbox \(([1-9][0-9]+)' "$out/main.log" 2>/dev/null | sort -u | head -20
echo "== Result: latexmk exit $status, PDF: $(ls "$out/main.pdf" 2>/dev/null || echo none)"
exit $status
