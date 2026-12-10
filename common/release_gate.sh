#!/usr/bin/env bash
# Release gate for a paper: "delivered" means this passes.
# Usage: common/release_gate.sh [--strict] paper.tex [more.tex]   (compile first: it reads paper.log and paper.pdf)
# Fails (exit 1) and lists file:line for \todo, TODO-MACRO, \uncut, \open, [running], "90%" in the body; undefined
# references or citations and a stale or missing PDF/log; whatever common/check_layout.sh finds.
# Numbers typed in prose (decimals, or 2+ digits with %, km, s, min, h) are warnings, errors with --strict
# (heuristic in common/release_gate.py). On success: the PDF sha256 and a suggested tag name release/<paper>-YYYYMMDD.
here="$(cd "$(dirname "$0")" && pwd)"
strict=""; texs=()
for a in "$@"; do if [ "$a" = "--strict" ]; then strict="--strict"; else texs+=("$a"); fi; done
[ ${#texs[@]} -gt 0 ] || { echo "usage: $0 [--strict] paper.tex [more.tex]"; exit 2; }
status=0
for tex in "${texs[@]}"; do
  [ -f "$tex" ] || { echo "$tex: no such file"; status=1; continue; }
  base="${tex%.tex}"; log="$base.log"; pdf="$base.pdf"
  echo "== $tex"
  python3 "$here/release_gate.py" $strict "$tex" || status=1
  if [ ! -f "$log" ] || [ ! -f "$pdf" ]; then echo "$tex: no log or PDF, compile first"; status=1; continue; fi
  if [ "$tex" -nt "$pdf" ]; then echo "$tex: newer than its PDF, recompile"; status=1; fi
  und=$(grep -nE "LaTeX Warning: (Reference|Citation) .* undefined|There were undefined (references|citations)" "$log")
  if [ -n "$und" ]; then echo "$log: undefined references or citations"; echo "$und" | sed 's/^/  /'; status=1; fi
  "$here/check_layout.sh" "$tex" || status=1
done
if [ $status -eq 0 ]; then
  for tex in "${texs[@]}"; do
    name="$(basename "${tex%.tex}")"; name="${name#paper_}"
    echo "gate passed: $tex  sha256 $(shasum -a 256 "${tex%.tex}.pdf" | cut -d' ' -f1)"
    echo "  suggested tag: release/$name-$(date +%Y%m%d)"
  done
else
  echo "gate FAILED"
fi
exit $status
