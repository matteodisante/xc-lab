#!/usr/bin/env bash
# Layout check after a LaTeX compile: lists what sticks out of the page or the frame.
# Usage: common/check_layout.sh path/to/doc.tex [...]   (reads doc.log beside it)
# Reports overfull hbox > 1pt (text, tables, equations past the margin) and overfull vbox > 1pt
# (beamer frames too tall: content runs over the footer). Exit 1 when something is found.
# Overlaps inside figures and legibility are not in the log: render the pages
# (pdftoppm -r 70 -png doc.pdf out/page) and look at the flagged pages.
status=0
for tex in "$@"; do
  log="${tex%.tex}.log"
  [ -f "$log" ] || { echo "$tex: no log, compile first"; status=1; continue; }
  hits=$(grep -E 'Overfull \\[hv]box \(([1-9][0-9]*|[1-9])\.?[0-9]*pt too (wide|high)\)' "$log" \
         | sed -E 's/.*\(([0-9.]+pt too [a-z]+)\)(.*)/\1\2/')
  if [ -n "$hits" ]; then
    echo "== $tex"; echo "$hits"; status=1
  fi
done
exit $status
