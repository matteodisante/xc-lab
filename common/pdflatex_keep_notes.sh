#!/bin/bash
# pdflatex wrapper for latexmk: keep Matteo's PDF annotations across the compile.
# Before: remember the annotations of the PDF about to be overwritten (and list the new ones for Claude).
# After:  put the highlights back on the new PDF.
# Used as `$pdflatex = '<this script> pdflatex %O %S';` in ~/.latexmkrc. Only acts under xc-lab, never
# fails the build.
HERE="$(cd "$(dirname "$0")" && pwd)"
src="${@: -1}"
pdf="$(basename "${src%.tex}").pdf"
notes() { "$HERE/memguard.sh" 2 uv run --with pymupdf python "$HERE/pdf_notes.py" "$pdf" "$1" >/dev/null 2>&1; }
act=false
case "$PWD" in "$(dirname "$HERE")"/*) act=true ;; esac
$act && [ -f "$pdf" ] && notes --sync
"$@"
rc=$?
$act && [ $rc -eq 0 ] && [ -f "$pdf" ] && notes --restore
exit $rc
