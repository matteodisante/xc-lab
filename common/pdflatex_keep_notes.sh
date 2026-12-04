#!/bin/bash
# pdflatex wrapper for latexmk: save the annotations of the PDF about to be overwritten, then compile.
# Used as `$pdflatex = '<this script> pdflatex %O %S';` in a latexmkrc. Only acts under xc-lab, never fails the build.
HERE="$(cd "$(dirname "$0")" && pwd)"
src="${@: -1}"
pdf="$(basename "${src%.tex}").pdf"
case "$PWD" in
  "$(dirname "$HERE")"/*)
    [ -f "$pdf" ] && "$HERE/memguard.sh" 2 uv run --with pymupdf python "$HERE/pdf_notes.py" "$pdf" --archive >/dev/null 2>&1
    ;;
esac
exec "$@"
