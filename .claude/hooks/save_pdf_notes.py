#!/usr/bin/env python3
"""PreToolUse hook (Bash): before a LaTeX compile, save the annotations of the PDF about to be overwritten.

For `latexmk`/`pdflatex`/`xelatex`/`lualatex <name>.tex` it looks for `<name>.pdf` (following a leading
`cd <dir> &&`). If the PDF holds highlights, underlines or notes, they are written, with page and section,
to `<dir>/out/annotations_<name>_<YYYYmmdd-HHMMSS>.md` (out/ is git-ignored; a new file each time, so an
unapplied list is never overwritten) and Claude is told the path. Never blocks: any error exits 0.
Compiles run by Matteo himself (VS Code) are not seen by this hook.
"""
import json
import os
import re
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMPILERS = {"latexmk", "pdflatex", "xelatex", "lualatex"}


def pdfs_to_compile(cmd: str, cwd: str):
    """Yield (directory, name) for every compile in the command line."""
    for seg in re.split(r"&&|\|\||;|\n", cmd):
        try:
            toks = shlex.split(seg)
        except ValueError:
            continue
        if toks[:1] == ["cd"] and len(toks) > 1:
            cwd = os.path.normpath(os.path.join(cwd, os.path.expanduser(toks[1])))
            continue
        if not toks or os.path.basename(toks[0]) not in COMPILERS:
            continue
        for t in toks[1:]:
            if t.endswith(".tex"):
                yield cwd, os.path.basename(t)[:-4]


def main() -> int:
    data = json.load(sys.stdin)
    cmd, cwd = data["tool_input"]["command"], data.get("cwd") or os.getcwd()
    saved = []
    for d, name in pdfs_to_compile(cmd, cwd):
        pdf = os.path.join(d, name + ".pdf")
        if not os.path.exists(pdf):
            continue
        r = subprocess.run(
            [os.path.join(ROOT, "common/memguard.sh"), "2", "uv", "run", "--with", "pymupdf", "python",
             os.path.join(ROOT, "common/pdf_notes.py"), pdf, "--archive"],
            capture_output=True, text=True, timeout=60)
        if r.returncode == 0 and r.stdout.strip():
            saved.append(r.stdout.strip())
    if saved:
        msg = ("The PDF about to be recompiled holds Matteo's annotations; saved to "
               + ", ".join(saved) + ". Read them and apply them to the .tex (they vanish from the PDF).")
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": msg}}))
    return 0


try:
    sys.exit(main())
except Exception:
    sys.exit(0)
