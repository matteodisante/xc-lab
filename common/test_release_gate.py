"""Tests of the release gate's text scan (common/release_gate.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import release_gate as rg  # noqa: E402

DOC = r"""\documentclass{article}
\newcommand{\todo}[1]{[TODO #1]}
\begin{document}
Clean text with \Macro{} and a cite~\cite{a2020} in 2019, Sec.~3.2, width \includegraphics[width=0.9\linewidth]{f}.
Math $x = 0.37$ and \begin{equation} y = 12~km \end{equation} are skipped. % a comment with \todo{x} and 0.55
A leftover \todo{fix} here.
The 90\% band is wide, \uncut, \open, [running].
Typed 0.42 and 35~km and 12\% in prose.
A hidden one. % TODO-MACRO: bands
\end{document}
"""


def test_markers_and_typed_numbers(tmp_path):
    f = tmp_path / "p.tex"
    f.write_text(DOC)
    errors, warnings = rg.scan(f)
    kinds = sorted(k for _, k, _ in errors)
    assert kinds == sorted(["todo", "90% band", "uncut", "open", "running", "TODO-MACRO"])
    assert {n for n, k, _ in errors if k == "todo"} == {6}  # the definition and the comment are not flagged
    typed = {(n, k.split()[-1]) for n, k, _ in warnings}
    assert typed == {(7, "90\\%"), (8, "0.42"), (8, "35~km"), (8, "12\\%")}  # not the cite year, Sec. 3.2, the width, the math or the comment
