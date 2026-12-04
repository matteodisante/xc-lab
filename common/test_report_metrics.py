import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from report_metrics import body_paragraphs, count_numbers, words  # noqa: E402


def test_counts_only_result_macros():
    s = r"The gap is \grSwapRouteMid{} at \grLagMid~s and \grSwapClockMid, from 50~s to 3~km (Fig.~\ref{fig:a})."
    assert count_numbers(s) == 3


def test_words_skip_math_and_commands():
    assert len(words(r"We take $\alpha^*=1$ and \emph{route} here.")) == 6  # math counts as one word


def test_body_stops_at_appendix_and_skips_figures():
    tex = "\\begin{document}\nA b.\n\n\\begin{figure}x y z\\end{figure}\n\nC d.\n\\appendix\nE f."
    pars = [p.strip() for p in body_paragraphs(tex) if p.strip()]
    assert pars == ["A b.", "C d."]


def test_cli_flags_long_paragraph(tmp_path):
    f = tmp_path / "r.tex"
    f.write_text("\\begin{document}\n" + "word " * 140 + "\n\\end{document}")
    out = subprocess.run([sys.executable, str(Path(__file__).parent / "report_metrics.py"), str(f)],
                         capture_output=True, text=True)
    assert out.returncode == 1 and "LONG" in out.stdout
