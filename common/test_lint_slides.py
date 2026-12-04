"""Tests of lint_slides on tiny inline decks."""
from common import lint_slides as L

PRE = r"""\documentclass{beamer}
\newcommand{\take}[1]{\par\textbf{Take home.} #1}
\newcommand{\fig}[2][0.5\textheight]{\adjustbox{max height=#1}{\includegraphics{#2}}}
\begin{document}
"""


def write(tmp_path, body, name='deck.tex'):
    p = tmp_path / name
    p.write_text(PRE + body + '\n\\end{document}\n')
    return str(p)


GOOD = r"""
\begin{frame}{One}
\fig[0.8\textheight]{a.pdf}
Short \textbf{claim} here and \textbf{another}.
\take{The gap is \textbf{large}.}
\end{frame}
\begin{frame}{Two}
\fig[0.75\textheight]{b.pdf}
\fig[0.7\textheight]{c.pdf}
\textbf{Bold} line.
\take{Done.}
\end{frame}
"""

HEAVY = r"""
\begin{frame}{Heavy}
\includegraphics[height=20mm]{a.pdf}
\begin{itemize}\item one \item two \item three \item four\end{itemize}
\end{frame}
\begin{frame}{Words}
\includegraphics[height=60mm]{b.pdf}
\take{ok}
""" + ' '.join(['word'] * 120) + r"""
\end{frame}
\begin{frame}{Plain}
\item a \item b \item c
\end{frame}
"""

TECH = r"""
\begin{frame}{Main}
\fig{a.pdf} text \take{yes}
\end{frame}
\section{Technical slides}
\begin{frame}{Tech}
\begin{itemize}\item x \item y \item z \item w\end{itemize}
\end{frame}
"""


def test_good_deck_passes(tmp_path):
    means, flags, n = L.lint(write(tmp_path, GOOD))
    assert n == 2
    assert means['items'] == 0
    assert means['figs'] == 1.5
    assert abs(means['height'] - st_mean([0.8, 0.75, 0.7])) < 1e-9
    assert means['take'] == 1.0
    assert means['bold'] == 2.0            # 3 spans (one inside \take) and 1 span, over 2 frames
    assert flags == []


def st_mean(xs):
    return sum(xs) / len(xs)


def test_heavy_deck_fails_and_flags(tmp_path):
    means, flags, n = L.lint(write(tmp_path, HEAVY))
    assert n == 3
    assert means['items'] == (4 + 0 + 3) / 3
    assert abs(means['height'] - st_mean([20 / 70, 60 / 70])) < 1e-9
    assert means['take'] == 1 / 3
    why = {i: w for i, _, w in flags}
    assert '4 bullets' in why[1] and 'small figure (0.29)' in why[1] and 'no take home' in why[1]
    assert '121 words' in why[2]
    assert why[3] == ['3 bullets']          # no figure: no take-home flag
    lines = L.report(means, flags, n)
    assert any('FAIL' in x for x in lines) and len(lines) <= 20


def test_technical_part_excluded(tmp_path):
    means, flags, n = L.lint(write(tmp_path, TECH))
    assert n == 1 and means['items'] == 0 and flags == []
    # without a split marker, everything is the body
    means, _, n = L.lint(write(tmp_path, TECH.replace('\\section{Technical slides}', '')))
    assert n == 2 and means['items'] == 2


def test_appendix_and_body_until(tmp_path):
    body = GOOD + '\\appendix\n' + HEAVY
    assert L.lint(write(tmp_path, body))[2] == 2
    assert L.lint(write(tmp_path, body), body_until=r'\\begin\{frame\}\{Heavy\}')[2] == 2
    assert L.lint(write(tmp_path, body), body_until=r'NOWHERE')[2] == 5


def test_input_is_flattened_and_macro_bullets(tmp_path):
    (tmp_path / 'part.tex').write_text('\\begin{frame}{In}\\fig{a.pdf}\\obs{x}\\ded{y}\\ans{q}{z}\\take{t}\\end{frame}\n')
    means, flags, n = L.lint(write(tmp_path, '\\input{part}\n'))
    assert n == 1 and means['items'] == 0       # items count \item only
    assert flags[0][2] == ['3 bullets']         # \obs, \ded, \ans count as bullets in the flag


def test_figure_macro_default_height(tmp_path):
    means, _, _ = L.lint(write(tmp_path, '\\begin{frame}{F}\\fig{a.pdf} words here\\end{frame}\n'))
    assert means['height'] == 0.5               # default [0.5\textheight]
