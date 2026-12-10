"""Text scan of the release gate (called by release_gate.sh): file:line for each leftover marker (errors) and each typed number (warnings).

    python3 common/release_gate.py paper.tex [more.tex] [--strict]

Errors: \\todo, TODO-MACRO (also in comments), \\uncut, \\open, [running], "90%" (all in the body, after \\begin{document}, comments ignored).
Warnings (errors with --strict): a number typed in prose: a decimal (0.37, 6.8) or a number of 2+ digits with %, km, s, min or h.
Not looked at: comments, preamble, math, equation/align/tikz/verbatim/bibliography environments, \\cite \\ref \\label \\input \\includegraphics
\\texttt \\url \\href arguments, lengths (8.4cm, 0.9\\linewidth), years 19xx/20xx, "Sec. 3.2"-style numbers.
Exit status 1 when there is an error (or a warning with --strict).
"""

import re
import sys
from pathlib import Path

ERRORS = [
    ("todo", re.compile(r"\\todo(?![A-Za-z])")),
    ("uncut", re.compile(r"\\uncut(?![A-Za-z])")),
    ("open", re.compile(r"\\open(?![A-Za-z])")),
    ("running", re.compile(r"\[running\]")),
    ("90% band", re.compile(r"90\s*\\%[~ ]*(?:\\text\{)?(?:band|confidence|CI|interval)")),
]
DEFINITION = re.compile(r"\\(re)?newcommand|\\def\\|\\providecommand|\\DeclareRobustCommand")
BLANK_ENVS = r"equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?|tikzpicture|verbatim|lstlisting|thebibliography|displaymath|math"
BLANKERS = [
    re.compile(r"\\begin\{(" + BLANK_ENVS + r")\}.*?\\end\{\1\}", re.S),
    re.compile(r"(?<!\\)\$\$.*?(?<!\\)\$\$", re.S),
    re.compile(r"(?<!\\)\$.*?(?<!\\)\$", re.S),
    re.compile(r"\\\[.*?\\\]", re.S),
    re.compile(r"\\\(.*?\\\)", re.S),
    re.compile(r"\\(?:cite[a-z]*|ref|eqref|autoref|cref|Cref|pageref|label|input|include|includegraphics|texttt|url|href|doi|bibliography|bibliographystyle|usepackage|"
               r"vspace|hspace|setlength|resizebox|begin|end|newcommand|renewcommand|def|geometry|hypersetup|graphicspath)\*?(\[[^\]]*\])*\{[^{}]*\}(\{[^{}]*\})?"),
    re.compile(r"\d*\.?\d+\s*(?:cm|mm|pt|em|ex|in|\\linewidth|\\textwidth|\\columnwidth|\\hsize|\\textheight)"),
    re.compile(r"\b(?:Sec(?:tion)?s?|Fig(?:ure)?s?|Tables?|Appendix|Eq(?:uation)?s?|Box|S|Panel|Step)\.?(?:~|\\ |\s)\d+(?:\.\d+)*"),
    re.compile(r"\b(?:19|20)\d\d\b(?!\s*(?:~|\\,|\\ )?\s*(?:km|s|min|h)\b)"),
]
DECIMAL = re.compile(r"(?<![\w.\\])\d+\.\d+(?![\w.])")
UNIT = re.compile(r"(?<![\w.\\])\d{2,}(?:\.\d+)?\s*(?:~|\\,|\\ )?\s*(?:\\%|%|km|min|s|h)(?![A-Za-z])")


def blank(m):
    return re.sub(r"[^\n]", " ", m.group())


def body_lines(text):
    """(lineno, raw, text without comments) for the lines between \\begin{document} and \\end{document}."""
    lines = text.split("\n")
    start = next((i + 1 for i, l in enumerate(lines) if re.match(r"\s*\\begin\{document\}", l)), 0)
    end = next((i for i, l in enumerate(lines) if re.match(r"\s*\\end\{document\}", l)), len(lines))
    return [(i + 1, lines[i], re.sub(r"(?<!\\)%.*", "", lines[i])) for i in range(start, end)]


def scan(path):
    """(errors, warnings): lists of (line, kind, text)."""
    errors, warnings = [], []
    rows = body_lines(Path(path).read_text())
    for n, raw, code in rows:
        if "TODO-MACRO" in raw:
            errors.append((n, "TODO-MACRO", raw.strip()))
        if DEFINITION.search(code):
            continue
        for kind, rx in ERRORS:
            if rx.search(code):
                errors.append((n, kind, code.strip()))
    prose = "\n".join(c for _, _, c in rows)
    for b in BLANKERS:
        prose = b.sub(blank, prose)
    first = rows[0][0] if rows else 1
    for i, line in enumerate(prose.split("\n")):
        for rx in (DECIMAL, UNIT):
            for m in rx.finditer(line):
                lo = max(0, m.start() - 30)
                warnings.append((first + i, "typed number " + m.group().strip(), line[lo:m.end() + 30].strip()))
    return errors, warnings


def main(argv):
    strict = "--strict" in argv
    bad = False
    for path in [a for a in argv if not a.startswith("--")]:
        errors, warnings = scan(path)
        for n, kind, s in errors:
            print(f"{path}:{n}: ERROR {kind}: {s[:110]}")
        for n, kind, s in warnings:
            print(f"{path}:{n}: {'ERROR' if strict else 'warning'} {kind}: ...{s[:90]}...")
        print(f"{path}: {len(errors)} errors, {len(warnings)} typed-number warnings", file=sys.stderr)
        bad = bad or bool(errors) or (strict and bool(warnings))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
