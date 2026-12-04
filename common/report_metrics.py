"""Readability metrics of a LaTeX report body: long paragraphs and sentences with many numbers.

Usage: python common/report_metrics.py report.tex [--words 130] [--numbers 3]
Prints the body paragraphs (before \\appendix) longer than --words, and the sentences quoting more
than --numbers results (macros of generated numbers, e.g. \\dcHFlight; hand-written scales such as
"50~s" or "3~km" say where to look and are not counted). Exit 1 if any.
"""
import argparse
import re
import sys

NUM_MACRO = re.compile(r"\\(dc|me|mo|gr|ap|ag|cr|du|tb)[A-Z][A-Za-z]*")
SKIP_ENVS = ("figure", "table", "equation", "takehome", "abstract", "thebibliography", "tabular")


def body_paragraphs(tex):
    tex = tex.split("\\begin{document}", 1)[-1].split("\\appendix", 1)[0]
    tex = re.sub(r"(?m)%.*$", "", tex)
    for env in SKIP_ENVS:
        tex = re.sub(r"\\begin\{%s\*?\}.*?\\end\{%s\*?\}" % (env, env), "\n\n", tex, flags=re.S)
    yield from re.split(r"\n\s*\n", tex)


def words(text):
    text = re.sub(r"\$[^$]*\$", " x ", text)
    text = re.sub(r"\\[A-Za-z]+\*?(\[[^]]*\])?", " ", text)
    return re.findall(r"[A-Za-z]+", text)


def count_numbers(sentence):
    s = re.sub(r"\\(ref|eqref|label|cite)\{[^}]*\}", "", sentence)
    s = re.sub(r"(Fig|Eq|Sec|Appendix|Part|Table)s?\.?~?\S*", "", s)
    return len(NUM_MACRO.findall(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tex")
    ap.add_argument("--words", type=int, default=130)
    ap.add_argument("--numbers", type=int, default=3)
    a = ap.parse_args()
    tex = open(a.tex).read()
    bad = 0
    for par in body_paragraphs(tex):
        n = len(words(par))
        head = " ".join(par.split())[:90]
        if n > a.words:
            bad += 1
            print(f"LONG {n:4d} words | {head}")
        for sent in re.split(r"(?<=[.;:])\s+(?=[A-Z\\(])", par):
            k = count_numbers(sent)
            if k > a.numbers:
                bad += 1
                print(f"NUMS {k:4d}       | {' '.join(sent.split())[:90]}")
    print(f"{bad} flags")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
