#!/usr/bin/env python3
"""Check a beamer deck against five "readability for a talk" measures.

Usage: python common/lint_slides.py DECK.tex [--body-until REGEX]

The deck is flattened (\\input / \\include), cut at the start of the technical part
(first of \\section{Technical slides}, \\appendix, \\partframe{Appendix}; the whole deck if none;
--body-until REGEX overrides), and only that main BODY is measured. It informs, it never
blocks: the exit code is always 0.

The thresholds below are PROVISIONAL. They come from measuring decks Matteo liked (motion_story
body, group_story body) against rejected ones (method assessment 2026-10-23, group_vs_solo at
33a2e4d), and picking cut points that put the liked decks on the good side of most measures and
the rejected ones on the bad side of several. Five decks is a small sample: adjust them when
more decks are judged.

Assumptions: the text area of a slide is 70 mm high (a figure of height 35 mm has fraction 0.5);
a figure with no parsable size is left out of the height measures; a frame counts as a figure
frame when it has an \\includegraphics, a call of a deck macro that wraps one, or a tikzpicture;
divider frames (under 3 words, no figure) are ignored.
"""
import argparse
import os
import re
import statistics as st

# ---- thresholds (provisional, from the measurement described in the docstring) ----
MAX_ITEMS_PER_FRAME = 0.6      # mean \item per frame, <=
MIN_FIGS_PER_FRAME = 0.85      # mean figures per frame, >=
MIN_FIG_HEIGHT_FRAC = 0.58     # mean figure height / text height, >=
MIN_TAKEHOME_SHARE = 0.70      # share of frames with a take home, >=
MIN_BOLD_PER_FRAME = 1.5       # mean \textbf spans per frame, >=
# per-frame flags
MAX_BULLETS = 2                # more than this many bullets flags the frame
MAX_WORDS = 100                # more than this many words flags the frame
MIN_FRAME_FIG_HEIGHT = 0.45    # a figure smaller than this fraction of the text height flags the frame

TEXTW, TEXTH = 146.0, 70.0     # mm, assumed beamer 16:9 text area
MAX_FLAG_LINES = 12            # flagged frames printed, the rest summarised

DEFAULT_SPLITS = [r'\\section\{Technical slides\}', r'\\appendix\b', r'\\partframe\{Appendix\}']
# deck macros that stand for bullets (\obs, \ded, \ans = 1; the wide q-steps carry two observations)
BULLET_MACROS = {'obs': 1, 'ded': 1, 'ans': 1, 'qstepwide': 2, 'qstepwidetop': 2, 'qsteptab': 2}
TAKE_RE = re.compile(r'\\(take|takeaway|qstep|qstepwide|qstepwidetop|qsteptab)(?![a-zA-Z])'
                     r'|\\begin\{takehome\}|Take home')


# ------------------------------------------------------------------ flattening
def strip_comments(s):
    return re.sub(r'(?<!\\)%.*', '', s)


def flatten(path, rootdir, depth=0):
    """File text with \\input / \\include replaced by the file content (missing files vanish)."""
    try:
        with open(path, errors='ignore') as f:
            s = strip_comments(f.read())
    except OSError:
        return ''
    if depth > 8:
        return s

    def rep(m):
        name = m.group(2).strip()
        if '#' in name:
            return m.group(0)
        for cand in (name, name + '.tex'):
            p = os.path.normpath(os.path.join(rootdir, cand))
            if os.path.isfile(p):
                return '\n' + flatten(p, rootdir, depth + 1) + '\n'
        return ''
    return re.sub(r'\\(input|include)\{([^}]*)\}', rep, s)


# ------------------------------------------------------------------ brace helpers
def grp(s, i):
    """s[i] == '{' -> (content, index after the matching brace)."""
    d, j = 0, i
    while j < len(s):
        c = s[j]
        if c == '\\':
            j += 2
            continue
        if c == '{':
            d += 1
        elif c == '}':
            d -= 1
            if d == 0:
                return s[i + 1:j], j + 1
        j += 1
    return s[i + 1:], len(s)


def skip_opt(s, j):
    """Optional [..] argument at s[j:] -> (content, index after); (None, j) if absent."""
    k = j
    while k < len(s) and s[k] in ' \t':
        k += 1
    if k < len(s) and s[k] == '[':
        d, m = 0, k
        while m < len(s):
            if s[m] == '{':
                _, m = grp(s, m)
                continue
            if s[m] == '[':
                d += 1
            elif s[m] == ']':
                d -= 1
                if d == 0:
                    return s[k + 1:m], m + 1
            m += 1
    return None, j


def count_spans(s, name):
    """Number of \\name{...} calls."""
    n = 0
    for m in re.finditer(r'\\' + name + r'(?![a-zA-Z])\*?', s):
        j = m.end()
        _, j = skip_opt(s, j)
        while j < len(s) and s[j] in ' \t':
            j += 1
        if j < len(s) and s[j] == '{':
            n += 1
    return n


def drop_cmds(s, names):
    """Remove \\name[opt]{arg} for the given names (one mandatory argument each)."""
    pat = re.compile(r'\\(' + '|'.join(names) + r')(?![a-zA-Z])\*?')
    out, i = [], 0
    while True:
        m = pat.search(s, i)
        if not m:
            out.append(s[i:])
            break
        out.append(s[i:m.start()])
        _, j = skip_opt(s, m.end())
        k = j
        while k < len(s) and s[k] in ' \t\n':
            k += 1
        i = grp(s, k)[1] if k < len(s) and s[k] == '{' else j
    return ''.join(out)


# ------------------------------------------------------------------ macros
def macro_defs(s):
    """name -> (nargs, default_opt, body) for \\newcommand-like definitions."""
    defs = {}
    for m in re.finditer(r'\\(?:newcommand|renewcommand|providecommand)\*?\s*\{?\\([a-zA-Z]+)\}?', s):
        k = m.end()
        nargs, dflt = 0, None
        mm = re.match(r'\s*\[(\d)\]', s[k:])
        if mm:
            nargs = int(mm.group(1))
            k += mm.end()
        mm = re.match(r'\s*\[([^\]]*)\]', s[k:])
        if mm:
            dflt = mm.group(1)
            k += mm.end()
        while k < len(s) and s[k] in ' \t\n':
            k += 1
        if k < len(s) and s[k] == '{':
            defs[m.group(1)] = (nargs, dflt, grp(s, k)[0])
    return defs


def remove_defs(s):
    """Delete \\newcommand / \\renewcommand / \\providecommand / \\def definitions."""
    out, i = [], 0
    pat = re.compile(r'\\(?:newcommand|renewcommand|providecommand|def)\*?\s*\{?\\[a-zA-Z]+\}?')
    while True:
        m = pat.search(s, i)
        if not m:
            out.append(s[i:])
            break
        out.append(s[i:m.start()])
        k = m.end()
        while True:
            mm = re.match(r'\s*\[[^\]]*\]', s[k:])
            if not mm:
                break
            k += mm.end()
        while k < len(s) and s[k] in ' \t\n':
            k += 1
        if k < len(s) and s[k] == '{':
            _, k = grp(s, k)
        i = k
    return ''.join(out)


def figure_macros(flat):
    """Macros with arguments whose body draws a figure: name -> (nargs, default_opt, body)."""
    return {n: v for n, v in macro_defs(flat).items()
            if v[0] > 0 and re.search(r'\\includegraphics|\\animategraphics|tikzpicture', v[2])}


# ------------------------------------------------------------------ figures
def dim_frac(v, axis):
    """'0.5\\textheight', '46mm', '4cm' -> fraction of the text area (None if unparsable)."""
    v = v.strip()
    m = re.match(r'^([0-9.]*)\s*\\(textwidth|linewidth|columnwidth|textheight|paperwidth|paperheight)$', v)
    if m:
        k = float(m.group(1)) if m.group(1) else 1.0
        mm = {'textwidth': TEXTW, 'linewidth': TEXTW, 'columnwidth': TEXTW, 'textheight': TEXTH,
              'paperwidth': 160, 'paperheight': 90}[m.group(2)]
        return k * mm / (TEXTW if axis == 'w' else TEXTH)
    m = re.match(r'^([0-9.]+)\s*(mm|cm)$', v)
    if m:
        mm = float(m.group(1)) * (10 if m.group(2) == 'cm' else 1)
        return mm / (TEXTW if axis == 'w' else TEXTH)
    return None


def fig_heights(frame, figmacros):
    """Height fractions of the figures in a frame; None where the size cannot be parsed."""
    res = []
    for m in re.finditer(r'\\includegraphics\s*(\[([^\]]*)\])?', frame):
        h = None
        for k, v in re.findall(r'(width|height|totalheight)\s*=\s*([^,\]]+)', m.group(2) or ''):
            if k != 'width':
                h = dim_frac(v, 'h')
        res.append(h)
    for name, (na, dflt, body) in figmacros.items():
        for m in re.finditer(r'\\' + name + r'(?![a-zA-Z])', frame):
            opt, _ = skip_opt(frame, m.end())
            hv = opt if opt is not None else dflt
            h = None
            if re.search(r'(max totalheight|max height|height)=#1', body):
                if hv:
                    h = dim_frac(hv, 'h')
            else:
                for k, v in re.findall(r'(width|height|totalheight)\s*=\s*([^,\]}]+)', body):
                    if k == 'width':
                        continue
                    if '#1' in v and hv:
                        v = v.replace('#1', hv)
                        if re.match(r'^[0-9.]+$', hv):
                            v = hv + '\\textheight'
                    h = dim_frac(v, 'h')
            res.append(h)
    return res


def count_figures(frame, figmacros):
    n = len(re.findall(r'\\(includegraphics|animategraphics)\b', frame))
    n += len(re.findall(r'\\begin\{tikzpicture\}', frame))
    for name in figmacros:
        n += len(re.findall(r'\\' + name + r'(?![a-zA-Z])', frame))
    return n


# ------------------------------------------------------------------ words
def count_words(frame, figmacros):
    """Words of running text: no figures, tables, math, or command names."""
    t = re.sub(r'\\begin\{(figure\*?|table\*?|tikzpicture|tabular\*?|tabularx)\}.*?\\end\{\1\}', ' ', frame, flags=re.S)
    for pat in (r'\\begin\{(equation|align|gather|multline|eqnarray|displaymath|flalign)\*?\}.*?\\end\{\1\*?\}',
                r'\\\[.*?\\\]', r'\$\$.*?\$\$', r'\\\$', r'\$[^$]*\$', r'\\\(.*?\\\)'):
        t = re.sub(pat, ' ', t, flags=re.S)
    t = drop_cmds(t, ['label', 'ref', 'eqref', 'url', 'vspace', 'hspace', 'includegraphics', 'input',
                      'hypertarget', 'hyperlink', 'color', 'setlength', 'tgt', 'lnk', 'back', 'toplinks',
                      'backlink'] + list(figmacros))
    t = re.sub(r'\\[a-zA-Z]+\*?|\\[^a-zA-Z]', ' ', t)
    t = re.sub(r'[{}\[\]~&]', ' ', t)
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’.,\-]*", t))


# ------------------------------------------------------------------ deck
def split_frames(body):
    """List of (title, text) for each frame of the body."""
    frames = []
    for m in re.finditer(r'\\begin\{frame\}(?:<[^>]*>)?(\[[^\]]*\])?(.*?)\\end\{frame\}', body, flags=re.S):
        text, title = m.group(2), ''
        k = 0
        while k < len(text) and text[k] in ' \t\n':
            k += 1
        if k < len(text) and text[k] == '{':
            title, k2 = grp(text, k)
            text = text[k2:]
        else:
            ft = re.search(r'\\frametitle\{([^}]*)\}', text)
            title = ft.group(1) if ft else ''
        frames.append((' '.join(title.split()) or '(no title)', text))
    return frames


def main_body(flat, body_until=None):
    """Text between \\begin{document} and the start of the technical part."""
    body = remove_defs(flat.partition('\\begin{document}')[2])
    pats = [body_until] if body_until else DEFAULT_SPLITS
    cuts = [m.start() for m in (re.search(p, body) for p in pats) if m]
    return body[:min(cuts)] if cuts else body


def measure_frame(title, text, figmacros):
    bullets = len(re.findall(r'\\item\b', text))
    items = bullets
    for name, k in BULLET_MACROS.items():
        bullets += k * len(re.findall(r'\\' + name + r'(?![a-zA-Z])', text))
    nfig = count_figures(text, figmacros)
    return dict(title=title, items=items, bullets=bullets, figs=nfig, words=count_words(text, figmacros),
                heights=[h for h in fig_heights(text, figmacros) if h is not None],
                take=bool(TAKE_RE.search(text)), bold=count_spans(text, 'textbf'))


def lint(path, body_until=None):
    """-> (means dict, flags list of (index, title, [reasons]), number of frames)."""
    flat = flatten(path, os.path.dirname(os.path.abspath(path)))
    fm = figure_macros(flat)
    rows = []
    for title, text in split_frames(main_body(flat, body_until)):
        r = measure_frame(title, text, fm)
        if r['words'] < 3 and r['figs'] == 0:
            continue                                  # divider frame
        rows.append(r)
    n = len(rows)
    if n == 0:
        return None, [], 0
    heights = [h for r in rows for h in r['heights']]
    means = dict(items=st.mean(r['items'] for r in rows),
                 figs=st.mean(r['figs'] for r in rows),
                 height=st.mean(heights) if heights else None,
                 take=sum(r['take'] for r in rows) / n,
                 bold=st.mean(r['bold'] for r in rows))
    flags = []
    for i, r in enumerate(rows, 1):
        why = []
        if r['bullets'] > MAX_BULLETS:
            why.append(f"{r['bullets']} bullets")
        if r['words'] > MAX_WORDS:
            why.append(f"{r['words']} words")
        if r['heights'] and min(r['heights']) < MIN_FRAME_FIG_HEIGHT:
            why.append(f"small figure ({min(r['heights']):.2f})")
        if r['figs'] and not r['take'] and r['title'] != '(no title)':
            why.append('no take home')
        if why:
            flags.append((i, r['title'], why))
    return means, flags, n


def report(means, flags, n):
    rows = [('items/frame', means['items'], '<=', MAX_ITEMS_PER_FRAME),
            ('figures/frame', means['figs'], '>=', MIN_FIGS_PER_FRAME),
            ('figure height', means['height'], '>=', MIN_FIG_HEIGHT_FRAC),
            ('take-home share', means['take'], '>=', MIN_TAKEHOME_SHARE),
            ('bold/frame', means['bold'], '>=', MIN_BOLD_PER_FRAME)]
    lines = []
    for name, v, op, thr in rows:
        if v is None:
            lines.append(f'{name:<16}n/a  (no figure with a parsable size)')
            continue
        ok = v <= thr if op == '<=' else v >= thr
        lines.append(f'{name:<16}{v:.2f}  {"ok" if ok else "FAIL"} ({op} {thr})')
    lines.append(f'{len(flags)} of {n} frames flagged')
    for i, title, why in flags[:MAX_FLAG_LINES]:
        lines.append(f'  #{i} {title[:45]}: {", ".join(why)}')
    if len(flags) > MAX_FLAG_LINES:
        lines.append(f'  ... and {len(flags) - MAX_FLAG_LINES} more')
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('deck')
    ap.add_argument('--body-until', default=None,
                    help='regex marking the end of the main body (default: Technical slides / appendix)')
    a = ap.parse_args()
    means, flags, n = lint(a.deck, a.body_until)
    if means is None:
        print('no frames found in the body')
    else:
        print('\n'.join(report(means, flags, n)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
