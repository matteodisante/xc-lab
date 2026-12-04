"""Keep Matteo's annotations of a report PDF alive across recompiles, and list them.

Around every latexmk run (see pdflatex_keep_notes.sh):
  --sync     before the compile: read the annotations of the PDF, remember the highlights in
             out/highlights_<name>.json, and write the NEW ones to out/annotations_<name>_<time>.md
  --restore  after the compile: put the remembered highlights back, found again by their text
By hand:
  --clear    forget the remembered highlights (after they have been applied to the .tex)
  (no flag)  print the annotations of the PDF; -o FILE also writes them
    uv run --with pymupdf python common/pdf_notes.py report.pdf [--sync|--restore|--clear|-o notes.md]
"""
import argparse
import datetime
import json
import os
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
import pymupdf  # noqa: E402

MARKUP = {"Highlight": "add_highlight_annot", "Underline": "add_underline_annot",
          "StrikeOut": "add_strikeout_annot", "Squiggly": "add_squiggly_annot"}
DRAW_KINDS = {"Ink", "Square", "Circle", "Line"}
KEEP = set(MARKUP) | DRAW_KINDS | {"Text", "FreeText"}
CONTEXT = 3  # words before a highlight, to tell apart repeated phrases


def _section_at(toc, page, y):
    """Last outline entry that starts before (page, y); toc rows are [level, title, page, dest]."""
    best = None
    for _lvl, title, pg, dest in toc:
        ey = dest["to"].y if isinstance(dest, dict) and "to" in dest else 0
        if (pg, ey) <= (page, y):
            best = title
    return best or "(before first section)"


def extract(pdf):
    """All annotations of the PDF, in reading order; markup ones carry words, context and colour."""
    doc = pymupdf.open(pdf)
    toc = doc.get_toc(simple=False)
    out = []
    for p in doc:
        words = p.get_text("words")  # (x0, y0, x1, y1, word, ...) in the order TeX wrote them
        for a in p.annots() or []:
            kind = a.type[1]
            if kind not in KEEP:
                continue
            item = {"page": p.number + 1, "section": _section_at(toc, p.number + 1, a.rect.y0),
                    "kind": kind, "text": "", "words": [], "context": [],
                    "note": (a.info.get("content") or "").strip(), "y": a.rect.y0,
                    "color": a.colors.get("stroke")}
            if kind in MARKUP:
                v = a.vertices
                rects = [pymupdf.Quad(v[i:i + 4]).rect for i in range(0, len(v), 4)]
                idx = [k for k, w in enumerate(words)
                       if any(r.contains(pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
                              for r in rects)]
                if idx:
                    item["words"] = [words[k][4] for k in idx]
                    item["context"] = [words[k][4] for k in range(max(0, idx[0] - CONTEXT), idx[0])]
                    item["text"] = " ".join(item["words"])
            out.append(item)
    out.sort(key=lambda r: (r["page"], r["y"]))
    return out


def to_markdown(notes):
    """The list Claude reads: page, section, kind, highlighted text, Matteo's note."""
    if not notes:
        return "No annotations found.\n"
    lines = []
    for n in notes:
        head = f"- p.{n['page']}, {n['section']} [{n['kind']}]"
        if n["text"]:
            head += f': "{n["text"]}"'
        lines.append(head)
        if n["note"]:
            lines.append(f"  note: {n['note']}")
        if n["kind"] in DRAW_KINDS | {"Text", "FreeText"}:
            lines.append("  (not restored after a compile; for a drawing look at the page)")
    return "\n".join(lines) + "\n"


# ---- state kept across compiles -------------------------------------------------------------

def _paths(pdf):
    d = os.path.join(os.path.dirname(os.path.abspath(pdf)), "out")
    name = os.path.splitext(os.path.basename(pdf))[0]
    return d, name, os.path.join(d, f"highlights_{name}.json")


def _sig(pdf):
    s = os.stat(pdf)
    return [s.st_size, s.st_mtime_ns]


def _load(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"sig": None, "items": []}


def _save(path, state):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f)


def _key(n):
    return (n["kind"], tuple(n["words"]), n["note"])


def sync(pdf):
    """Before a compile. Returns the path of the new list, or None.

    If the PDF is exactly the file we wrote last (restore), the remembered highlights stand.
    Otherwise the PDF is the truth: Matteo changed it, so what it holds replaces the memory.
    """
    d, name, jpath = _paths(pdf)
    state = _load(jpath)
    if state["sig"] == _sig(pdf):
        return None
    notes = extract(pdf)
    known = {_key(i) for i in state["items"]}
    new = [n for n in notes if n["kind"] not in MARKUP or _key(n) not in known]
    _save(jpath, {"sig": None, "items": [n for n in notes if n["kind"] in MARKUP]})
    if not new:
        return None
    dest = os.path.join(d, f"annotations_{name}_{datetime.datetime.now():%Y%m%d-%H%M%S}.md")
    with open(dest, "w", encoding="utf-8") as f:
        f.write(to_markdown(new))
    return dest


def _find(pages_words, item):
    """(page index, first word index) of the best match of the item's words, or None."""
    n, ws = len(item["words"]), item["words"]
    best = None
    for pi, words in pages_words.items():
        toks = [w[4] for w in words]
        for i in range(len(toks) - n + 1):
            if toks[i:i + n] != ws:
                continue
            before = toks[max(0, i - CONTEXT):i]
            ctx = sum(a == b for a, b in zip(reversed(before), reversed(item["context"])))
            score = (ctx, -abs(pi + 1 - item["page"]))
            if best is None or score > best[0]:
                best = (score, pi, i)
    return best and (best[1], best[2])


def restore(pdf):
    """After a compile: re-draw the remembered highlights on the new PDF. Returns how many were lost."""
    _, _, jpath = _paths(pdf)
    state = _load(jpath)
    if not state["items"]:
        return 0
    doc = pymupdf.open(pdf)
    pages_words = {p.number: p.get_text("words") for p in doc}
    kept = []
    for item in state["items"]:
        hit = item["words"] and _find(pages_words, item)
        if not hit:
            continue
        pi, i = hit
        ws = pages_words[pi][i:i + len(item["words"])]
        lines = {}  # one rectangle per text line
        for w in ws:
            lines.setdefault((w[5], w[6]), []).append(pymupdf.Rect(w[:4]))  # (block, line)
        rects = []
        for rs in lines.values():
            r = rs[0]
            for x in rs[1:]:
                r |= x
            rects.append(r)
        page = doc[pi]  # keep a reference: the annotation dies with its page object
        a = getattr(page, MARKUP[item["kind"]])(quads=rects)
        if item["color"]:
            a.set_colors(stroke=item["color"])
        if item["note"]:
            a.set_info(content=item["note"])
        a.update()
        kept.append(item)
    tmp = pdf + ".tmp"
    doc.save(tmp)
    doc.close()
    os.replace(tmp, pdf)
    _save(jpath, {"sig": _sig(pdf), "items": kept})
    return len(state["items"]) - len(kept)


def clear(pdf):
    """Forget the remembered highlights, keeping the file signature so the next compile drops them."""
    _, _, jpath = _paths(pdf)
    state = _load(jpath)
    state["items"] = []
    _save(jpath, state)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("-o", "--out")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--sync", action="store_true")
    g.add_argument("--restore", action="store_true")
    g.add_argument("--clear", action="store_true")
    a = ap.parse_args()
    if a.sync:
        print(sync(a.pdf) or "", end="")
    elif a.restore:
        lost = restore(a.pdf)
        print(f"{lost} highlight(s) not found again" if lost else "", end="")
    elif a.clear:
        clear(a.pdf)
    else:
        md = to_markdown(extract(a.pdf))
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(md)
        print(md, end="")
