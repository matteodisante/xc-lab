"""List the annotations (highlights, underlines, notes) of a PDF, with the section each one sits in.

Run before recompiling the report: the compile overwrites the PDF and the annotations go.
    uv run --with pymupdf python common/pdf_notes.py report.pdf [-o notes.md]
"""
import argparse
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
import pymupdf  # noqa: E402

TEXT_KINDS = {"Highlight", "Underline", "StrikeOut", "Squiggly"}
DRAW_KINDS = {"Ink", "Square", "Circle", "Line"}
KEEP = TEXT_KINDS | DRAW_KINDS | {"Text", "FreeText"}


def _section_at(toc, page, y):
    """Last outline entry that starts before (page, y); toc rows are [level, title, page, dest]."""
    best = None
    for lvl, title, pg, dest in toc:
        ey = dest["to"].y if isinstance(dest, dict) and "to" in dest else 0
        if (pg, ey) <= (page, y):
            best = title
    return best or "(before first section)"


def extract(pdf):
    doc = pymupdf.open(pdf)
    toc = doc.get_toc(simple=False)
    out = []
    for p in doc:
        for a in p.annots() or []:
            kind = a.type[1]
            if kind not in KEEP:
                continue
            text = ""
            if kind in TEXT_KINDS:
                v = a.vertices
                rects = [pymupdf.Quad(v[i:i + 4]).rect for i in range(0, len(v), 4)]
                words = p.get_text("words")  # (x0, y0, x1, y1, word, ...), reading order
                text = " ".join(w[4] for w in words
                                if any(r.contains(pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
                                       for r in rects))
            out.append(dict(page=p.number + 1, section=_section_at(toc, p.number + 1, a.rect.y0),
                            kind=kind, text=text, note=(a.info.get("content") or "").strip(),
                            y=a.rect.y0))
    out.sort(key=lambda r: (r["page"], r["y"]))
    return out


def to_markdown(notes):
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
        if n["kind"] in DRAW_KINDS:
            lines.append("  (drawing: no text, look at the page)")
    return "\n".join(lines) + "\n"


def archive(pdf):
    """Save the annotations of `pdf` to <pdf dir>/out/annotations_<name>_<time>.md, only if there are any.

    A new file each time, so a list not yet applied is never overwritten. Returns the path or None.
    """
    import datetime
    import os
    notes = extract(pdf)
    if not notes:
        return None
    d = os.path.join(os.path.dirname(os.path.abspath(pdf)), "out")
    os.makedirs(d, exist_ok=True)
    name = os.path.splitext(os.path.basename(pdf))[0]
    dest = os.path.join(d, f"annotations_{name}_{datetime.datetime.now():%Y%m%d-%H%M%S}.md")
    with open(dest, "w", encoding="utf-8") as f:
        f.write(to_markdown(notes))
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("-o", "--out")
    ap.add_argument("--archive", action="store_true", help="save to out/annotations_*.md if any, print the path")
    a = ap.parse_args()
    if a.archive:
        print(archive(a.pdf) or "", end="")
        raise SystemExit(0)
    md = to_markdown(extract(a.pdf))
    if a.out:
        with open(a.out, "w") as f:
            f.write(md)
    print(md, end="")
