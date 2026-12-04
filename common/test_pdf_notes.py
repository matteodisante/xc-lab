import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
import pytest

pymupdf = pytest.importorskip("pymupdf")
import pdf_notes  # noqa: E402
from pdf_notes import extract, to_markdown  # noqa: E402

BODY = ["Alpha beta gamma delta", "Epsilon zeta eta theta", "Beta gamma again later"]


def _make(path, lines=BODY, shift=0, annotate=True):
    """Two pages: 'Intro' with lines[0] and lines[2] (second at +shift), 'Results' with lines[1]."""
    doc = pymupdf.open()
    doc.new_page()
    doc.new_page()
    p1, p2 = doc[0], doc[1]  # new_page() invalidates page objects taken before it
    p1.insert_text((72, 100), "Intro", fontsize=20)
    p1.insert_text((72, 150 + shift), lines[0], fontsize=12)
    p1.insert_text((72, 200 + shift), lines[2], fontsize=12)
    p2.insert_text((72, 100), "Results", fontsize=20)
    p2.insert_text((72, 150), lines[1], fontsize=12)
    if annotate:
        h = p1.add_highlight_annot(p1.search_for("gamma delta")[0])
        h.set_info(content="what is gamma?")
        h.update()
        p2.add_underline_annot(p2.search_for("zeta eta")[0])
    doc.set_toc([[1, "Intro", 1, {"kind": 1, "to": pymupdf.Point(72, 80), "page": 0}],
                 [1, "Results", 2, {"kind": 1, "to": pymupdf.Point(72, 80), "page": 1}]])
    doc.save(path)
    return path


def test_extract_text_section_and_note(tmp_path):
    n = extract(_make(tmp_path / "t.pdf"))
    assert [(x["page"], x["section"], x["kind"], x["text"]) for x in n] == [
        (1, "Intro", "Highlight", "gamma delta"), (2, "Results", "Underline", "zeta eta")]
    assert n[0]["note"] == "what is gamma?"


def test_markdown_and_empty(tmp_path):
    md = to_markdown(extract(_make(tmp_path / "t.pdf")))
    assert '"gamma delta"' in md and "note: what is gamma?" in md
    assert to_markdown([]) == "No annotations found.\n"


def test_recompile_restores_highlights_and_lists_new_ones_once(tmp_path):
    pdf = str(tmp_path / "rep.pdf")
    _make(pdf)
    md = pdf_notes.sync(pdf)                      # before compile 1: two new annotations
    assert md and "gamma delta" in open(md).read()
    _make(pdf, shift=30, annotate=False)          # "compile": same text, page 1 laid out differently
    assert pdf_notes.restore(pdf) == 0
    n = extract(pdf)
    assert [(x["kind"], x["text"], x["note"]) for x in n] == [
        ("Highlight", "gamma delta", "what is gamma?"), ("Underline", "zeta eta", "")]
    assert pdf_notes.sync(pdf) is None            # compile 2 right after: nothing new, memory stands
    _make(pdf, shift=60, annotate=False)
    assert pdf_notes.restore(pdf) == 0 and len(extract(pdf)) == 2


def test_edited_text_drops_only_that_highlight(tmp_path):
    pdf = str(tmp_path / "rep.pdf")
    _make(pdf)
    pdf_notes.sync(pdf)
    _make(pdf, lines=["Alpha beta CHANGED", BODY[1], BODY[2]], annotate=False)
    assert pdf_notes.restore(pdf) == 1
    assert [x["text"] for x in extract(pdf)] == ["zeta eta"]


def test_repeated_phrase_keeps_its_place_and_clear_forgets(tmp_path):
    pdf = str(tmp_path / "rep.pdf")
    doc = _make(pdf, annotate=False)
    d = pymupdf.open(pdf)
    r = d[0].search_for("gamma")[1]               # the 'gamma' of the second line, not the first
    d[0].add_highlight_annot(r)
    d.saveIncr()
    d.close()
    pdf_notes.sync(pdf)
    _make(pdf, annotate=False)
    pdf_notes.restore(pdf)
    got = extract(pdf)[0]
    assert got["text"] == "gamma" and got["context"][-1] == "Beta"   # second line: preceded by 'Beta'
    pdf_notes.clear(pdf)
    _make(pdf, annotate=False)
    pdf_notes.restore(pdf)
    assert extract(pdf) == []
