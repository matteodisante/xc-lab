import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
import pytest

pymupdf = pytest.importorskip("pymupdf")
from pdf_notes import extract, to_markdown  # noqa: E402


def _make(tmp_path):
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 100), "Intro", fontsize=20)
    p1.insert_text((72, 150), "Alpha beta gamma delta", fontsize=12)
    p2 = doc.new_page()
    p2.insert_text((72, 100), "Results", fontsize=20)
    p2.insert_text((72, 150), "Epsilon zeta eta theta", fontsize=12)
    p1, p2 = doc[0], doc[1]  # new_page() invalidates earlier page objects
    h = p1.add_highlight_annot(p1.search_for("beta gamma")[0])
    h.set_info(content="what is gamma?")
    h.update()
    p2.add_underline_annot(p2.search_for("zeta eta")[0])
    doc.set_toc([[1, "Intro", 1, {"kind": 1, "to": pymupdf.Point(72, 80), "page": 0}],
                 [1, "Results", 2, {"kind": 1, "to": pymupdf.Point(72, 80), "page": 1}]])
    f = tmp_path / "t.pdf"
    doc.save(f)
    return f


def test_extract_text_section_and_note(tmp_path):
    n = extract(_make(tmp_path))
    assert [(x["page"], x["section"], x["kind"], x["text"]) for x in n] == [
        (1, "Intro", "Highlight", "beta gamma"), (2, "Results", "Underline", "zeta eta")]
    assert n[0]["note"] == "what is gamma?"


def test_markdown_and_empty(tmp_path):
    md = to_markdown(extract(_make(tmp_path)))
    assert '"beta gamma"' in md and "note: what is gamma?" in md
    assert to_markdown([]) == "No annotations found.\n"
