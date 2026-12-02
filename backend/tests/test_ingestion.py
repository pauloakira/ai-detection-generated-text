import pytest

from app.infrastructure.ingestion import DocumentExtractor, UnsupportedFormat
from tests.doc_factory import make_docx, make_markdown, make_pdf, make_txt

EXPECTED = ["Introduction", "Methods", "Results"]


@pytest.mark.parametrize(
    ("name", "build"),
    [("t.pdf", make_pdf), ("t.docx", make_docx), ("t.md", make_markdown), ("t.txt", make_txt)],
)
def test_every_format_yields_three_prose_chapters(name: str, build) -> None:
    doc = DocumentExtractor().extract(build(), name)
    titles = [c.title.lower() for c in doc.chapters]
    assert len(doc.chapters) == 3, titles
    for want, got in zip(EXPECTED, titles, strict=True):
        assert want.lower() in got
    body = doc.text
    # Non-prose is gone.
    assert "Smith, J." not in body  # references
    assert "Submitted for the degree" not in body  # front matter / title page
    assert "Figure 1" not in body  # captions
    assert "quot" not in body.lower()  # block quotes
    # Chapter spans cover the paragraphs and exclude the heading line.
    for ch, want in zip(doc.chapters, EXPECTED, strict=True):
        span = body[ch.start:ch.end]
        assert span.startswith(f"{want} paragraph 1.")
        assert span.rstrip().endswith("actually done.")
    dropped = dict(doc.dropped)
    assert dropped.get("reference", 0) > 0


def test_pdf_strips_running_header_page_numbers_and_equations() -> None:
    doc = DocumentExtractor().extract(make_pdf(), "thesis.pdf")
    assert "Running Header" not in doc.text
    assert "x = a + b" not in doc.text
    assert "\n7\n" not in doc.text


def test_docx_drops_tables_quotes_and_acknowledgements() -> None:
    doc = DocumentExtractor().extract(make_docx(), "thesis.docx")
    dropped = dict(doc.dropped)
    assert dropped.get("table", 0) > 0
    assert dropped.get("quote", 0) > 0
    assert "I thank my supervisor" not in doc.text


def test_markdown_inline_markup_and_front_matter() -> None:
    md = b"---\ntitle: x\n---\n# One\n\nSee [the docs](http://x) and **bold** $x^2$ text.\n"
    doc = DocumentExtractor().extract(md, "a.md")
    assert doc.text.endswith("See the docs and bold text.")
    assert "title: x" not in doc.text


def test_document_without_headings_is_one_chapter() -> None:
    doc = DocumentExtractor().extract(b"Just one paragraph of plain prose here.", "a.txt")
    assert [c.title for c in doc.chapters] == ["Document"]
    assert doc.text == "Just one paragraph of plain prose here."


def test_offsets_map_back_to_extracted_text() -> None:
    raw = "A\u00a0\u00a0b\u200bc."
    doc = DocumentExtractor().extract(raw.encode(), "a.txt")
    assert doc.text == "A bc."
    assert raw[doc.to_source(doc.text.index("b"))] == "b"
    assert raw[doc.to_source(doc.text.index("c"))] == "c"
    assert doc.to_source(len(doc.text)) == len(raw)


def test_unsupported_and_corrupt_files_raise_clean_errors() -> None:
    with pytest.raises(UnsupportedFormat):
        DocumentExtractor().extract(b"x", "a.exe")
    with pytest.raises(UnsupportedFormat):
        DocumentExtractor().extract(b"not a pdf", "a.pdf")
