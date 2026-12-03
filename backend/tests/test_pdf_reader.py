"""PDF faults seen on a maths-heavy LaTeX thesis, rebuilt as small synthetic documents."""

from fpdf import FPDF

from app.infrastructure.ingestion import DocumentExtractor
from app.infrastructure.ingestion import pdf_reader as pr
from app.infrastructure.ingestion.blocks import heading_level
from app.infrastructure.ingestion.pdf_reader import Line, read_pdf_blocks

PROSE = ("The method extends the earlier work to general meshes and keeps the same local "
         "operators throughout. We describe each part in turn and compare the results with "
         "published values from several independent groups working on the same problem. ")
NL = {"new_x": "LMARGIN", "new_y": "NEXT"}


def line(text, kinds, x=57.0, y=500.0, size=12.0, page=0):
    ln = Line(page, x, y, text=text, size=size)
    ln.chars.update(kinds)
    ln.sizes[size] = sum(kinds.values())
    return ln


def thesis(outline: bool) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)

    def head(text, size=18, level=0):
        pdf.set_font("Helvetica", "B", size)
        if outline and level is not None:
            pdf.start_section(text, level=level, strict=False)
        pdf.multi_cell(0, 10, text, **NL)
        pdf.set_font("Helvetica", size=11)

    def body(text):
        pdf.multi_cell(0, 6, text, **NL)

    pdf.add_page()
    head("Contents", level=None)
    pdf.set_font("Helvetica", "B", 11)
    body("1 Introduction 1")
    body("2 Conclusions and future work 187")
    pdf.set_font("Helvetica", size=11)
    pdf.add_page()
    head("List of Symbols")
    body("A Area of the beam cross section")
    for title in ("Introduction", "Conclusions and future work"):
        pdf.add_page()
        head(title)
        body(PROSE * 3)
        body("2. Zero-mean condition: The operator must also satisfy a consistency condition")
        body("3. Green's second identity:")
        body("E E BE")
        body(PROSE * 3)
    pdf.add_page()
    head("Bibliography")
    body("Smith, J. (2020). A paper.")
    return bytes(pdf.output())


def test_outline_gives_exactly_the_real_chapters() -> None:
    doc = DocumentExtractor().extract(thesis(outline=True), "t.pdf")
    assert [c.title for c in doc.chapters] == ["Introduction", "Conclusions and future work"]
    for leaked in ("187", "Area of the beam", "Smith, J."):
        assert leaked not in doc.text


def test_without_outline_contents_and_maths_items_are_not_chapters() -> None:
    doc = DocumentExtractor().extract(thesis(outline=False), "t.pdf")
    titles = [c.title for c in doc.chapters]
    assert "Introduction" in titles
    assert not any(t.endswith("187") or t.startswith(("2.", "3.", "E E")) for t in titles)
    assert "Area of the beam" not in doc.text


def test_printed_label_is_joined_to_the_outline_title() -> None:
    pdf = FPDF()
    for n, title in ((1, "Introduction"), (2, "Theory of everything")):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 20)
        pdf.start_section(title)
        pdf.multi_cell(0, 10, f"Chapter {n}", **NL)
        pdf.multi_cell(0, 10, title, **NL)
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 6, PROSE * 4, **NL)
    doc = DocumentExtractor().extract(bytes(pdf.output()), "t.pdf")
    assert [c.title for c in doc.chapters] == [
        "Chapter 1: Introduction", "Chapter 2: Theory of everything"]


def test_numbered_items_formulas_and_contents_lines_are_not_headings() -> None:
    for s in ("11 Conclusions and future work 187", "3. Green's second identity:", "E E BE",
              "E E", "2. Zero-mean condition: The operator must also satisfy a consistency "
              "condition here", "1. Tu\u201c u|B\u03a9 if uP W"):
        assert heading_level(s) != 1, s
    for s in ("1 Introduction", "2. Methods and Data", "Chapter 3", "REFERENCES"):
        assert heading_level(s) == 1, s


def test_maths_is_recognised_by_font_not_by_character() -> None:
    assert pr._MATH_FONT.search("TeX-matha12") and pr._MATH_FONT.search("CMMI12")
    assert not pr._MATH_FONT.search("SFRM1200") and not pr._MATH_FONT.search("Helvetica")
    assert pr._is_equation(line("V E h,k \u201c v P H 1", {"math": 12}))
    assert not pr._is_equation(line("Let \u03a9 be a domain", {"text": 12, "math": 1}))
    assert "v\u201cpEq".translate(pr._MATHABX) == "v=(E)"


def test_computer_modern_is_body_text_when_the_document_uses_it_as_body() -> None:
    cm = [line("A paper set in Computer Modern", {"cmr": 26})]
    pr._reclassify_cmr(cm)
    assert cm[0].share("math") == 0
    mixed = [line("body", {"text": 100}), line("12", {"cmr": 2})]
    pr._reclassify_cmr(mixed)
    assert mixed[1].share("math") == 1


def test_first_line_indents_and_lists_are_body_text_not_quotes() -> None:
    margins = {0: 57.0}
    full = "x" * 88
    assert not pr._is_block_quote([line("Indented first line only", {"text": 20}, x=74)],
                                  margins, 90)
    assert not pr._is_block_quote([line("1. Item", {"text": 6}, x=74)] * 4, margins, 90)
    assert not pr._is_block_quote([line(full, {"text": 88}, x=74)] * 4, margins, 90)
    assert pr._is_block_quote([line("x" * 70, {"text": 70}, x=90)] * 4, margins, 90)


def test_paragraph_indents_survive_extraction() -> None:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for _ in range(5):
        pdf.set_x(18)
        pdf.cell(0, 6, "This paragraph starts with an indented first line of text,", **NL)
        for _ in range(3):
            pdf.cell(0, 6, "and goes on over several more full lines set at the margin.", **NL)
    blocks = read_pdf_blocks(bytes(pdf.output()))
    assert {b.kind for b in blocks} == {"paragraph"}
    assert sum(b.text.count("indented first line") for b in blocks) == 5
