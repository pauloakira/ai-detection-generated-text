"""Builders for multi-chapter test documents in every supported format."""

from __future__ import annotations

import io

NL = {"new_x": "LMARGIN", "new_y": "NEXT"}

LOREM = (
    "The committee examined the archive over three winters, and its notes are uneven. "
    "Some entries run for pages; others stop mid-sentence, as if the writer was called "
    "away. We kept those fragments because they show how the work was actually done. "
)


SENTENCES = [
    "Ledger {k} was water-damaged in the flood of {y}, so its last pages are guesswork.",
    "Clerk number {k} wrote in a cramped hand and abbreviated almost every surname.",
    "By {y} the society had moved its papers twice, losing at least {k} boxes.",
    "We compared {k} letters against the minute book and found {y} small mismatches.",
    "The index card for item {k} points to a shelf that no longer exists after {y}.",
]


def chapter_paragraphs(seed: str, n: int = 3, repeat: int = 4) -> list[str]:
    out = []
    for i in range(n):
        body = " ".join(
            SENTENCES[(i + j) % len(SENTENCES)].format(k=len(seed) * 7 + i * 13 + j, y=1890 + j)
            for j in range(repeat * 3)
        )
        out.append(f"{seed} paragraph {i + 1}. {body} " + LOREM)
    return out


CHAPTERS = [
    ("1 Introduction", chapter_paragraphs("Introduction")),
    ("2 Methods", chapter_paragraphs("Methods")),
    ("3 Results", chapter_paragraphs("Results")),
]


def make_pdf(chapters=CHAPTERS, title: str = "A Thesis About Archives") -> bytes:
    from fpdf import FPDF

    class PDF(FPDF):
        def header(self) -> None:
            self.set_font("Helvetica", size=9)
            self.cell(0, 8, "Running Header - A Thesis About Archives", align="C")
            self.ln(10)

        def footer(self) -> None:
            self.set_y(-12)
            self.set_font("Helvetica", size=9)
            self.cell(0, 8, str(self.page_no()), align="C")

    pdf = PDF(format="A4")
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.multi_cell(0, 10, title, **NL)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, "Submitted for the degree of Doctor of Philosophy. December 2026.", **NL)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.multi_cell(0, 8, "Contents", **NL)
    pdf.set_font("Helvetica", size=11)
    for t, _ in chapters:
        pdf.multi_cell(0, 6, f"{t} .......................... 3", **NL)
    for t, paras in chapters:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 9, t, **NL)
        pdf.ln(3)
        pdf.set_font("Helvetica", size=11)
        for i, p in enumerate(paras):
            pdf.multi_cell(0, 6, p, **NL)
            pdf.ln(4)
            if i == 0:
                pdf.multi_cell(0, 6, "Figure 1.2: A caption describing the chart above.", **NL)
                pdf.ln(4)
                pdf.set_x(40)
                pdf.multi_cell(130, 6, "x = a + b * c / d", **NL)
                pdf.ln(4)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 9, "References", **NL)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, "Smith, J. (2020). Archives and their keepers. OUP.", **NL)
    return bytes(pdf.output())


def make_docx(chapters=CHAPTERS, title: str = "A Thesis About Archives") -> bytes:
    import docx

    d = docx.Document()
    d.add_heading(title, level=0)
    d.add_paragraph("Submitted for the degree of Doctor of Philosophy.")
    d.add_heading("Acknowledgements", level=1)
    d.add_paragraph("I thank my supervisor and my family for their patience.")
    for t, paras in chapters:
        d.add_heading(t, level=1)
        for i, p in enumerate(paras):
            d.add_paragraph(p)
            if i == 0:
                d.add_paragraph("A long quotation from a famous source.", style="Quote")
                d.add_paragraph("Figure 1: A chart.", style="Caption")
                table = d.add_table(rows=2, cols=2)
                table.cell(0, 0).text = "12.5"
                table.cell(1, 1).text = "13.0"
    d.add_heading("References", level=1)
    d.add_paragraph("Smith, J. (2020). Archives and their keepers.")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def make_markdown(chapters=CHAPTERS) -> bytes:
    out = ["---", "title: test", "---", ""]
    for t, paras in chapters:
        out += [f"# {t}", ""]
        for p in paras:
            out += [p, ""]
        out += ["> A quoted line.", "", "$$", "y = mx + b", "$$", ""]
    out += ["# References", "", "Smith, J. (2020)."]
    return "\n".join(out).encode()


def make_txt(chapters=CHAPTERS) -> bytes:
    out = []
    for t, paras in chapters:
        out += [t.upper(), ""]
        for p in paras:
            out += [p, ""]
    out += ["REFERENCES", "", "Smith, J. (2020). A book."]
    return "\n".join(out).encode()
