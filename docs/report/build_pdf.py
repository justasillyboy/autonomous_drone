"""Render the versioned report source to a portable, paginated PDF.

uv run --with reportlab --with markdown-it-py python docs/report/build_pdf.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from markdown_it import MarkdownIt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

SOURCE = Path(__file__).with_name("report.md")
INK = colors.HexColor("#17324d")
TEAL = colors.HexColor("#127c83")
WIDTH = A4[0] - 36 * mm


def build(source: Path, output: Path) -> None:
    md = MarkdownIt("commonmark").enable("table")
    tokens = md.parse(source.read_text())
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "ReportBody",
            fontName="Helvetica",
            fontSize=9.5,
            leading=14,
            spaceAfter=8,
            textColor=INK,
            alignment=TA_LEFT,
        )
    )
    styles.add(
        ParagraphStyle(
            "ReportCell", parent=styles["ReportBody"], fontSize=8.2, leading=11, spaceAfter=0
        )
    )
    for name, size, lead in (("Heading1", 22, 28), ("Heading2", 15, 20), ("Heading3", 11, 15)):
        styles[name].fontName = "Helvetica-Bold"
        styles[name].fontSize, styles[name].leading = size, lead
        styles[name].textColor = TEAL if name == "Heading3" else INK
        styles[name].spaceAfter = 10
        styles[name].keepWithNext = True

    def para(token, style="ReportBody"):
        html = md.renderer.renderInline(token.children or [], md.options, {})
        html = html.replace("<code>", '<font name="Courier" size="8">').replace(
            "</code>", "</font>"
        )
        return Paragraph(html, styles[style])

    story = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.type == "hr":
            story.append(PageBreak())
        elif t.type == "heading_open":
            story.append(para(tokens[i + 1], f"Heading{t.tag[1:]}"))
            i += 2
        elif t.type in ("bullet_list_open", "ordered_list_open"):
            end = "bullet_list_close" if t.type == "bullet_list_open" else "ordered_list_close"
            items = []
            i += 1
            while tokens[i].type != end:
                if tokens[i].type == "inline":
                    items.append(ListItem(para(tokens[i]), leftIndent=0))
                i += 1
            story.append(
                ListFlowable(
                    items,
                    bulletType="bullet" if end.startswith("bullet") else "1",
                    leftIndent=13,
                    bulletFontSize=7,
                    spaceAfter=8,
                )
            )
        elif t.type == "table_open":
            rows, row = [], []
            i += 1
            while tokens[i].type != "table_close":
                if tokens[i].type == "tr_open":
                    row = []
                elif tokens[i].type == "inline":
                    row.append(para(tokens[i], "ReportCell"))
                elif tokens[i].type == "tr_close":
                    rows.append(row)
                i += 1
            n = len(rows[0])
            ratios = {2: [0.5, 0.5], 3: [0.22, 0.34, 0.44], 5: [0.28, 0.22, 0.22, 0.14, 0.14]}.get(
                n, [1 / n] * n
            )
            table = Table(rows, colWidths=[WIDTH * r for r in ratios], repeatRows=1, hAlign="LEFT")
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3eef3")),
                        (
                            "ROWBACKGROUNDS",
                            (0, 1),
                            (-1, -1),
                            [colors.white, colors.HexColor("#f5f8fa")],
                        ),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 7),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                        ("LINEBELOW", (0, 0), (-1, 0), 0.6, TEAL),
                    ]
                )
            )
            story.extend([table, Spacer(1, 10)])
        elif t.type == "paragraph_open":
            story.append(para(tokens[i + 1]))
            i += 2
        i += 1

    def page(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(TEAL)
        canvas.setLineWidth(0.7)
        canvas.line(18 * mm, A4[1] - 16 * mm, A4[0] - 18 * mm, A4[1] - 16 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(INK)
        canvas.drawString(
            18 * mm, 12 * mm, "AUTONOMOUS FIRE-FIGHTING UAV | Interim report | 27 Oct 2026"
        )
        canvas.drawRightString(A4[0] - 18 * mm, 12 * mm, str(doc.page))
        canvas.restoreState()

    output.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(
        str(output),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=23 * mm,
        bottomMargin=23 * mm,
        title="Autonomous Fire-Fighting UAV: implementation and validation",
        author="Do Minh Hien",
    ).build(story, onFirstPage=page, onLaterPages=page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=Path("output/pdf/uav-technical-report.pdf"))
    args = parser.parse_args()
    build(args.source, args.out)
    print(args.out)
