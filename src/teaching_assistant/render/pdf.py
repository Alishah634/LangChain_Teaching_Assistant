"""Render Markdown to a labelled, bookmarked PDF.

ReportLab is used rather than a HTML-to-PDF engine because it is pure Python:
the daemon has to run unattended on a home server, and a toolchain that needs
system libraries (cairo, pango, LaTeX) is a toolchain that eventually breaks
there. The trade-off is that we support a deliberate subset of Markdown -
headings, paragraphs, bullet and numbered lists, fenced code, blockquotes,
pipe tables, rules, and inline bold/italic/code - which is all the generated
material uses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)

INK = colors.HexColor("#1a1a1a")
MUTED = colors.HexColor("#6b7280")
ACCENT = colors.HexColor("#1d4ed8")
RULE = colors.HexColor("#d1d5db")
CODE_BG = colors.HexColor("#f4f4f5")
QUOTE_BAR = colors.HexColor("#9ca3af")


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    body = ParagraphStyle(
        "Body", parent=base["BodyText"], fontName="Helvetica", fontSize=10.2, leading=15.2,
        textColor=INK, spaceBefore=0, spaceAfter=7, alignment=TA_LEFT,
    )
    return {
        "body": body,
        "h1": ParagraphStyle("H1", parent=body, fontName="Helvetica-Bold", fontSize=19, leading=24,
                             spaceBefore=16, spaceAfter=9, textColor=INK),
        "h2": ParagraphStyle("H2", parent=body, fontName="Helvetica-Bold", fontSize=14.5, leading=19,
                             spaceBefore=15, spaceAfter=7, textColor=INK),
        "h3": ParagraphStyle("H3", parent=body, fontName="Helvetica-Bold", fontSize=11.8, leading=16,
                             spaceBefore=12, spaceAfter=5, textColor=INK),
        "h4": ParagraphStyle("H4", parent=body, fontName="Helvetica-BoldOblique", fontSize=10.4, leading=14,
                             spaceBefore=10, spaceAfter=4, textColor=MUTED),
        "bullet": ParagraphStyle("Bullet", parent=body, spaceAfter=3.5, leading=14.4),
        "code": ParagraphStyle("Code", parent=base["Code"], fontName="Courier", fontSize=8.4, leading=11.4,
                               textColor=INK, backColor=CODE_BG, borderPadding=6,
                               leftIndent=4, spaceBefore=5, spaceAfter=9),
        "quote": ParagraphStyle("Quote", parent=body, leftIndent=12, textColor=MUTED,
                                borderColor=QUOTE_BAR, borderWidth=0, spaceBefore=5, spaceAfter=8),
        "cover_title": ParagraphStyle("CoverTitle", parent=body, fontName="Helvetica-Bold",
                                      fontSize=27, leading=32, spaceAfter=10, textColor=INK),
        "cover_label": ParagraphStyle("CoverLabel", parent=body, fontName="Helvetica-Bold", fontSize=10.5,
                                      leading=14, textColor=ACCENT, spaceAfter=4),
        "cover_meta": ParagraphStyle("CoverMeta", parent=body, fontSize=10, leading=15, textColor=MUTED),
        "tablecell": ParagraphStyle("TableCell", parent=body, fontSize=9, leading=12.4, spaceAfter=0),
    }


# --------------------------------------------------------------------------
# Inline markdown
# --------------------------------------------------------------------------

_CODE_SPAN = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*(.+?)\*\*|__(.+?)__", re.DOTALL)
_ITALIC = re.compile(r"(?<![\w*])\*(?!\s)([^*]+?)(?<!\s)\*(?![\w*])")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)[^)]*\)")


def inline(text: str) -> str:
    """Convert inline Markdown to ReportLab's mini-HTML, escaping everything else."""
    placeholders: list[str] = []

    def stash_code(match: re.Match[str]) -> str:
        placeholders.append(f'<font face="Courier" size="9">{escape(match.group(1))}</font>')
        return f"\x00{len(placeholders) - 1}\x00"

    text = _CODE_SPAN.sub(stash_code, text)
    text = escape(text)
    text = _LINK.sub(lambda m: f'<link href="{m.group(2)}" color="#1d4ed8">{m.group(1)}</link>', text)
    text = _BOLD.sub(lambda m: f"<b>{m.group(1) or m.group(2)}</b>", text)
    text = _ITALIC.sub(lambda m: f"<i>{m.group(1)}</i>", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: placeholders[int(m.group(1))], text)


# --------------------------------------------------------------------------
# Block markdown
# --------------------------------------------------------------------------

_HEADING = re.compile(r"^(#{1,4})\s+(.*)$")
_BULLET = re.compile(r"^\s*[-*+]\s+(.*)$")
_NUMBERED = re.compile(r"^\s*\d+[.)]\s+(.*)$")
_RULE_LINE = re.compile(r"^\s*([-*_])\1{2,}\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")


@dataclass
class Bookmark:
    """A heading recorded so it can become a PDF outline entry."""

    key: str
    text: str
    level: int


@dataclass
class _Build:
    styles: dict[str, ParagraphStyle]
    flow: list = field(default_factory=list)
    bookmarks: list[Bookmark] = field(default_factory=list)
    counter: int = 0


def _heading(build: _Build, level: int, text: str) -> None:
    build.counter += 1
    key = f"h{build.counter}"
    style = build.styles[f"h{min(level, 4)}"]
    para = Paragraph(f'<a name="{key}"/>{inline(text)}', style)
    build.bookmarks.append(Bookmark(key=key, text=re.sub(r"[*`_]", "", text)[:110], level=min(level, 3) - 1))
    build.flow.append(para)
    if level == 1:
        build.flow.append(HRFlowable(width="100%", thickness=0.7, color=RULE, spaceBefore=2, spaceAfter=9))


def _table(build: _Build, rows: list[str]) -> None:
    def cells(line: str) -> list[str]:
        return [c.strip() for c in line.strip().strip("|").split("|")]

    header, *body = [cells(r) for r in rows]
    width = max([len(header)] + [len(r) for r in body]) if body else len(header)
    style = build.styles["tablecell"]
    header_style = ParagraphStyle("TH", parent=style, fontName="Helvetica-Bold")

    data = [[Paragraph(inline(c), header_style) for c in (header + [""] * (width - len(header)))]]
    for row in body:
        data.append([Paragraph(inline(c), style) for c in (row + [""] * (width - len(row)))])

    table = Table(data, hAlign="LEFT", colWidths=[(170 * mm) / width] * width)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), CODE_BG),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, RULE),
                ("GRID", (0, 0), (-1, -1), 0.25, RULE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    build.flow += [Spacer(1, 4), table, Spacer(1, 9)]


def _flush_list(build: _Build, items: list[str], numbered: bool) -> None:
    if not items:
        return
    entries = [ListItem(Paragraph(inline(item), build.styles["bullet"]), leftIndent=14) for item in items]
    build.flow.append(
        ListFlowable(
            entries,
            bulletType="1" if numbered else "bullet",
            start="1" if numbered else None,
            bulletFontSize=8,
            leftIndent=15,
            bulletOffsetY=0.5,
            spaceBefore=2,
            spaceAfter=8,
        )
    )
    items.clear()


def markdown_to_flowables(text: str, styles: dict[str, ParagraphStyle]) -> tuple[list, list[Bookmark]]:
    """Parse a Markdown subset into ReportLab flowables plus outline entries."""
    build = _Build(styles=styles)
    lines = text.replace("\r\n", "\n").split("\n")
    pending: list[str] = []
    pending_numbered = False
    paragraph: list[str] = []
    index = 0

    def flush_paragraph() -> None:
        if paragraph:
            build.flow.append(Paragraph(inline(" ".join(paragraph).strip()), styles["body"]))
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_paragraph()
            _flush_list(build, pending, pending_numbered)
            index += 1
            code: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code.append(lines[index])
                index += 1
            index += 1
            if code:
                # Long lines would run off the page; Preformatted does not wrap.
                wrapped = [c if len(c) <= 96 else c[:93] + "..." for c in code]
                build.flow.append(Preformatted("\n".join(wrapped), styles["code"]))
            continue

        if not stripped:
            flush_paragraph()
            _flush_list(build, pending, pending_numbered)
            index += 1
            continue

        if _RULE_LINE.match(stripped):
            flush_paragraph()
            _flush_list(build, pending, pending_numbered)
            build.flow.append(HRFlowable(width="100%", thickness=0.5, color=RULE, spaceBefore=6, spaceAfter=10))
            index += 1
            continue

        heading = _HEADING.match(stripped)
        if heading:
            flush_paragraph()
            _flush_list(build, pending, pending_numbered)
            _heading(build, len(heading.group(1)), heading.group(2).strip())
            index += 1
            continue

        if "|" in stripped and index + 1 < len(lines) and _TABLE_SEP.match(lines[index + 1]):
            flush_paragraph()
            _flush_list(build, pending, pending_numbered)
            rows = [lines[index]]
            index += 2
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                rows.append(lines[index])
                index += 1
            _table(build, rows)
            continue

        if stripped.startswith(">"):
            flush_paragraph()
            _flush_list(build, pending, pending_numbered)
            build.flow.append(Paragraph(inline(stripped.lstrip("> ").strip()), styles["quote"]))
            index += 1
            continue

        bullet = _BULLET.match(line)
        numbered = _NUMBERED.match(line)
        if bullet or numbered:
            flush_paragraph()
            is_numbered = numbered is not None
            if pending and is_numbered != pending_numbered:
                _flush_list(build, pending, pending_numbered)
            pending_numbered = is_numbered
            pending.append((numbered or bullet).group(1).strip())
            index += 1
            continue

        _flush_list(build, pending, pending_numbered)
        paragraph.append(stripped)
        index += 1

    flush_paragraph()
    _flush_list(build, pending, pending_numbered)
    _normalize_levels(build.bookmarks)
    return build.flow, build.bookmarks


def _normalize_levels(bookmarks: list[Bookmark]) -> None:
    """ReportLab's outline rejects a level that skips a generation.

    A document whose first heading is ``##`` is perfectly normal, so instead of
    refusing it we clamp each entry to at most one level deeper than the last.
    """
    if not bookmarks:
        return
    # A document whose shallowest heading is `##` should still start its outline
    # at the top level, so rebase before clamping.
    base = min(bookmark.level for bookmark in bookmarks)
    previous = -1
    for bookmark in bookmarks:
        bookmark.level = max(0, min(bookmark.level - base, previous + 1))
        previous = bookmark.level


# --------------------------------------------------------------------------
# Document assembly
# --------------------------------------------------------------------------


class _Doc(BaseDocTemplate):
    """Adds page furniture and turns recorded headings into PDF bookmarks."""

    def __init__(self, path: str, *, footer: str, **kwargs):
        super().__init__(path, pagesize=A4, **kwargs)
        self.footer_text = footer
        frame = Frame(20 * mm, 18 * mm, A4[0] - 40 * mm, A4[1] - 36 * mm, id="body")
        self.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=self._decorate)])

    def _decorate(self, canvas, doc) -> None:
        canvas.saveState()
        if doc.page > 1:
            canvas.setFont("Helvetica", 7.6)
            canvas.setFillColor(MUTED)
            canvas.drawString(20 * mm, 11 * mm, self.footer_text[:110])
            canvas.drawRightString(A4[0] - 20 * mm, 11 * mm, str(doc.page))
            canvas.setStrokeColor(RULE)
            canvas.setLineWidth(0.4)
            canvas.line(20 * mm, 15 * mm, A4[0] - 20 * mm, 15 * mm)
        canvas.restoreState()

    def afterFlowable(self, flowable) -> None:
        bookmark = getattr(flowable, "_ta_bookmark", None)
        if bookmark:
            self.canv.bookmarkPage(bookmark.key)
            self.canv.addOutlineEntry(bookmark.text, bookmark.key, level=bookmark.level, closed=False)


def _cover(styles, *, label: str, title: str, subtitle: str, meta: list[tuple[str, str]]) -> list:
    flow = [Spacer(1, 30 * mm), Paragraph(escape(label.upper()), styles["cover_label"]),
            Paragraph(inline(title), styles["cover_title"])]
    if subtitle:
        flow.append(Paragraph(inline(subtitle), styles["cover_meta"]))
    flow += [Spacer(1, 8), HRFlowable(width="42%", thickness=1.4, color=ACCENT, spaceAfter=14)]
    for key, value in meta:
        if value:
            flow.append(Paragraph(f"<b>{escape(key)}</b>&nbsp;&nbsp;{inline(str(value))}", styles["cover_meta"]))
    flow.append(PageBreak())
    return flow


def write_pdf(
    path: Path,
    *,
    title: str,
    markdown_text: str,
    label: str = "",
    subtitle: str = "",
    meta: list[tuple[str, str]] | None = None,
    footer: str = "",
) -> Path:
    """Render ``markdown_text`` to a labelled PDF at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    styles = _styles()
    flow: list = []

    if label or meta:
        flow += _cover(styles, label=label, title=title, subtitle=subtitle, meta=meta or [])
    else:
        flow.append(Paragraph(inline(title), styles["h1"]))

    body, bookmarks = markdown_to_flowables(markdown_text, styles)
    by_key = {b.key: b for b in bookmarks}
    for item in body:
        name = getattr(item, "text", "")
        match = re.search(r'<a name="(h\d+)"/>', name) if isinstance(name, str) else None
        if match and match.group(1) in by_key:
            item._ta_bookmark = by_key[match.group(1)]
    flow += body

    document = _Doc(str(path), footer=footer or title, title=title, author="teaching-assistant")
    document.build(flow)
    return path


def combine_markdown(sections: list[tuple[str, str]]) -> str:
    """Join titled markdown sections with page-break-friendly rules."""
    return "\n\n".join(f"# {title}\n\n{body}" for title, body in sections if body and body.strip())


__all__ = ["write_pdf", "combine_markdown", "markdown_to_flowables", "inline", "KeepTogether"]
