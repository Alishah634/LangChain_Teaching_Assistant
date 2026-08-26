"""Extract plain text (plus page map and any embedded table of contents)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class OutlineItem:
    """One entry from a document's built-in table of contents."""

    title: str
    level: int = 1
    page: int | None = None  # 1-indexed
    char_offset: int | None = None


@dataclass
class RawDoc:
    """Extracted text plus everything we know about where things are in it."""

    text: str
    page_starts: list[int] = field(default_factory=list)  # char offset of each page
    outline: list[OutlineItem] = field(default_factory=list)
    title: str = ""
    authors: list[str] = field(default_factory=list)
    page_count: int | None = None

    def page_at(self, char_offset: int) -> int | None:
        """1-indexed page containing ``char_offset``."""
        if not self.page_starts:
            return None
        low, high = 0, len(self.page_starts) - 1
        best = 0
        while low <= high:
            mid = (low + high) // 2
            if self.page_starts[mid] <= char_offset:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        return best + 1

    def offset_of_page(self, page: int) -> int | None:
        if not self.page_starts or page < 1 or page > len(self.page_starts):
            return None
        return self.page_starts[page - 1]


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("­", "")  # soft hyphen
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------


def _extract_pdf(path: Path) -> RawDoc:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"{path.name} is encrypted and cannot be read") from exc

    parts: list[str] = []
    page_starts: list[int] = []
    cursor = 0
    for page in reader.pages:
        page_starts.append(cursor)
        try:
            page_text = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - a single broken page must not kill the run
            page_text = ""
        page_text = _clean(page_text)
        parts.append(page_text)
        cursor += len(page_text) + 2  # the "\n\n" join below

    text = "\n\n".join(parts)

    meta = reader.metadata or {}
    title = (getattr(meta, "title", None) or "").strip()
    author = (getattr(meta, "author", None) or "").strip()

    outline: list[OutlineItem] = []

    def walk(entries, level: int) -> None:
        for entry in entries:
            if isinstance(entry, list):
                walk(entry, level + 1)
                continue
            try:
                page_index = reader.get_destination_page_number(entry)
                entry_title = _clean(str(entry.title or ""))
            except Exception:  # noqa: BLE001 - malformed bookmarks are common
                continue
            if entry_title:
                outline.append(OutlineItem(title=entry_title, level=level, page=page_index + 1))

    try:
        walk(reader.outline, 1)
    except Exception:  # noqa: BLE001
        outline = []

    return RawDoc(
        text=text,
        page_starts=page_starts,
        outline=outline,
        title=title,
        authors=[author] if author else [],
        page_count=len(reader.pages),
    )


# --------------------------------------------------------------------------
# EPUB
# --------------------------------------------------------------------------


def _html_to_text(html: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    return _clean(soup.get_text("\n"))


def _extract_epub(path: Path) -> RawDoc:
    import ebooklib
    from ebooklib import epub

    book = epub.read_epub(str(path))
    parts: list[str] = []
    outline: list[OutlineItem] = []
    cursor = 0

    for item in book.get_items():
        if item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue
        body = _html_to_text(item.get_content().decode("utf-8", errors="ignore"))
        if not body.strip():
            continue
        # An EPUB spine item is usually one chapter; its first line is the heading.
        heading = body.split("\n", 1)[0][:150].strip()
        if heading:
            outline.append(OutlineItem(title=heading, level=1, char_offset=cursor))
        parts.append(body)
        cursor += len(body) + 2

    title = ""
    authors: list[str] = []
    try:
        title_meta = book.get_metadata("DC", "title")
        if title_meta:
            title = str(title_meta[0][0])
        authors = [str(a[0]) for a in book.get_metadata("DC", "creator")]
    except Exception:  # noqa: BLE001
        pass

    return RawDoc(text="\n\n".join(parts), outline=outline, title=title, authors=authors)


# --------------------------------------------------------------------------
# HTML / plain text
# --------------------------------------------------------------------------


def _extract_html(path: Path) -> RawDoc:
    from bs4 import BeautifulSoup

    raw = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(raw, "lxml")
    title = (soup.title.get_text().strip() if soup.title else "") or ""
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()

    outline: list[OutlineItem] = []
    text = _clean(soup.get_text("\n"))
    for heading in soup.find_all(["h1", "h2", "h3"]):
        heading_text = _clean(heading.get_text(" "))
        if not heading_text:
            continue
        offset = text.find(heading_text)
        if offset >= 0:
            outline.append(OutlineItem(title=heading_text, level=int(heading.name[1]), char_offset=offset))

    outline.sort(key=lambda item: item.char_offset or 0)
    return RawDoc(text=text, outline=outline, title=title)


def _extract_text_file(path: Path) -> RawDoc:
    text = _clean(path.read_text(encoding="utf-8", errors="ignore"))
    outline: list[OutlineItem] = []
    if path.suffix.lower() in (".md", ".markdown"):
        for match in re.finditer(r"^(#{1,3})\s+(.+)$", text, flags=re.MULTILINE):
            outline.append(
                OutlineItem(title=match.group(2).strip(), level=len(match.group(1)), char_offset=match.start())
            )
    return RawDoc(text=text, outline=outline)


def extract(path: Path) -> RawDoc:
    """Dispatch on file type and return extracted text."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        doc = _extract_pdf(path)
    elif suffix == ".epub":
        doc = _extract_epub(path)
    elif suffix in (".html", ".htm"):
        doc = _extract_html(path)
    elif suffix in (".txt", ".md", ".markdown"):
        doc = _extract_text_file(path)
    else:
        raise RuntimeError(f"unsupported file type: {suffix}")

    if len(doc.text.split()) < 200:
        raise RuntimeError(
            f"only extracted {len(doc.text.split())} words from {path.name}. "
            "If this is a scanned PDF it needs OCR first (try `ocrmypdf in.pdf out.pdf`)."
        )
    return doc
