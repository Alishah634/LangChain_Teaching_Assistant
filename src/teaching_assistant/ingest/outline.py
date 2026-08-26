"""Turn extracted text into an ordered list of chapters/sections.

Three strategies, tried in order:

1. the document's own table of contents (PDF bookmarks, EPUB spine, HTML/MD headings)
2. regex heading detection over the text
3. fixed-size slices, so the pipeline still works on a wall of text
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from teaching_assistant.ingest.extract import RawDoc
from teaching_assistant.models import Segment, SourceDoc

MIN_SEGMENT_WORDS = 250
MAX_SEGMENTS = 60
TARGET_MIN_SEGMENTS = 4
FALLBACK_SLICE_WORDS = 3000

# Lines that are structural furniture rather than the work's actual title.
FRONT_MATTER = re.compile(
    r"^(cover|title page|copyright|dedication|contents|table of contents|list of (figures|tables)|"
    r"about the author|colophon|index|endnotes|notes|bibliography|abstract|introduction|"
    r"references|acknowledg(e)?ments?|preface|foreword|chapter\b|part\b)",
    re.IGNORECASE,
)

HEADING_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "chapter",
        re.compile(r"^[ \t]*(?:CHAPTER|Chapter)[ \t]+([0-9]{1,2}|[IVXLC]{1,6})\b[.:]?[ \t]*(.{0,90})$", re.MULTILINE),
    ),
    (
        "part",
        re.compile(r"^[ \t]*(?:PART|Part)[ \t]+([0-9]{1,2}|[IVXLC]{1,6})\b[.:]?[ \t]*(.{0,90})$", re.MULTILINE),
    ),
    (
        "numbered",
        re.compile(r"^[ \t]*(\d{1,2})[.)][ \t]+([A-Z][^\n]{3,90})$", re.MULTILINE),
    ),
    (
        "paper",
        re.compile(
            r"^[ \t]*(?:(\d{1,2})[.)]?[ \t]+)?("
            r"Abstract|Introduction|Related Work|Background|Preliminaries|Motivation|"
            r"Method(?:s|ology)?|Approach|Model|Architecture|Implementation|"
            r"Experiments?|Experimental Setup|Setup|Results?|Evaluation|Analysis|Ablations?|"
            r"Discussion|Limitations|Conclusions?|Future Work|"
            r"References|Acknowledg(?:e)?ments?|Appendix(?:[ \t]+[A-Z0-9]+)?"
            r")[ \t]*:?[ \t]*$",
            re.MULTILINE,
        ),
    ),
]


@dataclass
class _Heading:
    title: str
    number: str
    level: int
    offset: int


def _dedupe_sorted(headings: list[_Heading], min_gap: int = 400) -> list[_Heading]:
    """Drop headings that do not meaningfully advance through the text."""
    headings.sort(key=lambda h: h.offset)
    kept: list[_Heading] = []
    for heading in headings:
        if kept and heading.offset - kept[-1].offset < min_gap:
            continue
        kept.append(heading)
    return kept


def _headings_from_toc(raw: RawDoc) -> list[_Heading]:
    """Use the document's own TOC, choosing a depth that gives useful granularity."""
    resolved: list[_Heading] = []
    for item in raw.outline:
        offset = item.char_offset
        if offset is None and item.page is not None:
            offset = raw.offset_of_page(item.page)
            if offset is not None:
                # Bookmarks point at a page; find the heading text on that page for
                # a tighter boundary, otherwise several bookmarks collapse onto one offset.
                window = raw.text[offset : offset + 4000]
                found = window.find(item.title[:60])
                if found > 0:
                    offset += found
        if offset is None:
            continue
        resolved.append(_Heading(title=item.title, number="", level=item.level, offset=offset))

    if len(resolved) < TARGET_MIN_SEGMENTS:
        return []

    # Deepen until we have enough segments, but stop before the TOC turns into
    # a list of every sub-sub-heading in the book.
    levels = sorted({h.level for h in resolved})
    chosen = levels[0]
    for level in levels:
        count = sum(1 for h in resolved if h.level <= level)
        chosen = level
        if count >= 8:
            break
        if count > MAX_SEGMENTS:
            break

    selected = [h for h in resolved if h.level <= chosen]
    if len(selected) > MAX_SEGMENTS and chosen > levels[0]:
        selected = [h for h in resolved if h.level <= levels[0]]
    return _dedupe_sorted(selected)


def _headings_from_regex(text: str) -> list[_Heading]:
    """Score each heading family and keep the one that best segments this text."""
    best: list[_Heading] = []
    for name, pattern in HEADING_PATTERNS:
        found: list[_Heading] = []
        for match in pattern.finditer(text):
            groups = match.groups()
            if name == "paper":
                number = (groups[0] or "").strip()
                title = (groups[1] or "").strip()
            else:
                number = (groups[0] or "").strip()
                title = (groups[1] or "").strip()
            if not title and not number:
                continue
            label = title or f"{name.title()} {number}"
            found.append(
                _Heading(
                    title=label,
                    number=f"{name.title()} {number}" if number and name in ("chapter", "part") else number,
                    level=1 if name in ("chapter", "part", "paper") else 2,
                    offset=match.start(),
                )
            )
        found = _dedupe_sorted(found)
        if TARGET_MIN_SEGMENTS <= len(found) <= MAX_SEGMENTS and len(found) > len(best):
            best = found
    return best


def _fallback_slices(text: str) -> list[_Heading]:
    words_per_char = 0.17  # rough; only used to size slices
    slice_chars = int(FALLBACK_SLICE_WORDS / words_per_char)
    headings: list[_Heading] = []
    for index, offset in enumerate(range(0, len(text), slice_chars), start=1):
        headings.append(_Heading(title=f"Part {index}", number=str(index), level=1, offset=offset))
    return headings[:MAX_SEGMENTS]


def _merge_small(segments: list[Segment]) -> list[Segment]:
    """Fold undersized segments into their predecessor (or successor, if first)."""
    if len(segments) <= 1:
        return segments
    merged: list[Segment] = []
    for segment in segments:
        if merged and segment.word_count < MIN_SEGMENT_WORDS:
            previous = merged[-1]
            previous.char_end = segment.char_end
            previous.end_page = segment.end_page or previous.end_page
            previous.word_count += segment.word_count
            continue
        merged.append(segment)
    # A tiny first segment (usually a title page) gets folded forward.
    if len(merged) > 1 and merged[0].word_count < MIN_SEGMENT_WORDS:
        head, nxt = merged[0], merged[1]
        nxt.char_start = head.char_start
        nxt.start_page = head.start_page or nxt.start_page
        nxt.word_count += head.word_count
        merged = merged[1:]
    return merged


def _clean_title(title: str) -> str:
    """Tidy a heading. Returns "" for anything that cleans away to nothing.

    Deliberately has no fallback text: callers scan candidate lines through this
    and need to be able to tell "nothing here" from a real title.
    """
    title = re.sub(r"\s+", " ", title).strip(" .:-–—")
    title = re.sub(r"\.{2,}\s*\d+$", "", title).strip()  # dotted TOC leaders
    return title[:120]


def _segments_from_headings(raw: RawDoc, headings: list[_Heading]) -> list[Segment]:
    segments: list[Segment] = []
    for index, heading in enumerate(headings):
        start = heading.offset
        end = headings[index + 1].offset if index + 1 < len(headings) else len(raw.text)
        if end <= start:
            continue
        body = raw.text[start:end]
        segments.append(
            Segment(
                id=f"s{index + 1:02d}",
                number=heading.number,
                title=_clean_title(heading.title) or "Untitled section",
                level=heading.level,
                char_start=start,
                char_end=end,
                start_page=raw.page_at(start),
                end_page=raw.page_at(max(start, end - 1)),
                word_count=len(body.split()),
            )
        )
    segments = _merge_small(segments)
    for index, segment in enumerate(segments, start=1):
        segment.id = f"s{index:02d}"
    return segments


def _looks_like_paper(raw: RawDoc) -> bool:
    if raw.page_count is not None and raw.page_count > 60:
        return False
    head = raw.text[:6000].lower()
    return "abstract" in head and ("introduction" in head or "we propose" in head or "in this paper" in head)


def _best_title(raw: RawDoc, filename_hint: str = "") -> str:
    candidate = _clean_title(raw.title or "")
    bad = (
        not candidate
        or len(candidate) < 4
        or candidate.lower().startswith(("microsoft word", "untitled", "document1", "layout 1", "pdf"))
    )
    if not bad:
        return candidate
    for line in raw.text[:3000].split("\n"):
        line = _clean_title(line)
        # A real title is a short, capitalised line - not a wrapped run of body text.
        if not (8 <= len(line) <= 120) or len(line.split()) > 15:
            continue
        if not line[:1].isupper() or FRONT_MATTER.match(line):
            continue
        return line
    # `candidate` is only reached here when it was judged unusable, so the
    # filename is the better guess.
    return _clean_title(filename_hint.replace("_", " ").replace("-", " ")) or candidate or "Untitled document"


def build_source_doc(
    raw: RawDoc,
    origin: str,
    sha256: str,
    kind_hint: str = "unknown",
    filename_hint: str = "",
) -> SourceDoc:
    """Assemble the structured document description used by every later stage."""
    headings = _headings_from_toc(raw)
    outline_source = "document-toc"
    if not headings:
        headings = _headings_from_regex(raw.text)
        outline_source = "heuristic"
    if not headings:
        headings = _fallback_slices(raw.text)
        outline_source = "fallback-slices"

    segments = _segments_from_headings(raw, headings)
    if not segments:
        segments = _segments_from_headings(raw, _fallback_slices(raw.text))
        outline_source = "fallback-slices"

    kind = kind_hint
    if kind == "unknown":
        kind = "paper" if _looks_like_paper(raw) else "book"

    return SourceDoc(
        title=_best_title(raw, filename_hint),
        authors=raw.authors,
        kind=kind,
        origin=origin,
        sha256=sha256,
        page_count=raw.page_count,
        word_count=len(raw.text.split()),
        segments=segments,
        outline_source=outline_source,
    )
