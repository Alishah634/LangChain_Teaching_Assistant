"""Ingestion has to work on real files, so these run against actual PDFs."""

from teaching_assistant.ingest import build_source_doc, extract
from teaching_assistant.ingest.outline import _clean_title, _merge_small
from teaching_assistant.models import Segment


def _doc(path):
    return build_source_doc(extract(path), origin=str(path), sha256="x" * 16, filename_hint=path.stem)


def test_pdf_bookmarks_become_chapters(book_pdf):
    doc = _doc(book_pdf)
    assert doc.outline_source == "document-toc"
    assert len(doc.segments) == 6
    assert doc.segments[0].title.startswith("Chapter 1")
    assert doc.title == "Designing Data-Intensive Applications"
    assert doc.kind == "book"


def test_chapter_page_ranges_are_ordered_and_cover_the_document(book_pdf):
    doc = _doc(book_pdf)
    pages = [(s.start_page, s.end_page) for s in doc.segments]
    assert all(start <= end for start, end in pages)
    assert pages == sorted(pages)
    # Chapters must tile the text without gaps or overlap.
    for earlier, later in zip(doc.segments, doc.segments[1:]):
        assert earlier.char_end == later.char_start


def test_paper_sections_detected_without_bookmarks(paper_pdf):
    doc = _doc(paper_pdf)
    assert doc.kind == "paper"
    assert doc.outline_source == "heuristic"
    titles = [s.title for s in doc.segments]
    for expected in ("Abstract", "Introduction", "Method", "Conclusion"):
        assert expected in titles


def test_plain_text_uses_the_title_line_not_the_filename(book_txt):
    doc = _doc(book_txt)
    assert doc.title == "Designing Data-Intensive Applications"
    assert len(doc.segments) == 8


def test_undersized_chapters_are_merged_into_their_neighbour():
    segments = [
        Segment(id="s01", title="Real chapter", char_start=0, char_end=100, word_count=900),
        Segment(id="s02", title="Stub", char_start=100, char_end=110, word_count=5),
        Segment(id="s03", title="Another real one", char_start=110, char_end=300, word_count=800),
    ]
    merged = _merge_small(segments)
    assert [s.title for s in merged] == ["Real chapter", "Another real one"]
    assert merged[0].char_end == 110
    assert merged[0].word_count == 905


def test_clean_title_strips_toc_dot_leaders_and_trailing_punctuation():
    assert _clean_title("Replication.........151") == "Replication"
    assert _clean_title("  Chapter 5:  Replication  ") == "Chapter 5: Replication"
    assert _clean_title("Storage and Retrieval —") == "Storage and Retrieval"


def test_blank_front_matter_does_not_become_the_title():
    """Regression: a real book reported its title as "Untitled section".

    `_clean_title` used to return that sentinel for anything that cleaned away
    to nothing, and `_best_title` scans candidate lines through the same
    function - so the first blank line in the front matter won.
    """
    from teaching_assistant.ingest.extract import RawDoc
    from teaching_assistant.ingest.outline import _best_title

    raw = RawDoc(
        text="\n\n   \n\n\nFundamentals of Aerodynamics\n\nFifth Edition\n",
        title=" . ",  # junk PDF metadata
    )
    assert _best_title(raw, "Fundamentals of Aerodynamics - John D. Anderson") == (
        "Fundamentals of Aerodynamics"
    )


def test_title_falls_back_to_the_filename_when_the_text_offers_nothing():
    from teaching_assistant.ingest.extract import RawDoc
    from teaching_assistant.ingest.outline import _best_title

    raw = RawDoc(text="\n\n\n\n", title="")
    assert _best_title(raw, "Fundamentals of Aerodynamics - John D. Anderson") == (
        "Fundamentals of Aerodynamics John D. Anderson"
    )


def test_clean_title_returns_empty_rather_than_a_placeholder():
    assert _clean_title("   ") == ""
    assert _clean_title(" . ") == ""
    assert _clean_title("Replication") == "Replication"


def test_a_heading_that_cleans_away_still_gets_a_segment_title(book_pdf):
    # Segment titles keep the placeholder; only the scan path needed "" .
    doc = _doc(book_pdf)
    assert all(segment.title for segment in doc.segments)


# --------------------------------------------------------------------------
# Outline depth selection
# --------------------------------------------------------------------------


def test_chapters_are_found_below_part_level(parts_book_pdf):
    """Regression: a real textbook produced 5 front-matter "chapters" and one
    segment holding 390,000 characters.

    Depth was chosen by entry count - level 1 had 16 entries, "enough", so the
    search stopped there. But level 1 was Parts; the chapters were one level
    down. Depth is now chosen by the size of the segments it produces.
    """
    doc = _doc(parts_book_pdf)
    assert doc.outline_source == "document-toc"

    titles = [segment.title for segment in doc.segments]
    assert all(title.startswith("Chapter") for title in titles), titles
    assert len(doc.segments) == 12


def test_no_chapter_is_large_enough_to_need_slicing(parts_book_pdf):
    from teaching_assistant.ingest.outline import MAX_SEGMENT_CHARS

    doc = _doc(parts_book_pdf)
    oversized = [s.title for s in doc.segments if (s.char_end - s.char_start) > MAX_SEGMENT_CHARS]
    assert not oversized, f"these would each cost several calls to read: {oversized}"


def test_front_and_back_matter_are_not_drafted(parts_book_pdf):
    """Each dropped section is a model call saved and a junk chapter avoided."""
    doc = _doc(parts_book_pdf)
    titles = " | ".join(s.title.lower() for s in doc.segments)
    for boilerplate in ("title page", "copyright", "dedication", "contents", "index"):
        assert boilerplate not in titles


def test_boilerplate_removal_never_guts_a_document():
    from teaching_assistant.ingest.outline import _Heading, _drop_boilerplate

    # Everything looks like boilerplate: keep it all rather than return nothing.
    headings = [
        _Heading(title="Contents", number="", level=1, offset=0),
        _Heading(title="Index", number="", level=1, offset=100),
        _Heading(title="Copyright", number="", level=1, offset=200),
    ]
    assert _drop_boilerplate(list(headings), 300) == headings


def test_a_chapter_named_like_boilerplate_mid_document_is_kept():
    from teaching_assistant.ingest.outline import _Heading, _drop_boilerplate

    headings = [
        _Heading(title="Title Page", number="", level=1, offset=0),
        _Heading(title="Chapter 1", number="", level=1, offset=1_000),
        _Heading(title="Chapter 2", number="", level=1, offset=25_000),
        # Mid-document, so not front or back matter despite the name.
        _Heading(title="Index Notation and Tensors", number="", level=1, offset=50_000),
        _Heading(title="Chapter 4", number="", level=1, offset=65_000),
        _Heading(title="Chapter 5", number="", level=1, offset=80_000),
        _Heading(title="Index", number="", level=1, offset=99_000),
    ]
    kept = [h.title for h in _drop_boilerplate(headings, 100_000)]
    assert "Index Notation and Tensors" in kept
    assert "Title Page" not in kept
    assert "Index" not in kept


def test_a_part_divider_yields_to_the_chapter_that_follows_it():
    from teaching_assistant.ingest.outline import _Heading, _dedupe_sorted

    kept = _dedupe_sorted([
        _Heading(title="Part I", number="", level=1, offset=1_000),
        _Heading(title="Chapter 1", number="", level=2, offset=1_050),
        _Heading(title="Chapter 2", number="", level=2, offset=40_000),
    ])
    assert [h.title for h in kept] == ["Chapter 1", "Chapter 2"]
    assert kept[0].offset == 1_000, "the segment should still start at the divider"
