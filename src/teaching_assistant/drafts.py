"""Stage 1: read every chapter separately and write a first-draft document.

Each chapter is read on its own, with nothing else competing for the context
window, and turned into a :class:`ChapterDraft` that aims to be *exhaustive*.
The drafts are the pipeline's source of truth from here on: the syllabus is
planned from them, the study material is written from them, and the verifier
checks the finished material back against them. A concept that does not make it
into a draft cannot make it into the final output, so this stage errs toward
including too much.

Chapters longer than :data:`SINGLE_CALL_CHARS` are handled map-reduce style:
slices are read in parallel into :class:`ChunkNotes`, and the notes are then
reduced into one draft.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from teaching_assistant.config import Settings
from teaching_assistant.llm import FatalLLMError, cached_system, chapter_budget
from teaching_assistant.models import ChapterDraft, ChunkNotes, ResearchBrief, Segment, SourceDoc
from teaching_assistant.prompts import stable_system

log = logging.getLogger(__name__)

# Current models take a million tokens, so a whole chapter almost always fits in
# one call - which reads far better than stitching slices together. Only genuinely
# huge chapters take the map-reduce path.
# Defaults for a large-context provider; the real values come from
# `chapter_budget()`, which knows what the configured provider can take.
SINGLE_CALL_CHARS = 140_000
CHUNK_CHARS = 40_000
CHUNK_OVERLAP = 1_500

DRAFT_TASK = """\
Read the chapter below and write its first-draft document.

This draft is the only record of this chapter that the rest of the pipeline will
see - the syllabus, the study guides and the final check all work from it, and
nobody re-reads the original. So it must be COMPLETE. If the chapter teaches
eleven concepts, list eleven. Capture the numbers, the thresholds, the command
names, the API shapes and the examples, not just the themes.

Two things to separate carefully, because the learner's whole plan depends on it:
- `practical_knowledge`: what someone doing this work for a living would act on.
- `theory_only`: material that is historical, decorative, or academic.

Judge the chapter honestly. If it is padded, say `density: padded`. If it is
skippable for this learner, say so in `suggested_read_mode` - but still record
its content in full, because that call gets revisited once the whole book is known.
"""

CHUNK_TASK = """\
This is one slice of a long chapter, read in isolation. Extract everything of
substance from it. Another pass will merge your notes with the other slices, so
capture detail now - it cannot be recovered later. Do not summarise loosely; record
what the text actually says.
"""

REDUCE_TASK = """\
Below are notes taken from consecutive slices of a single long chapter, in order.
Merge them into one first-draft document for the whole chapter.

Combine duplicates, keep every distinct concept and fact, and preserve specifics.
The result must read as one coherent account of the chapter, not as concatenated notes.
"""


def _chapter_text(full_text: str, segment: Segment) -> str:
    return full_text[segment.char_start : segment.char_end].strip()


def _split(text: str, chunk_chars: int = CHUNK_CHARS) -> list[str]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_chars,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n\n", "\n\n", "\n", ". ", " "],
    )
    return splitter.split_text(text)


def _header(source: SourceDoc, segment: Segment) -> str:
    return (
        f"CHAPTER {segment.id}: {segment.label}\n"
        f"Location in source: {segment.page_range} | ~{segment.word_count:,} words\n"
        f"Source: {source.title}"
    )


def draft_chapter(
    brain,
    settings: Settings,
    source: SourceDoc,
    segment: Segment,
    full_text: str,
    research: ResearchBrief | None,
) -> ChapterDraft:
    """Produce the first-draft document for one chapter."""
    system = cached_system(
        stable_system(settings, source, research),
        "You are on stage 1: reading one chapter in isolation and recording everything in it.",
    )
    body = _chapter_text(full_text, segment)
    header = _header(source, segment)
    single_call_chars, chunk_chars = chapter_budget(brain.provider_for("writer"))

    if len(body) <= single_call_chars:
        draft = brain.structured(
            ChapterDraft,
            system=system,
            user=f"{DRAFT_TASK}\n\n{header}\n\n----- CHAPTER TEXT -----\n{body}",
            role="writer",
        )
        draft.segment_id = segment.id
        return draft

    slices = _split(body, chunk_chars)
    log.info("chapter %s is long (%d chars); reading it in %d slices", segment.id, len(body), len(slices))

    notes: list[tuple[int, ChunkNotes]] = []
    with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
        futures = {
            pool.submit(
                brain.structured,
                ChunkNotes,
                system=system,
                user=f"{CHUNK_TASK}\n\n{header}\nSlice {index + 1} of {len(slices)}\n\n----- TEXT -----\n{chunk}",
                role="writer",
            ): index
            for index, chunk in enumerate(slices)
        }
        for future in as_completed(futures):
            notes.append((futures[future], future.result()))

    notes.sort(key=lambda pair: pair[0])
    rendered = "\n\n".join(
        f"--- notes from slice {index + 1} ---\n{chunk_notes.model_dump_json(indent=2)}"
        for index, chunk_notes in notes
    )
    draft = brain.structured(
        ChapterDraft,
        system=system,
        user=f"{REDUCE_TASK}\n\n{header}\n\n{rendered}",
        role="writer",
    )
    draft.segment_id = segment.id
    return draft


def draft_all_chapters(
    brain,
    settings: Settings,
    source: SourceDoc,
    full_text: str,
    research: ResearchBrief | None,
    on_done: Callable[[ChapterDraft], None] | None = None,
    already_done: dict[str, ChapterDraft] | None = None,
) -> list[ChapterDraft]:
    """Draft every chapter, in parallel, resuming from any cached drafts."""
    already_done = already_done or {}
    drafts: dict[str, ChapterDraft] = dict(already_done)
    todo = [s for s in source.segments if s.id not in drafts]
    if not todo:
        return [drafts[s.id] for s in source.segments if s.id in drafts]

    log.info("drafting %d chapters (%d already cached)", len(todo), len(drafts))
    with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
        futures = {
            pool.submit(draft_chapter, brain, settings, source, segment, full_text, research): segment
            for segment in todo
        }
        for future in as_completed(futures):
            segment = futures[future]
            try:
                draft = future.result()
            except FatalLLMError:
                # Credentials or billing: every remaining chapter would fail the
                # same way, so stop now rather than repeating it per chapter.
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            except Exception as exc:  # noqa: BLE001 - one bad chapter must not lose the rest
                log.error("failed to draft chapter %s (%s): %s", segment.id, segment.title, exc)
                continue
            drafts[segment.id] = draft
            if on_done:
                on_done(draft)

    return [drafts[s.id] for s in source.segments if s.id in drafts]
