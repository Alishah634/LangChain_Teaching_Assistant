"""Stage 2: decide what is worth reading, then lay out the syllabus.

Both calls here work from the chapter drafts rather than the raw text, which is
what lets the model reason about the *whole* work at once: fifty chapters of
compact draft fit comfortably in context where fifty chapters of prose would not.
"""

from __future__ import annotations

import logging

from teaching_assistant.config import Settings
from teaching_assistant.llm import cached_system
from teaching_assistant.models import (
    ChapterDraft,
    Curriculum,
    ResearchBrief,
    SegmentVerdict,
    SourceDoc,
    TriageResult,
)
from teaching_assistant.prompts import draft_digest, stable_system

log = logging.getLogger(__name__)

TRIAGE_TASK = """\
Every chapter of this work has now been read and drafted. The drafts are below.

Decide, for each chapter, how this learner should handle it. This is the decision
the whole plan rests on, so make it decisively:

- `study`     - work through it properly; it carries knowledge they will use
- `skim`      - headings, figures and summaries only; there is a little here
- `reference` - do not read now; come back when they hit the specific problem
- `skip`      - nothing here for this learner's goal

Be willing to mark chapters `skip` and `reference`. A plan that says "read
everything" is a failed plan - the learner asked precisely so they would not have
to. Typically a minority of chapters deserve `study`.

Judge against their goal, not against the book's own sense of importance. A
chapter the author is proudest of may still be `skip` for this learner, and a
short appendix may be `study`.

In `focus_pages`, name the pages actually worth opening, using the page ranges
given for each chapter. In `rationale`, be blunt and specific about why.

Return exactly one verdict per chapter, using the segment ids verbatim.
"""

CURRICULUM_TASK = """\
Now build the syllabus.

Group the chapters worth reading into modules. A module is a teaching unit built
around a capability, not a chapter number: if three chapters together teach one
skill, that is one module. If one chapter contains two unrelated skills, it can
appear in two. Order modules so prerequisites come first.

Only chapters marked `study` or `skim` belong in modules. `reference` and `skip`
chapters stay out of the sequence - they are covered by `skip_guidance` instead.

For each module give a real deliverable: something small the learner builds,
writes or measures that proves the module landed. Not "review the concepts".

`fast_track` is the honest answer to "I have one evening, what do I do?".
`beyond_the_source` is where you tell them what this work does not cover that
their goal requires, and where to get it.

Write `executive_summary` in the second person, directly to the learner.
"""


def _digest(source: SourceDoc, drafts: list[ChapterDraft], full: bool = False) -> str:
    lookup = {s.id: s for s in source.segments}
    blocks = []
    for draft in drafts:
        segment = lookup.get(draft.segment_id)
        if segment is None:
            continue
        blocks.append(draft_digest(draft, segment.label, segment.page_range, full=full))
    return "\n\n".join(blocks)


def _reconcile(verdicts: list[SegmentVerdict], source: SourceDoc) -> list[SegmentVerdict]:
    """Drop invented chapters and backfill any the model forgot."""
    valid = {s.id for s in source.segments}
    seen: dict[str, SegmentVerdict] = {}
    for verdict in verdicts:
        if verdict.segment_id in valid and verdict.segment_id not in seen:
            seen[verdict.segment_id] = verdict

    missing = [s for s in source.segments if s.id not in seen]
    for segment in missing:
        log.warning("triage returned no verdict for %s (%s); defaulting to skim", segment.id, segment.title)
        seen[segment.id] = SegmentVerdict(
            segment_id=segment.id,
            read_mode="skim",
            priority="supporting",
            rationale="No verdict was returned for this chapter, so it is left in the plan as a skim rather than dropped.",
            job_relevance=2,
            assessment_relevance=2,
            what_to_extract=[],
            focus_pages="all",
            est_minutes=15,
            depends_on=[],
        )
    return [seen[s.id] for s in source.segments]


def triage(
    brain,
    settings: Settings,
    source: SourceDoc,
    drafts: list[ChapterDraft],
    research: ResearchBrief | None,
) -> list[SegmentVerdict]:
    """Assign each chapter a read mode and a justification."""
    system = cached_system(
        stable_system(settings, source, research),
        "You are on stage 2a: triaging every chapter now that all of them have been read.",
    )
    result = brain.structured(
        TriageResult,
        system=system,
        user=f"{TRIAGE_TASK}\n\n----- CHAPTER DRAFTS -----\n{_digest(source, drafts)}",
        role="planner",
    )
    verdicts = _reconcile(result.verdicts, source)

    counts: dict[str, int] = {}
    for verdict in verdicts:
        counts[verdict.read_mode] = counts.get(verdict.read_mode, 0) + 1
    log.info("triage: %s", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return verdicts


def design_curriculum(
    brain,
    settings: Settings,
    source: SourceDoc,
    drafts: list[ChapterDraft],
    verdicts: list[SegmentVerdict],
    research: ResearchBrief | None,
) -> Curriculum:
    """Turn the triage into an ordered syllabus of modules."""
    system = cached_system(
        stable_system(settings, source, research),
        "You are on stage 2b: turning the triage into a syllabus.",
    )
    verdict_lines = "\n".join(
        f"- {v.segment_id}: {v.read_mode.upper()} / {v.priority} | job {v.job_relevance}/5 | "
        f"assessed {v.assessment_relevance}/5 | {v.focus_pages} | ~{v.est_minutes} min | {v.rationale}"
        for v in verdicts
    )
    curriculum = brain.structured(
        Curriculum,
        system=system,
        user=(
            f"{CURRICULUM_TASK}\n\n----- TRIAGE -----\n{verdict_lines}\n\n"
            f"----- CHAPTER DRAFTS -----\n{_digest(source, drafts)}"
        ),
        role="planner",
    )

    valid = {s.id for s in source.segments}
    for index, module in enumerate(curriculum.modules, start=1):
        module.order = index
        module.segment_ids = [sid for sid in module.segment_ids if sid in valid]
    curriculum.modules = [m for m in curriculum.modules if m.segment_ids]
    for index, module in enumerate(curriculum.modules, start=1):
        module.order = index

    log.info("syllabus: %d modules, ~%d min", len(curriculum.modules), sum(m.est_minutes for m in curriculum.modules))
    return curriculum
