"""Stage 4: an independent check of the study material against the drafts.

This runs as its own model call with its own framing. It is given the chapter
drafts and the finished material, and nothing about how the material was
written or why. Its only question is whether a learner who read the material -
and never opened the book - would end up knowing what the chapters actually
taught, in a form they can use.

Catching omissions is the point. A guide that reads beautifully while quietly
dropping four of a chapter's concepts is exactly the failure this stage exists
to find, and it is the failure that long inputs make most likely.
"""

from __future__ import annotations

import logging

from teaching_assistant.config import Settings
from teaching_assistant.llm import cached_system
from teaching_assistant.models import (
    ChapterDraft,
    CoverageReport,
    DeepDive,
    Module,
    SourceDoc,
    StudyGuide,
)
from teaching_assistant.prompts import draft_digest, learner_block, source_block

log = logging.getLogger(__name__)

AUDITOR_ROLE = """\
You are an independent reviewer auditing study material. You did not write it and
you owe its author nothing.

You are given two things: the first-draft records of what some chapters actually
contain, and the study material produced from them. Your job is to find what the
material lost on the way.

Judge it as the learner will experience it: they will read the material and not
the chapters. So ask, concept by concept, whether the material genuinely TEACHES
each load-bearing thing in the drafts - not whether it mentions it. A name
dropped in a bullet list is not taught. A definition with no example is usually
not taught either.

Then ask whether it is USABLE. This learner wants to do the work and answer
questions about it, not to admire a summary. Material that is accurate and
complete but purely descriptive still fails.

Be exacting and specific. Name the missing concept. Vague complaints are useless
to the writer who has to act on them. If the material is genuinely good, say so
and return `accept` - inventing faults is as unhelpful as missing them.

Deliberate omissions are fine when the material says so: a chapter marked skip or
reference is not expected to be taught in full. Judge those on whether the
material correctly tells the learner what they are giving up.
"""

TASK = """\
Audit this module's study material against the chapter drafts it was built from.

Work through the drafts' `core_concepts`, `key_facts`, `formulas_or_apis` and
`practical_knowledge` and check each one against the material. Put what is
genuinely taught in `covered_concepts` and what is not in `missing_concepts`.

Score honestly:
- `coverage_score`: how much of the load-bearing content the material teaches.
- `practicality_score`: how well it serves this learner's goal.

Return `accept` only if both scores are strong and nothing is blocking or major.
Otherwise `revise`, and make every `fix` an instruction the writer can act on directly.
"""


def verify_module(
    brain,
    settings: Settings,
    source: SourceDoc,
    module: Module,
    drafts: list[ChapterDraft],
    guide: StudyGuide,
    deep_dive: DeepDive | None,
) -> CoverageReport:
    """Audit one module's material. Returns the report; never raises on a bad module."""
    lookup = {s.id: s for s in source.segments}
    draft_text = "\n\n".join(
        draft_digest(d, lookup[d.segment_id].label, lookup[d.segment_id].page_range, full=True)
        for d in drafts
        if d.segment_id in lookup
    )

    material = [
        f"MODULE {module.order}: {module.title}",
        f"Objective: {module.objective}",
        "",
        "--- CHEAT SHEET ---",
        "\n".join(f"- {line}" for line in guide.cheat_sheet),
        "",
        "--- TL;DR ---",
        guide.tldr,
        "",
        "--- CONCEPTS TAUGHT ---",
    ]
    for concept in guide.concepts:
        material += [
            f"### {concept.name}",
            concept.plain_english,
            f"Why it matters: {concept.why_it_matters}",
            f"Precise form: {concept.precise_form}",
            f"Example: {concept.example}",
            f"Pitfalls: {'; '.join(concept.pitfalls)}",
            "",
        ]
    material += [
        "--- WORKED EXAMPLE ---",
        guide.worked_example,
        "",
        "--- PRACTICAL APPLICATION ---",
        guide.practical_application,
        "",
        "--- COMMON MISTAKES ---",
        "\n".join(f"- {m}" for m in guide.common_mistakes),
        "",
        "--- PRACTICE QUESTIONS ---",
        "\n".join(f"[{q.kind}/{q.difficulty}] {q.question}" for q in guide.practice),
        "",
        "--- FLASHCARDS ---",
        "\n".join(f"{c.front} => {c.back}" for c in guide.flashcards),
    ]
    if deep_dive is not None:
        material += ["", "--- IN-DEPTH EXPLANATORY SUMMARY ---", deep_dive.body]

    system = cached_system(
        "\n\n".join([AUDITOR_ROLE, learner_block(settings), source_block(source)]),
        "You are auditing one module of generated study material.",
    )
    return brain.structured(
        CoverageReport,
        system=system,
        user=(
            f"{TASK}\n\n"
            f"===== CHAPTER DRAFTS (ground truth) =====\n{draft_text}\n\n"
            f"===== STUDY MATERIAL UNDER REVIEW =====\n" + "\n".join(material)
        ),
        role="planner",
    )
