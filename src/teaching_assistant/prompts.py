"""Shared prompt construction.

The stable half of every system prompt is identical across all calls in a run
(role, learner profile, source identity, research brief). It is built once and
marked cacheable, so the many per-chapter calls read from cache instead of
re-paying for the prefix.
"""

from __future__ import annotations

from teaching_assistant.config import Settings
from teaching_assistant.models import ChapterDraft, ResearchBrief, SourceDoc

ROLE = """\
You are a demanding technical teacher building study material from a single source work.

You have two loyalties, in this order:
1. The learner's time. Most books and papers contain a minority of load-bearing
   content wrapped in a majority of narrative, hedging, history and repetition.
   Your job is to find the load-bearing part and teach it, and to say plainly
   which parts are not worth reading.
2. Fidelity to the source. Never invent content the source does not support.
   When you draw on knowledge from outside the source, label it as such.

House rules:
- Teach the material; never describe the book. Write "A write quorum of W and a
  read quorum of R overlap when R+W>N", not "the author explains quorums".
- Prefer the concrete: real numbers, real commands, real failure modes, named
  systems. A sentence a reader cannot act on or be tested on is wasted.
- Do not pad. No filler transitions, no restating the question, no "in this
  section we will".
- Where the source is dated, weak, or wrong, say so.
"""


def learner_block(settings: Settings) -> str:
    lines = [
        "THE LEARNER",
        f"- Level: {settings.level}",
        f"- Writing for: {settings.audience_note}",
        f"- Stated goal: {settings.goal}",
    ]
    if settings.budget_hours:
        lines.append(
            f"- Total time budget: about {settings.budget_hours:g} hours. The plan must fit inside it; "
            "cut content rather than overrunning."
        )
    else:
        lines.append("- No fixed time budget, but treat their time as expensive.")
    return "\n".join(lines)


def source_block(source: SourceDoc) -> str:
    lines = [
        "THE SOURCE",
        f"- Title: {source.title}",
        f"- Type: {source.kind}",
    ]
    if source.authors:
        lines.append(f"- Authors: {', '.join(source.authors)}")
    if source.page_count:
        lines.append(f"- Length: {source.page_count} pages, ~{source.word_count:,} words")
    else:
        lines.append(f"- Length: ~{source.word_count:,} words")
    lines.append(f"- Structure detected via: {source.outline_source}")
    lines.append(f"- Chapters/sections: {len(source.segments)}")
    return "\n".join(lines)


def research_block(research: ResearchBrief | None) -> str:
    if research is None:
        return "OUTSIDE RESEARCH\n- None available. Rely on the source text and your own knowledge, and be careful."

    def bullets(label: str, items: list[str]) -> str:
        if not items:
            return f"- {label}: none noted"
        joined = "\n".join(f"    * {item}" for item in items)
        return f"- {label}:\n{joined}"

    return "\n".join(
        [
            f"OUTSIDE RESEARCH (confidence: {research.confidence})",
            f"- What it is: {research.what_it_is}",
            f"- Reputation: {research.reputation}",
            bullets("Assumed background", research.assumed_background),
            bullets("Widely valued parts", research.high_value_parts),
            bullets("Widely skipped parts", research.low_value_parts),
            bullets("Real-world uses", research.real_world_uses),
            bullets("What gets assessed", research.assessment_focus),
            bullets("Known errata / dated material", research.known_errata),
        ]
    )


def stable_system(settings: Settings, source: SourceDoc, research: ResearchBrief | None = None) -> str:
    """The cacheable prefix shared by every call in a run."""
    return "\n\n".join(
        [ROLE, learner_block(settings), source_block(source), research_block(research)]
    )


def draft_digest(draft: ChapterDraft, segment_label: str, page_range: str, full: bool = False) -> str:
    """Render a chapter draft back into prompt text.

    ``full=False`` gives the compact form used when every chapter must fit in
    one planning call; ``full=True`` keeps everything, for writing and verifying.
    """

    def bullets(label: str, items: list[str], limit: int | None) -> list[str]:
        chosen = items if limit is None else items[:limit]
        if not chosen:
            return []
        return [f"  {label}:"] + [f"    - {item}" for item in chosen]

    limit = None if full else 6
    lines = [
        f"[{draft.segment_id}] {segment_label} ({page_range})",
        f"  Subject: {draft.chapter_title}",
        f"  In one line: {draft.one_line_summary}",
        f"  Difficulty: {draft.difficulty} | Density: {draft.density} | "
        f"Draft read recommendation: {draft.suggested_read_mode} | ~{draft.est_minutes} min",
    ]
    if full:
        lines.append(f"  Summary: {draft.summary}")
    lines += bullets("Core concepts", draft.core_concepts, limit)
    lines += bullets("Key facts", draft.key_facts, limit)
    lines += bullets("Formulas / APIs", draft.formulas_or_apis, limit)
    if full:
        lines += bullets("Worked examples", draft.worked_examples, None)
    lines += bullets("Practical knowledge", draft.practical_knowledge, limit)
    lines += bullets("Not directly actionable", draft.theory_only, limit)
    lines += bullets("Prerequisites", draft.prerequisites, limit)
    if draft.depends_on_segments:
        lines.append(f"  Builds on: {', '.join(draft.depends_on_segments)}")
    return "\n".join(lines)
