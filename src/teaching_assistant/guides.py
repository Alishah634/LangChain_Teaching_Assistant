"""Stage 3: write each module's study material, then fix what the audit finds.

Per module the writer sees three things: the full first drafts of its chapters,
the raw chapter text (context permitting, so wording and numbers stay exact),
and the triage decisions. It produces the cheat-sheet-and-drills guide and the
in-depth explanatory summary as two separate calls, so neither is squeezed by
the other's token budget.

Each attempt is then audited by :mod:`teaching_assistant.verify`. If the audit
says `revise`, the material is rewritten with the auditor's specific complaints
in hand, up to ``settings.max_attempts``. If no attempt is ever accepted, the
best-scoring one is kept and its outstanding issues are reported in the output
rather than hidden.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from teaching_assistant.config import Settings
from teaching_assistant.llm import FatalLLMError, cached_system
from teaching_assistant.models import (
    ChapterDraft,
    CoverageReport,
    Curriculum,
    DeepDive,
    Module,
    ResearchBrief,
    SegmentVerdict,
    SourceDoc,
    StudyGuide,
)
from teaching_assistant.prompts import draft_digest, stable_system
from teaching_assistant.verify import verify_module

log = logging.getLogger(__name__)

# How much raw source text to hand the writer alongside the drafts.
RAW_TEXT_BUDGET = 220_000

GUIDE_TASK = """\
Write the study material for this module.

You have the first-draft records of its chapters and, where it fits, the chapter
text itself. Between them they are the whole truth about this module; the learner
will read what you write and not the book.

Two things carry the most weight:

`cheat_sheet` is what the learner prints and keeps. Every line must carry
information they could be tested on or act on. "Quorum: R+W>N gives
read-your-writes" is a line; "Understand quorums" is not. Cover the module's whole
surface here - concepts, formulas, thresholds, commands, rules of thumb.

`worked_example` is where the module is proved. One substantial example that puts
several concepts together and runs to a real result. Show the numbers or the code.
A toy example that could not appear in real work is a wasted section.

`practice` becomes their mock exam, so every question must be answerable from this
material alone, and every answer must show the reasoning, not just the conclusion.
Include interview-shaped questions, not only recall.

Teach the material. Never write about what the chapter says.
"""

DEEP_DIVE_TASK = """\
Now write the in-depth explanatory summary for this module - the document the
learner reads INSTEAD of the chapters it covers. It is rendered to its own
labelled PDF, so it must stand completely on its own.

Build an argument rather than a list: introduce the problem the module's ideas
exist to solve, develop them in an order where each one earns its place, and show
what goes wrong without each. Use `## ` headings, prose, worked numbers, fenced
code blocks and named real-world examples.

This is the long-form companion to the cheat sheet you just wrote, not a repeat
of it. Where the cheat sheet states a fact, here you explain why it is true and
when it stops being true.

Do not open with a title heading; one is added when the PDF is rendered.
"""

REVISION_HEADER = """\
Your previous attempt was audited against the chapter drafts and rejected. The
audit is below.

Rewrite the material in full - do not patch it. Fix every issue named, and keep
what the audit already credited as covered.
"""


@dataclass
class ModuleMaterial:
    """One module's finished material plus the audit that let it through."""

    guide: StudyGuide
    deep_dive: DeepDive | None
    coverage: CoverageReport | None
    attempts: int
    accepted: bool


def _module_drafts(module: Module, drafts: list[ChapterDraft]) -> list[ChapterDraft]:
    wanted = set(module.segment_ids)
    return [d for d in drafts if d.segment_id in wanted]


def _module_context(
    source: SourceDoc,
    module: Module,
    drafts: list[ChapterDraft],
    verdicts: list[SegmentVerdict],
    full_text: str,
) -> str:
    lookup = {s.id: s for s in source.segments}
    verdict_lookup = {v.segment_id: v for v in verdicts}

    parts = [
        f"MODULE {module.order}: {module.title}",
        f"Objective: {module.objective}",
        f"Intended outcomes:\n" + "\n".join(f"- {o}" for o in module.outcomes),
        f"Deliverable the learner produces: {module.deliverable}",
        f"Time budget: ~{module.est_minutes} minutes",
        "",
        "How the plan says these chapters should be read:",
    ]
    for segment_id in module.segment_ids:
        verdict = verdict_lookup.get(segment_id)
        segment = lookup.get(segment_id)
        if verdict and segment:
            parts.append(
                f"- {segment.label} ({segment.page_range}): {verdict.read_mode.upper()}, "
                f"focus {verdict.focus_pages} - {verdict.rationale}"
            )

    parts += ["", "===== CHAPTER FIRST DRAFTS (complete record of what these chapters contain) ====="]
    for draft in _module_drafts(module, drafts):
        segment = lookup.get(draft.segment_id)
        if segment:
            parts.append(draft_digest(draft, segment.label, segment.page_range, full=True))

    # The raw text is included when it fits, so quotes, numbers and API names stay
    # exact rather than surviving only as paraphrase in the drafts.
    budget = RAW_TEXT_BUDGET
    raw_parts: list[str] = []
    for segment_id in module.segment_ids:
        segment = lookup.get(segment_id)
        if segment is None or budget <= 0:
            continue
        body = full_text[segment.char_start : segment.char_end].strip()
        if len(body) > budget:
            body = body[:budget] + "\n[... chapter text truncated; the draft above covers the remainder ...]"
        budget -= len(body)
        raw_parts.append(f"----- {segment.label} ({segment.page_range}) -----\n{body}")
    if raw_parts:
        parts += ["", "===== CHAPTER TEXT ====="] + raw_parts

    return "\n".join(parts)


def _audit_feedback(report: CoverageReport) -> str:
    lines = [
        REVISION_HEADER,
        f"Coverage score: {report.coverage_score}/100 | Practicality score: {report.practicality_score}/100",
    ]
    if report.missing_concepts:
        lines += ["", "TAUGHT NOWHERE IN YOUR MATERIAL (each of these must be fixed):"]
        lines += [f"- {concept}" for concept in report.missing_concepts]
    if report.issues:
        lines += ["", "ISSUES:"]
        for issue in report.issues:
            lines.append(f"- [{issue.severity}/{issue.kind}] {issue.detail}\n  Fix: {issue.fix}")
    if report.covered_concepts:
        lines += ["", "Already covered - keep these:"]
        lines += [f"- {concept}" for concept in report.covered_concepts[:30]]
    return "\n".join(lines)


def build_module(
    brain,
    settings: Settings,
    source: SourceDoc,
    module: Module,
    drafts: list[ChapterDraft],
    verdicts: list[SegmentVerdict],
    research: ResearchBrief | None,
    full_text: str,
) -> ModuleMaterial:
    """Write, audit and if necessary rewrite one module's material."""
    system = cached_system(
        stable_system(settings, source, research),
        "You are on stage 3: writing the study material for one module.",
    )
    context = _module_context(source, module, drafts, verdicts, full_text)
    module_drafts = _module_drafts(module, drafts)

    best: ModuleMaterial | None = None
    feedback = ""

    for attempt in range(1, settings.max_attempts + 1):
        guide = brain.structured(
            StudyGuide,
            system=system,
            user=f"{GUIDE_TASK}\n\n{feedback}\n\n===== MODULE BRIEF =====\n{context}",
            role="writer",
        )
        guide.module_order = module.order
        guide.title = guide.title or module.title

        deep_dive = brain.structured(
            DeepDive,
            system=system,
            user=(
                f"{DEEP_DIVE_TASK}\n\n{feedback}\n\n===== MODULE BRIEF =====\n{context}\n\n"
                "===== THE CHEAT SHEET YOU JUST WROTE (do not simply restate it) =====\n"
                + "\n".join(f"- {line}" for line in guide.cheat_sheet)
            ),
            role="writer",
        )
        deep_dive.module_order = module.order
        deep_dive.title = deep_dive.title or module.title

        if not settings.verify:
            return ModuleMaterial(guide=guide, deep_dive=deep_dive, coverage=None, attempts=attempt, accepted=True)

        try:
            report = verify_module(brain, settings, source, module, module_drafts, guide, deep_dive)
        except FatalLLMError:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed audit must not discard good material
            log.warning("module %d: audit failed (%s); keeping the material unaudited", module.order, exc)
            return ModuleMaterial(guide=guide, deep_dive=deep_dive, coverage=None, attempts=attempt, accepted=False)

        candidate = ModuleMaterial(
            guide=guide,
            deep_dive=deep_dive,
            coverage=report,
            attempts=attempt,
            accepted=report.verdict == "accept",
        )
        score = report.coverage_score + report.practicality_score
        best_score = -1 if best is None or best.coverage is None else (
            best.coverage.coverage_score + best.coverage.practicality_score
        )
        if best is None or score > best_score:
            best = candidate

        log.info(
            "module %d attempt %d/%d: coverage %d, practicality %d -> %s",
            module.order, attempt, settings.max_attempts,
            report.coverage_score, report.practicality_score, report.verdict,
        )
        if candidate.accepted:
            return candidate
        if attempt < settings.max_attempts:
            feedback = _audit_feedback(report)

    log.warning(
        "module %d was never accepted after %d attempts; keeping the best version and reporting its gaps",
        module.order, settings.max_attempts,
    )
    assert best is not None
    return best


def build_all_modules(
    brain,
    settings: Settings,
    source: SourceDoc,
    curriculum: Curriculum,
    drafts: list[ChapterDraft],
    verdicts: list[SegmentVerdict],
    research: ResearchBrief | None,
    full_text: str,
    on_done=None,
    already_done: dict[int, ModuleMaterial] | None = None,
) -> list[ModuleMaterial]:
    """Build every module, in parallel, resuming from anything already cached."""
    done: dict[int, ModuleMaterial] = dict(already_done or {})
    modules = curriculum.modules
    if settings.max_guides:
        modules = modules[: settings.max_guides]
    todo = [m for m in modules if m.order not in done]

    if todo:
        log.info("writing %d modules (%d already cached)", len(todo), len(done))
        with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
            futures = {
                pool.submit(
                    build_module, brain, settings, source, module, drafts, verdicts, research, full_text
                ): module
                for module in todo
            }
            for future in as_completed(futures):
                module = futures[future]
                try:
                    material = future.result()
                except FatalLLMError:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                except Exception as exc:  # noqa: BLE001 - one bad module must not lose the rest
                    log.error("failed to build module %d (%s): %s", module.order, module.title, exc)
                    continue
                done[module.order] = material
                if on_done:
                    on_done(module, material)

    return [done[m.order] for m in modules if m.order in done]
