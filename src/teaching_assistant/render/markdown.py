"""Turn a finished :class:`StudyPack` into the Markdown documents."""

from __future__ import annotations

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
    StudyPack,
)

READ_MODE_MARK = {"study": "**STUDY**", "skim": "SKIM", "reference": "reference", "skip": "~~skip~~"}


def _minutes(total: int) -> str:
    if total < 60:
        return f"{total} min"
    hours, minutes = divmod(total, 60)
    return f"{hours}h {minutes:02d}m" if minutes else f"{hours}h"


def _bullets(items: list[str], prefix: str = "- ") -> str:
    return "\n".join(f"{prefix}{item}" for item in items) if items else "_none_"


# --------------------------------------------------------------------------


def start_here(pack: StudyPack) -> str:
    """The front page: what to read, what to skip, and in what order."""
    source, curriculum = pack.source, pack.curriculum
    segments = {s.id: s for s in source.segments}
    studied = [v for v in pack.verdicts if v.read_mode == "study"]
    skipped = [v for v in pack.verdicts if v.read_mode in ("skip", "reference")]
    total = sum(v.est_minutes for v in pack.verdicts if v.read_mode in ("study", "skim"))

    lines = [
        f"# Start here — {source.title}",
        "",
        f"> {curriculum.headline}" if curriculum else "",
        "",
        f"**Your goal:** {pack.goal}  ",
        f"**Built for:** a {pack.level} learner ({pack.profile})  ",
        f"**Source:** {source.title}"
        + (f" — {', '.join(source.authors)}" if source.authors else "")
        + (f" · {source.page_count} pages" if source.page_count else ""),
        "",
        "## The short version",
        "",
        curriculum.executive_summary if curriculum else "",
        "",
        f"Of **{len(pack.verdicts)} chapters**, **{len(studied)}** are worth studying properly "
        f"and **{len(skipped)}** you can leave alone. Planned time: **{_minutes(total)}**.",
        "",
    ]

    if curriculum and curriculum.prerequisites:
        lines += ["## Before you start", "", _bullets(curriculum.prerequisites), ""]

    lines += [
        "## Chapter triage",
        "",
        "The whole point of this table: only the **STUDY** rows earn a full read.",
        "",
        "| Chapter | Pages | Verdict | Job | Test | Time | Why |",
        "|---|---|---|---|---|---|---|",
    ]
    for verdict in pack.verdicts:
        segment = segments.get(verdict.segment_id)
        if segment is None:
            continue
        why = verdict.rationale.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {segment.label} | {segment.page_range} | {READ_MODE_MARK[verdict.read_mode]} | "
            f"{verdict.job_relevance}/5 | {verdict.assessment_relevance}/5 | "
            f"{verdict.est_minutes} min | {why} |"
        )
    lines.append("")

    focus = [
        f"- **{segments[v.segment_id].label}** — read {v.focus_pages}"
        for v in studied
        if v.segment_id in segments and v.focus_pages not in ("-", "")
    ]
    if focus:
        lines += ["### If you open the book, open it here", "", "\n".join(focus), ""]

    if curriculum:
        lines += ["## Your study sequence", ""]
        for module in curriculum.modules:
            covered = ", ".join(
                segments[sid].label for sid in module.segment_ids if sid in segments
            )
            lines += [
                f"**{module.order}. {module.title}** — {_minutes(module.est_minutes)}  ",
                f"{module.objective}  ",
                f"_Covers: {covered}_  ",
                f"_Build: {module.deliverable}_  ",
                f"→ [cheat sheet](cheatsheets/{module.order:02d}.md) · "
                f"[full guide](guides/{module.order:02d}.md) · "
                f"[deep dive](deep-dives/{module.order:02d}.md) · "
                f"[PDF](pdf/{module.order:02d}.pdf)",
                "",
            ]

        if curriculum.fast_track:
            lines += ["## Only have one evening?", "", _bullets(curriculum.fast_track, "1. " if False else "- "), ""]
        if curriculum.skip_guidance:
            lines += ["## What not to read", "", _bullets(curriculum.skip_guidance), ""]
        if curriculum.beyond_the_source:
            lines += [
                "## What this source will not give you",
                "",
                _bullets(curriculum.beyond_the_source),
                "",
            ]

    lines += [
        "## What is in this folder",
        "",
        "| Path | What it is |",
        "|---|---|",
        "| `cheatsheets/` | Bulleted cheat sheets — the print-and-pin layer |",
        "| `guides/` | Full study guides: concepts, worked examples, practice |",
        "| `deep-dives/` | In-depth explanatory summaries, written to replace the reading |",
        "| `pdf/` | The same material as labelled, bookmarked PDFs, one per module |",
        "| `test-prep/flashcards.csv` | Anki-ready, import with tags |",
        "| `test-prep/mock-exam.md` | Mock exam and interview questions |",
        "| `test-prep/answer-key.md` | Answer key for the mock exam |",
        "| `chapter-drafts/` | Per-chapter first drafts — the raw record everything was built from |",
        "| `coverage-report.md` | What the independent check found |",
        "",
    ]
    return "\n".join(line for line in lines if line is not None)


def syllabus(pack: StudyPack) -> str:
    curriculum = pack.curriculum
    if curriculum is None:
        return "# Syllabus\n\n_Not generated._"
    segments = {s.id: s for s in pack.source.segments}
    lines = [
        f"# Syllabus — {pack.source.title}",
        "",
        f"> {curriculum.headline}",
        "",
        curriculum.executive_summary,
        "",
        f"**Total planned time:** {_minutes(sum(m.est_minutes for m in curriculum.modules))}",
        "",
    ]
    if curriculum.prerequisites:
        lines += ["## Prerequisites", "", _bullets(curriculum.prerequisites), ""]
    for module in curriculum.modules:
        covered = ", ".join(segments[sid].label for sid in module.segment_ids if sid in segments)
        lines += [
            f"## Module {module.order}: {module.title}",
            "",
            f"**Objective.** {module.objective}",
            "",
            f"**Covers.** {covered}",
            "",
            f"**Time.** {_minutes(module.est_minutes)}",
            "",
            "**You will be able to:**",
            "",
            _bullets(module.outcomes),
            "",
            f"**Deliverable.** {module.deliverable}",
            "",
        ]
    if curriculum.fast_track:
        lines += ["## Fast track", "", _bullets(curriculum.fast_track), ""]
    if curriculum.skip_guidance:
        lines += ["## Skip guidance", "", _bullets(curriculum.skip_guidance), ""]
    if curriculum.beyond_the_source:
        lines += ["## Not covered by this source", "", _bullets(curriculum.beyond_the_source), ""]
    return "\n".join(lines)


def research_brief(brief: ResearchBrief | None) -> str:
    if brief is None:
        return "# Research brief\n\n_Research was disabled for this run._"
    sections = [
        ("What it is", brief.what_it_is),
        ("Reputation", brief.reputation),
    ]
    lines = [f"# Research brief", "", f"_Confidence: {brief.confidence}_", ""]
    for title, body in sections:
        lines += [f"## {title}", "", body, ""]
    for title, items in [
        ("Assumed background", brief.assumed_background),
        ("Widely valued parts", brief.high_value_parts),
        ("Widely skipped parts", brief.low_value_parts),
        ("Real-world uses", brief.real_world_uses),
        ("What gets assessed", brief.assessment_focus),
        ("Known errata and dated material", brief.known_errata),
        ("Companion resources", brief.companion_resources),
        ("Sources", brief.sources),
    ]:
        lines += [f"## {title}", "", _bullets(items), ""]
    return "\n".join(lines)


def cheat_sheet(guide: StudyGuide, module: Module, source: SourceDoc) -> str:
    segments = {s.id: s for s in source.segments}
    covered = ", ".join(segments[sid].label for sid in module.segment_ids if sid in segments)
    return "\n".join(
        [
            f"# Cheat sheet — {guide.title}",
            "",
            f"_Module {module.order} · {covered} · {_minutes(module.est_minutes)}_",
            "",
            f"**TL;DR.** {guide.tldr}",
            "",
            "## Core concepts",
            "",
            _bullets(guide.cheat_sheet),
            "",
            "## Gotchas",
            "",
            _bullets(guide.common_mistakes),
            "",
            "## Asked as",
            "",
            _bullets(guide.assessment_focus),
            "",
            "## Can you say yes to all of these?",
            "",
            _bullets([f"[ ] {item}" for item in guide.self_check]),
            "",
        ]
    )


def full_guide(guide: StudyGuide, module: Module, source: SourceDoc, coverage: CoverageReport | None) -> str:
    segments = {s.id: s for s in source.segments}
    covered = ", ".join(segments[sid].label for sid in module.segment_ids if sid in segments)
    lines = [
        f"# {guide.title}",
        "",
        f"_Module {module.order} · {covered} · {_minutes(module.est_minutes)}_",
        "",
        f"**TL;DR.** {guide.tldr}",
        "",
        f"**Why this module.** {guide.why_this_module}",
        "",
        "## What to read",
        "",
        _bullets(guide.read_this),
        "",
    ]
    if guide.prerequisites:
        lines += ["## Prerequisites", "", _bullets(guide.prerequisites), ""]
    lines += ["## Cheat sheet", "", _bullets(guide.cheat_sheet), "", "## Concepts", ""]
    for concept in guide.concepts:
        lines += [
            f"### {concept.name}",
            "",
            concept.plain_english,
            "",
            f"**Why it matters.** {concept.why_it_matters}",
            "",
        ]
        if concept.precise_form and concept.precise_form.strip() != "-":
            lines += [f"**Precisely.** {concept.precise_form}", ""]
        lines += ["**Example.**", "", concept.example, ""]
        if concept.pitfalls:
            lines += ["**Pitfalls.**", "", _bullets(concept.pitfalls), ""]
    lines += [
        "## Worked example",
        "",
        guide.worked_example,
        "",
        "## Using this at work",
        "",
        guide.practical_application,
        "",
        "## Common mistakes",
        "",
        _bullets(guide.common_mistakes),
        "",
        "## How this gets assessed",
        "",
        _bullets(guide.assessment_focus),
        "",
        "## Practice",
        "",
    ]
    for index, question in enumerate(guide.practice, start=1):
        lines += [
            f"### {index}. [{question.kind} · {question.difficulty}] ",
            "",
            question.question,
            "",
            "<details><summary>Answer</summary>",
            "",
            question.answer,
            "",
            "</details>",
            "",
        ]
    lines += ["## Self check", "", _bullets([f"[ ] {item}" for item in guide.self_check]), ""]
    if guide.going_deeper:
        lines += ["## Going deeper", "", _bullets(guide.going_deeper), ""]
    if coverage and coverage.verdict != "accept":
        lines += [
            "---",
            "",
            "> **Note from the automated check.** This module was not fully accepted by the "
            f"coverage audit (coverage {coverage.coverage_score}/100, practicality "
            f"{coverage.practicality_score}/100). Outstanding gaps:",
            "",
            _bullets(coverage.missing_concepts or [i.detail for i in coverage.issues]),
            "",
        ]
    return "\n".join(lines)


def deep_dive_doc(dive: DeepDive, module: Module, source: SourceDoc) -> str:
    segments = {s.id: s for s in source.segments}
    covered = ", ".join(segments[sid].label for sid in module.segment_ids if sid in segments)
    lines = [
        f"# {dive.title}",
        "",
        f"_In-depth summary · Module {module.order} · {covered}_",
        "",
        dive.body,
        "",
    ]
    if dive.figures_to_look_up:
        lines += ["## Worth opening the book for", "", _bullets(dive.figures_to_look_up), ""]
    return "\n".join(lines)


def chapter_draft_doc(draft: ChapterDraft, label: str, page_range: str) -> str:
    return "\n".join(
        [
            f"# {label}",
            "",
            f"_{page_range} · {draft.difficulty} · {draft.density} · draft recommendation: "
            f"{draft.suggested_read_mode} · ~{draft.est_minutes} min_",
            "",
            f"**In one line.** {draft.one_line_summary}",
            "",
            "## Summary",
            "",
            draft.summary,
            "",
            "## Core concepts",
            "",
            _bullets(draft.core_concepts),
            "",
            "## Key facts",
            "",
            _bullets(draft.key_facts),
            "",
            "## Formulas and APIs",
            "",
            _bullets(draft.formulas_or_apis),
            "",
            "## Worked examples",
            "",
            _bullets(draft.worked_examples),
            "",
            "## Practical knowledge",
            "",
            _bullets(draft.practical_knowledge),
            "",
            "## Theory only",
            "",
            _bullets(draft.theory_only),
            "",
            "## Prerequisites",
            "",
            _bullets(draft.prerequisites),
            "",
        ]
    )


def mock_exam(pack: StudyPack) -> tuple[str, str]:
    """Return (exam paper, answer key)."""
    modules = {m.order: m for m in (pack.curriculum.modules if pack.curriculum else [])}
    paper = [
        f"# Mock exam — {pack.source.title}",
        "",
        f"_Built for: {pack.goal}_",
        "",
        "Answer without notes. The key is in `answer-key.md`.",
        "",
    ]
    key = [f"# Answer key — {pack.source.title}", ""]
    number = 0
    for guide in sorted(pack.guides, key=lambda g: g.module_order):
        module = modules.get(guide.module_order)
        heading = f"## Module {guide.module_order}: {module.title if module else guide.title}"
        paper += [heading, ""]
        key += [heading, ""]
        for question in guide.practice:
            number += 1
            paper += [f"**Q{number}.** _[{question.kind} · {question.difficulty}]_ {question.question}", ""]
            key += [f"**Q{number}.** {question.question}", "", question.answer, ""]
    paper += ["---", "", f"_{number} questions._"]
    return "\n".join(paper), "\n".join(key)


def coverage_report(pack: StudyPack) -> str:
    modules = {m.order: m for m in (pack.curriculum.modules if pack.curriculum else [])}
    lines = [
        "# Coverage report",
        "",
        "An independent pass checked each module's material against the per-chapter first "
        "drafts, looking for content that was lost on the way. Modules below 100 were "
        "rewritten with these complaints in hand, up to the attempt limit.",
        "",
        "| Module | Coverage | Practicality | Verdict | Gaps |",
        "|---|---|---|---|---|",
    ]
    if not pack.coverage:
        return "# Coverage report\n\n_Verification was disabled for this run._"
    for report, guide in zip(pack.coverage, sorted(pack.guides, key=lambda g: g.module_order)):
        module = modules.get(guide.module_order)
        title = module.title if module else guide.title
        lines.append(
            f"| {guide.module_order}. {title} | {report.coverage_score}/100 | "
            f"{report.practicality_score}/100 | {report.verdict} | {len(report.missing_concepts)} |"
        )
    lines.append("")
    for report, guide in zip(pack.coverage, sorted(pack.guides, key=lambda g: g.module_order)):
        if report.verdict == "accept" and not report.missing_concepts:
            continue
        lines += [f"## Module {guide.module_order}: {guide.title}", ""]
        if report.missing_concepts:
            lines += ["**Not taught in the final material:**", "", _bullets(report.missing_concepts), ""]
        if report.issues:
            lines += ["**Issues:**", ""]
            lines += [f"- _{i.severity}/{i.kind}_ — {i.detail}" for i in report.issues]
            lines.append("")
    return "\n".join(lines)
