"""Write a finished :class:`StudyPack` out as files on disk."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

from teaching_assistant.config import Settings, slugify
from teaching_assistant.models import Module, StudyPack
from teaching_assistant.render import markdown as md
from teaching_assistant.render.catalog import write_pack_index, write_root_catalog
from teaching_assistant.render.pdf import write_pdf

log = logging.getLogger(__name__)

__all__ = ["write_outputs", "write_root_catalog"]


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _module_pdf_markdown(pack: StudyPack, module: Module, guide, dive) -> str:
    """Everything for one module, as one Markdown document for the PDF."""
    parts = [
        "## In one paragraph",
        "",
        guide.tldr,
        "",
        "## Why this module",
        "",
        guide.why_this_module,
        "",
        "## What to read in the original",
        "",
        md._bullets(guide.read_this),
        "",
    ]
    if guide.prerequisites:
        parts += ["## Before you start", "", md._bullets(guide.prerequisites), ""]
    parts += ["## Cheat sheet", "", md._bullets(guide.cheat_sheet), ""]
    if dive is not None:
        parts += ["## In depth", "", dive.body, ""]
        if dive.figures_to_look_up:
            parts += ["### Worth opening the book for", "", md._bullets(dive.figures_to_look_up), ""]
    parts += ["## Concepts in detail", ""]
    for concept in guide.concepts:
        parts += [f"### {concept.name}", "", concept.plain_english, "",
                  f"**Why it matters.** {concept.why_it_matters}", ""]
        if concept.precise_form and concept.precise_form.strip() != "-":
            parts += [f"**Precisely.** {concept.precise_form}", ""]
        parts += ["**Example.**", "", concept.example, ""]
        if concept.pitfalls:
            parts += ["**Pitfalls.**", "", md._bullets(concept.pitfalls), ""]
    parts += [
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
        md._bullets(guide.common_mistakes),
        "",
        "## How this gets assessed",
        "",
        md._bullets(guide.assessment_focus),
        "",
        "## Practice questions",
        "",
    ]
    for index, question in enumerate(guide.practice, start=1):
        parts += [f"**Q{index}.** _[{question.kind} · {question.difficulty}]_ {question.question}", ""]
    parts += ["## Answers", ""]
    for index, question in enumerate(guide.practice, start=1):
        parts += [f"**Q{index}.** {question.answer}", ""]
    parts += ["## Self check", "", md._bullets([f"[ ] {item}" for item in guide.self_check]), ""]
    if guide.going_deeper:
        parts += ["## Going deeper", "", md._bullets(guide.going_deeper), ""]
    return "\n".join(parts)


def _flashcards_csv(pack: StudyPack, path: Path) -> Path:
    """Anki-ready CSV: import directives, then front/back/tags rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    source_tag = slugify(pack.source.title, 40)
    with path.open("w", encoding="utf-8", newline="") as handle:
        # Anki 2.1.55+ reads these directives and configures the import itself.
        handle.write("#separator:Comma\n#html:false\n#notetype:Basic\n#tags column:3\n")
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL)
        for guide in sorted(pack.guides, key=lambda g: g.module_order):
            for card in guide.flashcards:
                tags = f"{source_tag} module-{guide.module_order:02d} {slugify(card.tag, 30)}"
                writer.writerow([card.front, card.back, tags])
    return path


def write_outputs(pack: StudyPack, out_dir: Path, settings: Settings) -> dict[str, object]:
    """Write every artifact for one study pack. Returns a manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    modules = {m.order: m for m in (pack.curriculum.modules if pack.curriculum else [])}
    segments = {s.id: s for s in pack.source.segments}
    written: list[str] = []

    def record(path: Path) -> None:
        written.append(str(path.relative_to(out_dir)))

    record(_write(out_dir / "00-START-HERE.md", md.start_here(pack)))
    record(_write(out_dir / "syllabus.md", md.syllabus(pack)))
    record(_write(out_dir / "research-brief.md", md.research_brief(pack.research)))
    record(_write(out_dir / "coverage-report.md", md.coverage_report(pack)))

    for draft in pack.drafts:
        segment = segments.get(draft.segment_id)
        if segment is None:
            continue
        name = f"{draft.segment_id}-{slugify(segment.title, 40)}.md"
        record(_write(out_dir / "chapter-drafts" / name, md.chapter_draft_doc(draft, segment.label, segment.page_range)))

    coverage_by_module = {}
    for report, guide in zip(pack.coverage, sorted(pack.guides, key=lambda g: g.module_order)):
        coverage_by_module[guide.module_order] = report

    module_pdfs: list[tuple[int, str, Path]] = []
    for guide in sorted(pack.guides, key=lambda g: g.module_order):
        module = modules.get(guide.module_order)
        if module is None:
            continue
        stem = f"{module.order:02d}"
        dive = pack.deep_dive_for(module.order)
        report = coverage_by_module.get(module.order)

        record(_write(out_dir / "cheatsheets" / f"{stem}.md", md.cheat_sheet(guide, module, pack.source)))
        record(_write(out_dir / "guides" / f"{stem}.md", md.full_guide(guide, module, pack.source, report)))
        if dive is not None:
            record(_write(out_dir / "deep-dives" / f"{stem}.md", md.deep_dive_doc(dive, module, pack.source)))

        if settings.pdf:
            covered = ", ".join(segments[sid].label for sid in module.segment_ids if sid in segments)
            pages = "; ".join(
                segments[sid].page_range for sid in module.segment_ids if sid in segments
            )
            read_hint = guide.read_this[0] if guide.read_this else ""
            path = out_dir / "pdf" / f"{stem}.pdf"
            try:
                write_pdf(
                    path,
                    title=guide.title,
                    markdown_text=_module_pdf_markdown(pack, module, guide, dive),
                    label=f"Module {module.order}",
                    subtitle=pack.source.title,
                    meta=[
                        ("Covers", covered),
                        ("Pages", pages),
                        ("Time", md._minutes(module.est_minutes)),
                        ("Objective", module.objective),
                        ("Build", module.deliverable),
                        ("Reading", read_hint),
                    ],
                    footer=f"Module {module.order} — {guide.title}",
                )
                record(path)
                module_pdfs.append((module.order, guide.title, path))
            except Exception as exc:  # noqa: BLE001 - a PDF failure must not lose the markdown
                log.error("could not render PDF for module %d: %s", module.order, exc)

    paper, key = md.mock_exam(pack)
    record(_write(out_dir / "test-prep" / "mock-exam.md", paper))
    record(_write(out_dir / "test-prep" / "answer-key.md", key))
    record(_flashcards_csv(pack, out_dir / "test-prep" / "flashcards.csv"))

    if settings.pdf:
        try:
            combined = [("Start here", md.start_here(pack)), ("Syllabus", md.syllabus(pack))]
            for guide in sorted(pack.guides, key=lambda g: g.module_order):
                module = modules.get(guide.module_order)
                if module:
                    combined.append(
                        (
                            f"Module {module.order}: {guide.title}",
                            _module_pdf_markdown(pack, module, guide, pack.deep_dive_for(module.order)),
                        )
                    )
            combined.append(("Mock exam", paper))
            combined.append(("Answer key", key))
            path = out_dir / "pdf" / f"00-{slugify(pack.source.title, 40)}-study-pack.pdf"
            write_pdf(
                path,
                title=pack.source.title,
                markdown_text="\n\n".join(f"# {t}\n\n{b}" for t, b in combined),
                label="Complete study pack",
                subtitle=", ".join(pack.source.authors) if pack.source.authors else "",
                meta=[
                    ("Goal", pack.goal),
                    ("Modules", str(len(pack.guides))),
                    ("Generated", pack.generated_at),
                ],
                footer=pack.source.title,
            )
            record(path)
        except Exception as exc:  # noqa: BLE001
            log.error("could not render the combined PDF: %s", exc)

    record(_write(out_dir / "data" / "studypack.json", pack.model_dump_json(indent=2)))
    record(write_pack_index(pack, out_dir, module_pdfs))

    manifest = {
        "title": pack.source.title,
        "goal": pack.goal,
        "generated_at": pack.generated_at,
        "modules": len(pack.guides),
        "chapters": len(pack.source.segments),
        "flashcards": sum(len(g.flashcards) for g in pack.guides),
        "questions": sum(len(g.practice) for g in pack.guides),
        "models": pack.models_used,
        "files": sorted(written),
    }
    _write(out_dir / "data" / "manifest.json", json.dumps(manifest, indent=2))
    return manifest
