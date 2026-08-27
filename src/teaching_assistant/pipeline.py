"""End-to-end orchestration.

    acquire -> extract & chunk by chapter -> research
            -> first draft per chapter          (stage 1)
            -> triage + syllabus                (stage 2)
            -> study material + independent audit (stages 3-4)
            -> render

Every stage writes its result to ``<out>/.cache``. A run that dies halfway -
network drop, rate limit, machine reboot - resumes from the last completed
stage instead of paying for the whole book again. That matters most for the
per-chapter drafts, which are the expensive part: each is cached individually,
so a failure on chapter 30 does not re-read chapters 1-29.
"""

from __future__ import annotations

import hashlib
import json
import os
import logging
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field

from teaching_assistant.config import Settings, slugify
from teaching_assistant.drafts import draft_all_chapters
from teaching_assistant.guides import ModuleMaterial, build_all_modules
from teaching_assistant.ingest import acquire, build_source_doc, extract
from teaching_assistant.ingest.acquire import source_fingerprint
from teaching_assistant.llm import FatalLLMError, build_brain
from teaching_assistant.models import (
    ChapterDraft,
    CoverageReport,
    Curriculum,
    DeepDive,
    ResearchBrief,
    SegmentVerdict,
    SourceDoc,
    StudyGuide,
    StudyPack,
)
from teaching_assistant.planner import design_curriculum, triage
from teaching_assistant.render import write_outputs, write_root_catalog
from teaching_assistant.research import research_source

log = logging.getLogger(__name__)

Progress = Callable[[str, str], None]

# Bumped whenever a change alters what the cached stages would contain - chapter
# detection, schemas, prompts. Without it, upgrading leaves a user resuming onto
# output the new code would never have produced, which is worse than no cache.
CACHE_VERSION = 2


# Small containers so cached lists round-trip through JSON like every other model.


class _VerdictList(BaseModel):
    items: list[SegmentVerdict] = Field(default_factory=list)


class _ModuleBundle(BaseModel):
    guide: StudyGuide
    deep_dive: DeepDive | None = None
    coverage: CoverageReport | None = None
    attempts: int = 1
    accepted: bool = False



@dataclass
class PipelineResult:
    pack: StudyPack
    out_dir: Path
    manifest: dict
    seconds: float


class _Cache:
    """A directory of JSON files, one per completed stage."""

    def __init__(self, root: Path, enabled: bool = True) -> None:
        self.root = root
        self.enabled = enabled
        root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / f"{name}.json"

    def load(self, name: str, schema):
        if not self.enabled:
            return None
        path = self.path(name)
        if not path.exists():
            return None
        try:
            return schema.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - a stale cache entry is not fatal
            log.warning("ignoring unreadable cache entry %s: %s", path.name, exc)
            return None

    def save(self, name: str, model) -> None:
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(model.model_dump_json(indent=2), encoding="utf-8")

    def load_many(self, subdir: str, schema) -> dict[str, object]:
        if not self.enabled:
            return {}
        directory = self.root / subdir
        if not directory.is_dir():
            return {}
        found = {}
        for path in sorted(directory.glob("*.json")):
            try:
                found[path.stem] = schema.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
        return found

    def save_one(self, subdir: str, key: str, model) -> None:
        directory = self.root / subdir
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{key}.json").write_text(model.model_dump_json(indent=2), encoding="utf-8")


def estimate_requests(doc: SourceDoc, settings: Settings) -> tuple[int, int]:
    """Roughly how many model calls this book will take, as (best case, typical).

    Worth knowing before starting: free tiers are often capped per day, and
    finding that out at chapter 12 wastes the whole allowance.
    """
    from teaching_assistant.llm import DEFAULT_PROVIDER, PROVIDERS, chapter_budget, parse_model_spec

    try:
        provider, _ = parse_model_spec(settings.writer_model, os.environ.get("TA_PROVIDER", DEFAULT_PROVIDER))
    except Exception:  # noqa: BLE001 - estimation must never block a run
        provider = PROVIDERS[DEFAULT_PROVIDER]
    single_call_chars, chunk_chars = chapter_budget(provider)

    drafts = 0
    for segment in doc.segments:
        length = segment.char_end - segment.char_start
        if length <= single_call_chars:
            drafts += 1
        else:
            # Sliced chapters cost one call per slice plus one to merge them.
            drafts += -(-length // chunk_chars) + 1

    modules = max(3, len(doc.segments) // 3)
    if settings.max_guides:
        modules = min(modules, settings.max_guides)

    per_module = 2 + (1 if settings.verify else 0)  # guide + deep dive + audit
    overhead = (1 if settings.research else 0) + 2  # research + triage + syllabus

    best = overhead + drafts + modules * per_module
    # A typical run has the audit reject a minority of modules once.
    typical = best + (modules // 3) * per_module if settings.verify else best
    return best, typical


def _noop(stage: str, message: str) -> None:
    log.info("[%s] %s", stage, message)


def _work_key(source: str) -> str:
    return hashlib.sha1(source.strip().encode("utf-8")).hexdigest()[:12]


def run(source: str, settings: Settings, progress: Progress | None = None) -> PipelineResult:
    """Run the whole pipeline for one source and write its outputs."""
    say = progress or _noop
    started = time.monotonic()

    # -- acquire ----------------------------------------------------------
    work = settings.output_dir / ".work" / _work_key(source)
    work.mkdir(parents=True, exist_ok=True)
    say("acquire", f"resolving {source}")
    acquired = acquire(source, work / "download")
    fingerprint = source_fingerprint(acquired.path)
    say("acquire", f"got {acquired.path.name}")

    # -- extract & chunk by chapter ---------------------------------------
    ingest_cache = _Cache(work, enabled=not settings.force)
    stamp = work / "fingerprint.txt"
    current_stamp = f"{fingerprint}:v{CACHE_VERSION}"
    stale = stamp.exists() and stamp.read_text().strip() != current_stamp
    if stale:
        # Either the file changed or this version chunks it differently; in both
        # cases nothing cached for it can be trusted.
        log.info("source or pipeline version changed, re-reading from scratch")
        for path in work.glob("*.json"):
            path.unlink()
    stamp.write_text(current_stamp)

    text_path = work / "text.txt"
    doc = ingest_cache.load("source_doc", SourceDoc)
    if doc is None or not text_path.exists():
        say("extract", f"reading {acquired.path.name}")
        raw = extract(acquired.path)
        doc = build_source_doc(
            raw,
            origin=acquired.origin,
            sha256=fingerprint,
            kind_hint=acquired.kind,
            filename_hint=acquired.path.stem,
        )
        text_path.write_text(raw.text, encoding="utf-8")
        ingest_cache.save("source_doc", doc)
    full_text = text_path.read_text(encoding="utf-8")
    say(
        "extract",
        f"{doc.title} — {len(doc.segments)} chapters, {doc.word_count:,} words "
        f"(structure via {doc.outline_source})",
    )
    best, typical = estimate_requests(doc, settings)
    say("extract", f"this will take roughly {best}-{typical} model requests")

    # -- output location ---------------------------------------------------
    out_dir = settings.output_dir / slugify(doc.title)
    if settings.force and out_dir.exists():
        shutil.rmtree(out_dir / ".cache", ignore_errors=True)

    # Chapter ids are positional, so a re-chunk makes every cached draft and
    # module refer to something else. Discard them rather than mixing.
    version_stamp = out_dir / ".cache" / "version.txt"
    if stale or (version_stamp.exists() and version_stamp.read_text().strip() != str(CACHE_VERSION)):
        log.info("discarding cached drafts and modules built by an older version")
        shutil.rmtree(out_dir / ".cache", ignore_errors=True)
    version_stamp.parent.mkdir(parents=True, exist_ok=True)
    version_stamp.write_text(str(CACHE_VERSION))

    cache = _Cache(out_dir / ".cache", enabled=not settings.force)

    brain = build_brain(settings)

    # -- research ----------------------------------------------------------
    research: ResearchBrief | None = None
    if settings.research:
        research = cache.load("research", ResearchBrief)
        if research is None:
            say("research", "looking up what this work is known for")
            try:
                research = research_source(brain, settings, doc)
                cache.save("research", research)
            except FatalLLMError:
                # Research is optional; a provider that refuses everything is not.
                raise
            except Exception as exc:  # noqa: BLE001 - research is an enhancement, not a gate
                log.error("research failed, continuing without it: %s", exc)
                research = None
        if research:
            say("research", f"brief ready (confidence: {research.confidence})")

    # -- stage 1: a first draft of every chapter ---------------------------
    cached_drafts = {k: v for k, v in cache.load_many("drafts", ChapterDraft).items()}
    say("drafts", f"reading {len(doc.segments)} chapters ({len(cached_drafts)} cached)")
    done = 0

    def on_draft(draft: ChapterDraft) -> None:
        nonlocal done
        done += 1
        cache.save_one("drafts", draft.segment_id, draft)
        say("drafts", f"{done}/{len(doc.segments) - len(cached_drafts)} — {draft.chapter_title[:60]}")

    drafts = draft_all_chapters(
        brain, settings, doc, full_text, research,
        on_done=on_draft, already_done=cached_drafts,
    )
    if not drafts:
        raise RuntimeError("no chapters could be drafted; nothing to build a curriculum from")
    say("drafts", f"{len(drafts)} chapter drafts ready")

    # -- stage 2: triage and syllabus --------------------------------------
    verdicts_model = cache.load("verdicts", _VerdictList)
    if verdicts_model is None:
        say("triage", "deciding what is worth reading")
        verdicts = triage(brain, settings, doc, drafts, research)
        cache.save("verdicts", _VerdictList(items=verdicts))
    else:
        verdicts = verdicts_model.items
    counts: dict[str, int] = {}
    for verdict in verdicts:
        counts[verdict.read_mode] = counts.get(verdict.read_mode, 0) + 1
    say("triage", ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))

    curriculum = cache.load("curriculum", Curriculum)
    if curriculum is None:
        say("syllabus", "designing the module sequence")
        curriculum = design_curriculum(brain, settings, doc, drafts, verdicts, research)
        cache.save("curriculum", curriculum)
    say("syllabus", f"{len(curriculum.modules)} modules")

    # -- stages 3-4: material, audited ------------------------------------
    cached_modules: dict[int, ModuleMaterial] = {}
    for key, stored in _Cache(out_dir / ".cache", enabled=not settings.force).load_many(
        "modules", _ModuleBundle
    ).items():
        try:
            cached_modules[int(key)] = ModuleMaterial(
                guide=stored.guide, deep_dive=stored.deep_dive, coverage=stored.coverage,
                attempts=stored.attempts, accepted=stored.accepted,
            )
        except Exception:  # noqa: BLE001
            continue

    planned = len(curriculum.modules) if not settings.max_guides else min(settings.max_guides, len(curriculum.modules))
    say("write", f"building {planned} modules ({len(cached_modules)} cached)")

    def on_module(module, material: ModuleMaterial) -> None:
        cache.save_one(
            "modules",
            str(module.order),
            _ModuleBundle(
                guide=material.guide, deep_dive=material.deep_dive, coverage=material.coverage,
                attempts=material.attempts, accepted=material.accepted,
            ),
        )
        status = "accepted" if material.accepted else "kept with gaps"
        score = f", coverage {material.coverage.coverage_score}/100" if material.coverage else ""
        say("write", f"module {module.order} {status} after {material.attempts} attempt(s){score}")

    materials = build_all_modules(
        brain, settings, doc, curriculum, drafts, verdicts, research, full_text,
        on_done=on_module, already_done=cached_modules,
    )

    # -- assemble & render -------------------------------------------------
    pack = StudyPack(
        source=doc,
        goal=settings.goal,
        profile=settings.profile,
        level=settings.level,
        research=research,
        drafts=drafts,
        verdicts=verdicts,
        curriculum=curriculum,
        guides=[m.guide for m in materials],
        deep_dives=[m.deep_dive for m in materials if m.deep_dive is not None],
        coverage=[m.coverage for m in materials if m.coverage is not None],
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        models_used=brain.models_used(),
    )

    say("render", f"writing to {out_dir}")
    manifest = write_outputs(pack, out_dir, settings)
    write_root_catalog(settings.output_dir)

    elapsed = time.monotonic() - started
    say("done", f"{manifest['modules']} modules, {manifest['flashcards']} cards in {elapsed:.0f}s")
    return PipelineResult(pack=pack, out_dir=out_dir, manifest=manifest, seconds=elapsed)

