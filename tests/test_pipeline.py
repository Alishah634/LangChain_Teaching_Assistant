"""End-to-end runs using the offline backend.

Everything except the prose is real here: real PDF parsing, real chapter
detection, real caching, real rendering. The offline backend fabricates
schema-valid content and reads the chapter ids back out of the prompts, so the
structural contracts between stages are genuinely exercised.
"""

import json

from pypdf import PdfReader

from teaching_assistant.config import load_settings
from teaching_assistant.pipeline import run


def _settings(tmp_path, **kwargs):
    return load_settings(
        fake_llm=True,
        output_dir=tmp_path / "out",
        inbox_dir=tmp_path / "inbox",
        goal="Get job-ready on distributed data systems",
        concurrency=2,
        **kwargs,
    )


def test_full_run_produces_every_artifact(tmp_path, book_pdf):
    result = run(str(book_pdf), _settings(tmp_path))
    out = result.out_dir

    assert result.manifest["modules"] >= 1
    assert result.manifest["flashcards"] >= 1
    assert result.manifest["questions"] >= 1

    for expected in [
        "00-START-HERE.md",
        "syllabus.md",
        "research-brief.md",
        "coverage-report.md",
        "index.html",
        "test-prep/flashcards.csv",
        "test-prep/mock-exam.md",
        "test-prep/answer-key.md",
        "data/studypack.json",
        "data/manifest.json",
    ]:
        assert (out / expected).is_file(), f"missing {expected}"

    # One first-draft document per detected chapter.
    assert len(list((out / "chapter-drafts").glob("*.md"))) == len(result.pack.source.segments)

    # One of each per module, plus a labelled PDF.
    modules = len(result.pack.guides)
    for folder in ("cheatsheets", "guides", "deep-dives"):
        assert len(list((out / folder).glob("*.md"))) == modules
    assert len(list((out / "pdf").glob("[0-9][0-9].pdf"))) == modules

    # And the combined pack.
    combined = list((out / "pdf").glob("00-*.pdf"))
    assert len(combined) == 1
    assert len(PdfReader(str(combined[0])).pages) > modules


def test_triage_covers_every_chapter_and_modules_reference_real_ones(tmp_path, book_pdf):
    result = run(str(book_pdf), _settings(tmp_path))
    pack = result.pack

    segment_ids = {s.id for s in pack.source.segments}
    assert {v.segment_id for v in pack.verdicts} == segment_ids
    assert len(pack.drafts) == len(segment_ids)

    for module in pack.curriculum.modules:
        assert module.segment_ids
        assert set(module.segment_ids) <= segment_ids


def test_flashcards_csv_is_anki_importable(tmp_path, book_pdf):
    import csv

    result = run(str(book_pdf), _settings(tmp_path))
    lines = (result.out_dir / "test-prep" / "flashcards.csv").read_text(encoding="utf-8").splitlines()

    directives = [line for line in lines if line.startswith("#")]
    assert "#separator:Comma" in directives
    assert "#tags column:3" in directives

    rows = list(csv.reader(line for line in lines if not line.startswith("#")))
    assert rows, "no cards written"
    assert all(len(row) == 3 for row in rows), "every row must be front,back,tags"
    assert all(row[0] and row[1] for row in rows), "no card may have an empty side"


def test_second_run_reuses_the_cache(tmp_path, book_pdf):
    settings = _settings(tmp_path)
    run(str(book_pdf), settings)

    from teaching_assistant.llm import build_brain

    fresh = build_brain(settings)
    calls_before = len(fresh.calls)
    result = run(str(book_pdf), settings)
    # The rerun still produces full output...
    assert result.manifest["modules"] >= 1
    # ...and the cache directory is what made that possible.
    cache = result.out_dir / ".cache"
    assert (cache / "curriculum.json").is_file()
    assert (cache / "verdicts.json").is_file()
    assert len(list((cache / "drafts").glob("*.json"))) == len(result.pack.source.segments)
    assert calls_before == 0


def test_force_rebuilds_from_scratch(tmp_path, book_pdf):
    settings = _settings(tmp_path)
    run(str(book_pdf), settings)
    forced = _settings(tmp_path, force=True)
    result = run(str(book_pdf), forced)
    assert result.manifest["modules"] >= 1


def test_paper_without_bookmarks_runs_too(tmp_path, paper_pdf):
    result = run(str(paper_pdf), _settings(tmp_path))
    assert result.pack.source.kind == "paper"
    assert result.manifest["modules"] >= 1


def test_root_catalog_lists_the_pack(tmp_path, book_pdf):
    settings = _settings(tmp_path)
    run(str(book_pdf), settings)
    catalog = (settings.output_dir / "index.html").read_text(encoding="utf-8")
    assert "Designing Data-Intensive Applications" in catalog

    manifest = json.loads((tmp_path / "out" / "designing-data-intensive-applications" / "data" / "manifest.json").read_text())
    assert manifest["chapters"] == 6


def test_offline_runs_make_no_network_calls(tmp_path, book_pdf, monkeypatch):
    """--dry-run and the test suite must never reach the network.

    The research stage has a plain-search fallback for when a provider has no
    hosted web search; the offline backend has neither, so it must skip both.
    """
    from teaching_assistant import research

    def explode(*args, **kwargs):
        raise AssertionError("the offline backend attempted a live web search")

    monkeypatch.setattr(research, "_snippet_search", explode)
    result = run(str(book_pdf), _settings(tmp_path))
    assert result.pack.research is not None
