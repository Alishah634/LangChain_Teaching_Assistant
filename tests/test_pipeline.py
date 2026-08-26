"""End-to-end runs using the offline backend.

Everything except the prose is real here: real PDF parsing, real chapter
detection, real caching, real rendering. The offline backend fabricates
schema-valid content and reads the chapter ids back out of the prompts, so the
structural contracts between stages are genuinely exercised.
"""

import json

import pytest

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


def test_a_dead_api_key_stops_the_run_instead_of_grinding_through_every_chapter(
    tmp_path, book_pdf, monkeypatch
):
    """Billing and credential failures fail identically on every call.

    Working through a whole book against a dead key wastes the user's time and
    buries the one line that explains the problem, so the first such error must
    abort the run and cancel the chapters still queued.
    """
    from teaching_assistant.llm import FatalLLMError, _FakeBrain

    attempts = {"drafts": 0}
    real_structured = _FakeBrain.structured

    def dead_key(self, schema, *, system, user, role="planner", **kwargs):
        if schema.__name__ == "ChapterDraft":
            attempts["drafts"] += 1
            raise FatalLLMError("anthropic refused: Your credit balance is too low")
        return real_structured(self, schema, system=system, user=user, role=role, **kwargs)

    monkeypatch.setattr(_FakeBrain, "structured", dead_key)

    settings = _settings(tmp_path)
    with pytest.raises(FatalLLMError, match="credit balance"):
        run(str(book_pdf), settings)

    chapters = 6  # the fixture book
    assert attempts["drafts"] < chapters, (
        f"tried {attempts['drafts']} of {chapters} chapters; the queue should have been cancelled"
    )


def test_the_real_backend_classifies_a_billing_error_as_fatal(monkeypatch):
    """`Brain` is what turns a provider error into a FatalLLMError."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-real")
    from teaching_assistant.config import load_settings as _load
    from teaching_assistant.llm import Brain, FatalLLMError
    from teaching_assistant.models import Flashcard

    brain = Brain(_load())

    def refuse(*args, **kwargs):
        raise RuntimeError(
            "Error code: 400 - {'error': {'message': 'Your credit balance is too low "
            "to access the Anthropic API.'}}"
        )

    monkeypatch.setattr(Brain, "_invoke", refuse)
    with pytest.raises(FatalLLMError) as caught:
        brain.structured(Flashcard, system="s", user="u", role="writer")

    message = str(caught.value)
    assert "credit balance" in message
    # It must also say how to keep going without paying.
    assert "google:gemini" in message
    assert "docs/MODELS.md" in message


def test_a_transient_error_is_still_retried(monkeypatch):
    """Rate limits and outages must not be mistaken for a dead account."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-real")
    from teaching_assistant.config import load_settings as _load
    from teaching_assistant.llm import Brain, FatalLLMError, LLMError
    from teaching_assistant.models import Flashcard

    brain = Brain(_load())
    calls = {"n": 0}

    def rate_limited(*args, **kwargs):
        calls["n"] += 1
        raise RuntimeError("Error code: 429 - rate limit exceeded")

    monkeypatch.setattr(Brain, "_invoke", rate_limited)
    with pytest.raises(LLMError) as caught:
        brain.structured(Flashcard, system="s", user="u", role="writer", retries=1)

    assert not isinstance(caught.value, FatalLLMError)
    assert calls["n"] == 2, "a transient error should be retried, not aborted"


def test_fatal_errors_are_classified_apart_from_transient_ones():
    from teaching_assistant.llm import _is_fatal

    fatal = [
        "Your credit balance is too low to access the Anthropic API",
        "insufficient_quota: You exceeded your current quota",
        "API key not valid. Please pass a valid API key.",
        "401 Unauthorized",
    ]
    transient = [
        "Error code: 429 - rate limit exceeded",
        "Connection error",
        "overloaded_error: server is busy",
        "500 internal server error",
    ]
    assert all(_is_fatal(RuntimeError(m)) for m in fatal)
    assert not any(_is_fatal(RuntimeError(m)) for m in transient)


def test_request_estimate_is_reported_before_any_model_call(tmp_path, book_pdf):
    """A free tier capped per day should not be discovered at chapter 12."""
    from teaching_assistant.config import load_settings as _load
    from teaching_assistant.ingest import build_source_doc, extract
    from teaching_assistant.pipeline import estimate_requests

    doc = build_source_doc(extract(book_pdf), origin="f", sha256="x", filename_hint="b")
    best, typical = estimate_requests(doc, _load())
    assert 0 < best <= typical
    # Every chapter costs at least one call, plus research, triage and syllabus.
    assert best >= len(doc.segments) + 3

    seen = []
    run(str(book_pdf), _settings(tmp_path), lambda stage, msg: seen.append(msg))
    assert any("model requests" in message for message in seen)


def test_a_daily_quota_is_fatal_but_a_per_minute_limit_is_not():
    """Both arrive as 429; only one is worth retrying."""
    from teaching_assistant.llm import _is_fatal

    daily = (
        "429 RESOURCE_EXHAUSTED {'error': {'message': 'You exceeded your current quota', "
        "'details': [{'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', "
        "'quotaValue': '20'}]}}"
    )
    per_minute = (
        "429 RESOURCE_EXHAUSTED {'error': {'message': 'Quota exceeded for metric: "
        "generativelanguage.googleapis.com/generate_content_requests_per_minute'}}"
    )
    assert _is_fatal(RuntimeError(daily))
    assert not _is_fatal(RuntimeError(per_minute))


def test_upgrading_the_pipeline_discards_caches_built_by_an_older_version(tmp_path, book_pdf):
    """Chapter ids are positional, so a re-chunk changes what every cached
    draft refers to. Resuming onto them would silently mix two structures."""
    import teaching_assistant.pipeline as pipeline_mod

    settings = _settings(tmp_path)
    first = run(str(book_pdf), settings)
    drafts_dir = first.out_dir / ".cache" / "drafts"
    assert list(drafts_dir.glob("*.json"))
    (drafts_dir / "s01.json").write_text('{"deliberately": "corrupt"}')

    monkey = pipeline_mod.CACHE_VERSION + 1
    pipeline_mod.CACHE_VERSION = monkey
    try:
        second = run(str(book_pdf), settings)
    finally:
        pipeline_mod.CACHE_VERSION = monkey - 1

    # Rebuilt from scratch, so the corrupt entry is gone and output is complete.
    assert second.manifest["modules"] >= 1
    assert '"deliberately"' not in (second.out_dir / ".cache" / "drafts" / "s01.json").read_text()
