"""The daemon's job is to survive: bad sources must not stop good ones."""

import shutil

import pytest

from teaching_assistant import watch as watch_mod
from teaching_assistant.config import load_settings


@pytest.fixture(autouse=True)
def _no_settle_wait(monkeypatch):
    # The real settle check waits for a copy to finish; tests do not need to.
    monkeypatch.setattr(watch_mod, "SETTLE_SECONDS", 0.0)


def _settings(tmp_path):
    return load_settings(
        fake_llm=True,
        output_dir=tmp_path / "out",
        inbox_dir=tmp_path / "inbox",
        goal="Practical knowledge",
        concurrency=2,
    )


def test_dropped_file_is_processed_and_archived(tmp_path, book_pdf):
    settings = _settings(tmp_path)
    settings.inbox_dir.mkdir(parents=True)
    shutil.copy(book_pdf, settings.inbox_dir / "book.pdf")

    assert watch_mod.process_once(settings) == 1

    assert not (settings.inbox_dir / "book.pdf").exists(), "should have been moved out of the inbox"
    assert (settings.inbox_dir / "processed" / "book.pdf").is_file()
    assert (settings.output_dir / "designing-data-intensive-applications" / "00-START-HERE.md").is_file()


def test_processing_is_not_repeated_on_the_next_cycle(tmp_path, book_pdf):
    settings = _settings(tmp_path)
    settings.inbox_dir.mkdir(parents=True)
    shutil.copy(book_pdf, settings.inbox_dir / "book.pdf")

    assert watch_mod.process_once(settings) == 1
    assert watch_mod.process_once(settings) == 0


def test_unreadable_file_is_retried_then_quarantined(tmp_path):
    settings = _settings(tmp_path)
    settings.inbox_dir.mkdir(parents=True)
    broken = settings.inbox_dir / "broken.pdf"
    broken.write_bytes(b"not a pdf at all")

    for _ in range(watch_mod.MAX_ATTEMPTS_PER_SOURCE):
        assert watch_mod.process_once(settings) == 0

    assert not broken.exists()
    assert (settings.inbox_dir / "failed" / "broken.pdf").is_file()


def test_one_bad_file_does_not_block_a_good_one(tmp_path, book_pdf):
    settings = _settings(tmp_path)
    settings.inbox_dir.mkdir(parents=True)
    (settings.inbox_dir / "aaa-broken.pdf").write_bytes(b"garbage")
    shutil.copy(book_pdf, settings.inbox_dir / "zzz-good.pdf")

    assert watch_mod.process_once(settings) == 1
    assert (settings.inbox_dir / "processed" / "zzz-good.pdf").is_file()


def test_links_file_entries_are_commented_out_once_handled(tmp_path, book_pdf):
    settings = _settings(tmp_path)
    settings.inbox_dir.mkdir(parents=True)
    links = settings.inbox_dir / watch_mod.LINKS_FILE
    # A local path works as a "link" too, which keeps this test offline.
    links.write_text(f"# a comment\n{book_pdf}\n", encoding="utf-8")

    assert watch_mod.process_once(settings) == 1

    contents = links.read_text(encoding="utf-8")
    assert f"# [done" in contents
    assert str(book_pdf) in contents
    # And it is not picked up a second time.
    assert watch_mod.process_once(settings) == 0


def test_state_survives_a_restart(tmp_path, book_pdf):
    settings = _settings(tmp_path)
    settings.inbox_dir.mkdir(parents=True)
    shutil.copy(book_pdf, settings.inbox_dir / "book.pdf")
    watch_mod.process_once(settings)

    reloaded = watch_mod.WatchState.load(settings.inbox_dir / watch_mod.STATE_FILE)
    assert reloaded.is_done("file:book.pdf")
