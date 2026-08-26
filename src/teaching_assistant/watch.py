"""The always-on half: watch for new sources and process them.

Two ways to feed it, both designed to work from a phone or a file manager
rather than a shell:

* drop a PDF/EPUB/HTML/TXT file into the inbox directory
* append a URL, arXiv id or DOI to ``links.txt`` in the same directory

The daemon polls (rather than using inotify) because the inbox is usually a
network share - SMB and NFS do not deliver filesystem events reliably, and a
poll every few seconds costs nothing. State lives in ``.state.json`` beside the
inbox, so a restart does not reprocess everything, and a machine that reboots
at 3am picks up where it left off.
"""

from __future__ import annotations

import json
import logging
import signal
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from teaching_assistant.config import Settings
from teaching_assistant.ingest.acquire import SUPPORTED_SUFFIXES
from teaching_assistant.pipeline import run

log = logging.getLogger(__name__)

LINKS_FILE = "links.txt"
STATE_FILE = ".state.json"
DONE_DIR = "processed"
FAILED_DIR = "failed"

# A file is only picked up once its size has stopped changing, so a large PDF
# still being copied over the network is not read half-written.
SETTLE_SECONDS = 4.0
MAX_ATTEMPTS_PER_SOURCE = 3


@dataclass
class WatchState:
    """What has been handled, so restarts do not redo work."""

    path: Path
    done: dict[str, str] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "WatchState":
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                return cls(path=path, done=raw.get("done", {}), failures=raw.get("failures", {}))
            except Exception as exc:  # noqa: BLE001 - corrupt state must not stop the daemon
                log.warning("could not read %s (%s); starting fresh", path.name, exc)
        return cls(path=path)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"done": self.done, "failures": self.failures}, indent=2), encoding="utf-8"
        )

    def is_done(self, key: str) -> bool:
        return key in self.done

    def mark_done(self, key: str, out_dir: str) -> None:
        self.done[key] = out_dir
        self.failures.pop(key, None)
        self.save()

    def mark_failed(self, key: str) -> int:
        count = self.failures.get(key, 0) + 1
        self.failures[key] = count
        self.save()
        return count

    def given_up_on(self, key: str) -> bool:
        return self.failures.get(key, 0) >= MAX_ATTEMPTS_PER_SOURCE


def _settled(path: Path) -> bool:
    """True once the file has stopped growing (i.e. the copy has finished)."""
    try:
        first = path.stat().st_size
    except OSError:
        return False
    time.sleep(SETTLE_SECONDS)
    try:
        return path.stat().st_size == first and first > 0
    except OSError:
        return False


def _pending_files(inbox: Path) -> list[Path]:
    return sorted(
        path
        for path in inbox.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_SUFFIXES
        and not path.name.startswith(".")
    )


def _pending_links(inbox: Path, state: WatchState) -> list[str]:
    links_path = inbox / LINKS_FILE
    if not links_path.exists():
        return []
    pending = []
    for line in links_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key = f"link:{line}"
        if not state.is_done(key) and not state.given_up_on(key):
            pending.append(line)
    return pending


def _archive(path: Path, inbox: Path, subdir: str) -> None:
    target_dir = inbox / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / path.name
    if target.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        target = target_dir / f"{path.stem}-{stamp}{path.suffix}"
    try:
        path.rename(target)
    except OSError as exc:
        log.warning("could not move %s to %s: %s", path.name, subdir, exc)


def _mark_link_done(inbox: Path, link: str, ok: bool) -> None:
    """Comment the link out in place, so the file becomes a readable log."""
    links_path = inbox / LINKS_FILE
    if not links_path.exists():
        return
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    marker = "done" if ok else "failed"
    lines = links_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out = [f"# [{marker} {stamp}] {line}" if line.strip() == link else line for line in lines]
    links_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def process_once(settings: Settings, progress: Callable[[str, str], None] | None = None) -> int:
    """Handle everything currently waiting. Returns how many sources succeeded."""
    inbox = settings.inbox_dir
    inbox.mkdir(parents=True, exist_ok=True)
    state = WatchState.load(inbox / STATE_FILE)
    succeeded = 0

    for path in _pending_files(inbox):
        key = f"file:{path.name}"
        if state.given_up_on(key):
            continue
        if not _settled(path):
            log.info("%s is still being written; waiting", path.name)
            continue
        log.info("processing %s", path.name)
        try:
            result = run(str(path), settings, progress)
        except Exception as exc:  # noqa: BLE001 - the daemon outlives any one bad source
            attempts = state.mark_failed(key)
            log.error("failed on %s (attempt %d/%d): %s", path.name, attempts, MAX_ATTEMPTS_PER_SOURCE, exc)
            if attempts >= MAX_ATTEMPTS_PER_SOURCE:
                _archive(path, inbox, FAILED_DIR)
            continue
        state.mark_done(key, str(result.out_dir))
        _archive(path, inbox, DONE_DIR)
        succeeded += 1
        log.info("finished %s -> %s", path.name, result.out_dir)

    for link in _pending_links(inbox, state):
        key = f"link:{link}"
        log.info("processing %s", link)
        try:
            result = run(link, settings, progress)
        except Exception as exc:  # noqa: BLE001
            attempts = state.mark_failed(key)
            log.error("failed on %s (attempt %d/%d): %s", link, attempts, MAX_ATTEMPTS_PER_SOURCE, exc)
            if attempts >= MAX_ATTEMPTS_PER_SOURCE:
                _mark_link_done(inbox, link, ok=False)
            continue
        state.mark_done(key, str(result.out_dir))
        _mark_link_done(inbox, link, ok=True)
        succeeded += 1
        log.info("finished %s -> %s", link, result.out_dir)

    return succeeded


def watch(settings: Settings, interval: float = 20.0, progress=None) -> None:
    """Poll the inbox forever. Ctrl-C or SIGTERM shuts down cleanly."""
    inbox = settings.inbox_dir
    inbox.mkdir(parents=True, exist_ok=True)
    links_path = inbox / LINKS_FILE
    if not links_path.exists():
        links_path.write_text(
            "# One source per line: a URL, an arXiv id (2103.00020), or a DOI.\n"
            "# Lines starting with # are ignored; processed lines are commented out automatically.\n",
            encoding="utf-8",
        )

    running = True

    def stop(signum, _frame):  # pragma: no cover - signal path
        nonlocal running
        log.info("received signal %s, finishing the current source then stopping", signum)
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    log.info("watching %s (every %.0fs); output goes to %s", inbox, interval, settings.output_dir)
    while running:
        try:
            process_once(settings, progress)
        except Exception as exc:  # noqa: BLE001 - never let one cycle kill the daemon
            log.exception("watch cycle failed: %s", exc)
        for _ in range(int(max(1.0, interval))):
            if not running:
                break
            time.sleep(1)
    log.info("stopped")
