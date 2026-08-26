"""Resolve whatever the user gave us into a local file.

Accepted inputs, in the order they are tried:

* a path to a local file
* an arXiv id or arXiv URL (``2103.00020``, ``arxiv.org/abs/...``)
* a DOI (resolved through doi.org, which usually lands on a publisher page)
* any other URL (downloaded; PDF and HTML both work)
* a bare title, which is searched for and resolved to a downloadable PDF
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx

USER_AGENT = "teaching-assistant/0.1 (+https://github.com/Alishah634/LangChain_Teaching_Assistant)"

ARXIV_ID = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5})(v\d+)?$", re.IGNORECASE)
ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(v\d+)?", re.IGNORECASE)
DOI = re.compile(r"^(?:doi:)?(10\.\d{4,9}/\S+)$", re.IGNORECASE)

SUPPORTED_SUFFIXES = {".pdf", ".epub", ".html", ".htm", ".txt", ".md", ".markdown"}


class AcquireError(RuntimeError):
    """Raised when the source could not be resolved to a readable file."""


@dataclass
class Acquired:
    path: Path
    origin: str
    kind: str  # "book" | "paper" | "unknown"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprint(path: Path) -> str:
    return _sha256(path)[:16]


def _download(url: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        with httpx.Client(follow_redirects=True, timeout=60.0, headers={"User-Agent": USER_AGENT}) as client:
            response = client.get(url)
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            body = response.content
            final_url = str(response.url)
    except httpx.HTTPError as exc:
        raise AcquireError(f"could not download {url}: {exc}") from exc

    suffix = Path(unquote(urlparse(final_url).path)).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        suffix = {
            "application/pdf": ".pdf",
            "application/epub+zip": ".epub",
            "text/html": ".html",
            "text/plain": ".txt",
            "text/markdown": ".md",
        }.get(content_type, "")
    if not suffix:
        # Sniff the magic bytes rather than guessing from a vague content-type.
        suffix = ".pdf" if body[:4] == b"%PDF" else ".html"

    name = Path(unquote(urlparse(final_url).path)).stem or "source"
    dest = dest_dir / f"{re.sub(r'[^A-Za-z0-9._-]', '_', name)[:80]}{suffix}"
    dest.write_bytes(body)
    return dest


def _search_for_pdf(query: str) -> str | None:
    """Best-effort: find a downloadable PDF for a bare title."""
    try:
        from ddgs import DDGS
    except ImportError:  # pragma: no cover - optional at runtime
        return None
    try:
        with DDGS() as ddgs:
            for result in ddgs.text(f"{query} filetype:pdf", max_results=8):
                href = result.get("href") or result.get("url") or ""
                if href.lower().split("?")[0].endswith(".pdf"):
                    return href
            for result in ddgs.text(f"{query} arxiv", max_results=8):
                href = result.get("href") or result.get("url") or ""
                match = ARXIV_URL.search(href)
                if match:
                    return f"https://arxiv.org/pdf/{match.group(1)}"
    except Exception:  # noqa: BLE001 - search is best-effort by design
        return None
    return None


def _guess_kind(path: Path, origin: str) -> str:
    if "arxiv.org" in origin or "doi.org" in origin:
        return "paper"
    if path.suffix.lower() == ".epub":
        return "book"
    return "unknown"


def acquire(source: str, work_dir: Path) -> Acquired:
    """Turn ``source`` into a local file under ``work_dir``."""
    source = source.strip()
    if not source:
        raise AcquireError("no source given")

    local = Path(source).expanduser()
    if local.exists() and local.is_file():
        if local.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise AcquireError(
                f"unsupported file type {local.suffix!r}; supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
            )
        return Acquired(path=local, origin=str(local.resolve()), kind=_guess_kind(local, str(local)))

    arxiv_match = ARXIV_ID.match(source) or ARXIV_URL.search(source)
    if arxiv_match:
        url = f"https://arxiv.org/pdf/{arxiv_match.group(1)}"
        return Acquired(path=_download(url, work_dir), origin=url, kind="paper")

    doi_match = DOI.match(source)
    if doi_match:
        url = f"https://doi.org/{doi_match.group(1)}"
        path = _download(url, work_dir)
        return Acquired(path=path, origin=url, kind="paper")

    if source.lower().startswith(("http://", "https://")):
        path = _download(source, work_dir)
        return Acquired(path=path, origin=source, kind=_guess_kind(path, source))

    found = _search_for_pdf(source)
    if found:
        path = _download(found, work_dir)
        return Acquired(path=path, origin=found, kind=_guess_kind(path, found))

    raise AcquireError(
        f"could not resolve {source!r}. Give a path to a local file, a URL, an arXiv id, "
        "or download the source yourself and pass the file path."
    )
