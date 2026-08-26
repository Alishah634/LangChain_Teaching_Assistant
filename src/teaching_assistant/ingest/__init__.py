"""Getting a book or paper off disk (or the web) and into structured text."""

from teaching_assistant.ingest.acquire import AcquireError, acquire
from teaching_assistant.ingest.extract import RawDoc, extract
from teaching_assistant.ingest.outline import build_source_doc

__all__ = ["acquire", "AcquireError", "extract", "RawDoc", "build_source_doc"]
