"""Find out what the wider world says about this source.

Three tiers, tried in order, so the pipeline never hard-fails on research:

1. Claude's server-side ``web_search`` tool (best: real sources, real citations)
2. a plain web search whose snippets are handed to the model
3. the model's own knowledge, flagged with ``confidence="low"``
"""

from __future__ import annotations

import logging

from teaching_assistant.config import Settings
from teaching_assistant.llm import FatalLLMError, cached_system
from teaching_assistant.models import ResearchBrief, SourceDoc
from teaching_assistant.prompts import ROLE, learner_block, source_block

log = logging.getLogger(__name__)

# Dynamic-filtering web search, supported on current Claude models.
WEB_SEARCH_TOOL = {"type": "web_search_20260209", "name": "web_search", "max_uses": 8}
WEB_SEARCH_TOOL_LEGACY = {"type": "web_search_20250305", "name": "web_search", "max_uses": 8}

SEARCH_INSTRUCTION = """\
Research this work before we build a curriculum from it. Find out:

- what it is, who wrote it, and what it is genuinely known for
- how practitioners rate it: what it is good for, and where it is dated, thin or superseded
- which chapters or sections people consistently call essential, and which they call skippable
- how this material shows up in real jobs, and what exams or technical interviews probe from it
- known errata, or claims that have not aged well

Search for reviews, course syllabi that assign it, "what to read / what to skip"
discussions, errata pages, and interview-prep material that draws on it.

Report what you actually found, with URLs. If the searches come back thin, say
so rather than filling the gap with invention.
"""


def _snippet_search(query: str, max_results: int = 8) -> str:
    try:
        from ddgs import DDGS
    except ImportError:  # pragma: no cover
        return ""
    lines: list[str] = []
    try:
        with DDGS() as ddgs:
            for result in ddgs.text(query, max_results=max_results):
                title = result.get("title", "")
                body = result.get("body", "")
                href = result.get("href") or result.get("url") or ""
                lines.append(f"- {title}\n  {body}\n  {href}")
    except Exception as exc:  # noqa: BLE001 - search is best-effort by design
        log.debug("snippet search failed: %s", exc)
        return ""
    return "\n".join(lines)


def _identity(source: SourceDoc) -> str:
    who = f" by {', '.join(source.authors)}" if source.authors else ""
    return f'"{source.title}"{who}'


def _gather_notes(brain, settings: Settings, source: SourceDoc, system) -> tuple[str, str]:
    """Return (notes, tier) using the best research method available."""
    subject = _identity(source)
    chapter_list = "\n".join(f"- {s.label}" for s in source.segments[:40])
    ask = f"{SEARCH_INSTRUCTION}\n\nThe work: {subject}\n\nIts chapters/sections:\n{chapter_list}"

    tools = (WEB_SEARCH_TOOL, WEB_SEARCH_TOOL_LEGACY) if brain.supports_server_web_search else ()
    if not tools:
        log.info(
            "%s has no provider-hosted web search; using plain search instead",
            brain.provider_for("planner").name,
        )
    for tool in tools:
        try:
            notes = brain.text(system=system, user=ask, role="planner", tools=[tool])
            if notes and len(notes) > 200:
                return notes, "claude-web-search"
        except FatalLLMError:
            # Billing or credentials: the fallback tiers would fail the same way,
            # and swallowing it here would defeat failing fast.
            raise
        except Exception as exc:  # noqa: BLE001 - fall through to the next tier
            log.warning("web_search tool unavailable (%s); trying plain search", type(exc).__name__)
            break

    if getattr(brain, "offline", False):
        # The offline backend must not reach the network, so skip plain search too.
        return brain.text(system=system, user=ask, role="planner"), "offline"

    snippets = "\n\n".join(
        filter(
            None,
            [
                _snippet_search(f"{source.title} review what to read skip chapters"),
                _snippet_search(f"{source.title} which chapters are most important"),
                _snippet_search(f"{source.title} errata OR outdated OR criticism"),
            ],
        )
    )
    if snippets:
        notes = brain.text(
            system=system,
            user=f"{ask}\n\nSEARCH RESULTS (snippets only - treat as leads, not as verified fact):\n{snippets}",
            role="planner",
        )
        if notes:
            return notes, "snippet-search"

    notes = brain.text(
        system=system,
        user=(
            f"{ask}\n\nNo search results are available. Answer from your own knowledge only, "
            "and be explicit about what you are unsure of."
        ),
        role="planner",
    )
    return notes, "model-knowledge"


def research_source(brain, settings: Settings, source: SourceDoc) -> ResearchBrief:
    """Produce the research brief that steers triage and writing."""
    stable = "\n\n".join([ROLE, learner_block(settings), source_block(source)])
    system = cached_system(stable, "You are researching this work before planning a curriculum from it.")

    notes, tier = _gather_notes(brain, settings, source, system)
    log.info("research gathered via %s", tier)

    brief = brain.structured(
        ResearchBrief,
        system=system,
        user=(
            "Turn the research below into the structured brief.\n\n"
            "Only claim what the research supports. If a field has nothing behind it, return an empty "
            "list rather than filling it in from imagination.\n\n"
            f"RESEARCH NOTES (gathered via {tier}):\n{notes}"
        ),
        role="planner",
    )
    if tier == "model-knowledge":
        brief.confidence = "low"
    return brief
