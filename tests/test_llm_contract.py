"""Contract tests for the request we actually send Claude.

These catch silent regressions that would otherwise only show up as a 400 in
production, or - worse - as a quietly downgraded request. No network is used:
the payload is built and inspected locally.
"""

import os

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from teaching_assistant import models as M
from teaching_assistant.config import load_settings
from teaching_assistant.llm import Brain, cached_system

LLM_SCHEMAS = [
    M.ResearchBrief, M.SegmentVerdict, M.TriageResult, M.Module, M.Curriculum,
    M.ChunkNotes, M.ChapterDraft, M.Concept, M.PracticeQuestion, M.Flashcard,
    M.StudyGuide, M.DeepDive, M.CoverageIssue, M.CoverageReport,
]


@pytest.fixture(autouse=True)
def _fake_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-a-real-key")


@pytest.mark.parametrize("schema", LLM_SCHEMAS, ids=lambda s: s.__name__)
def test_every_schema_is_valid_for_strict_structured_output(schema):
    """Anthropic's structured output requires a closed schema with all fields required."""
    from anthropic import transform_schema

    transformed = transform_schema(schema)
    assert transformed["additionalProperties"] is False
    assert set(transformed["required"]) == set(transformed["properties"])


def _payload(schema=None):
    brain = Brain(load_settings())
    client = brain._client("writer", with_fallback=False)
    messages = [SystemMessage(content="s"), HumanMessage(content="u")]
    if schema is None:
        return client._get_request_payload(messages)
    structured = client.with_structured_output(schema, method="json_schema")
    bound = structured.first
    return bound._get_request_payload(messages, **bound.kwargs)


def test_structured_calls_keep_adaptive_thinking_and_effort():
    """`with_structured_output` binds output_config; effort must survive the merge."""
    payload = _payload(M.Flashcard)
    assert payload["thinking"] == {"type": "adaptive"}
    output_config = payload["output_config"]
    assert output_config["format"]["type"] == "json_schema"
    assert output_config["effort"] == load_settings().effort


def test_sampling_parameters_are_never_sent():
    """Current Claude models reject temperature/top_p outright."""
    payload = _payload()
    for banned in ("temperature", "top_p", "top_k"):
        assert banned not in payload


def test_thinking_and_effort_are_omitted_for_older_models(monkeypatch):
    """A model that predates adaptive thinking must not be sent it."""
    monkeypatch.setenv("TA_WRITER_MODEL", "claude-haiku-4-5")
    brain = Brain(load_settings())
    client = brain._client("writer", with_fallback=False)
    payload = client._get_request_payload([HumanMessage(content="u")])
    assert "thinking" not in payload
    assert not payload.get("output_config")


def test_cached_system_marks_only_the_stable_prefix():
    blocks = cached_system("stable prefix", "volatile suffix")
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in blocks[1]


def test_cached_system_without_a_volatile_half_is_a_single_block():
    assert len(cached_system("only stable")) == 1
