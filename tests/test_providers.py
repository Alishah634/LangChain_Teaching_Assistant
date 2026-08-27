"""The pipeline must run on models other than Claude.

These check the provider layer without any network: model-spec parsing, that a
non-Anthropic client is built without Anthropic-only parameters, that features
the provider lacks are dropped rather than sent, and that a missing package
produces an error a person can act on.
"""

import pytest
from langchain_core.messages import HumanMessage

from teaching_assistant.config import load_settings
from teaching_assistant.llm import (
    PROVIDERS,
    Brain,
    LLMError,
    build_brain,
    cached_system,
    credential_problems,
    load_chat_class,
    parse_model_spec,
)
from teaching_assistant.models import Flashcard


@pytest.fixture
def openai_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("TA_PROVIDER", raising=False)


# -- model specs ----------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "provider", "model"),
    [
        ("claude-opus-5", "anthropic", "claude-opus-5"),          # bare -> default provider
        ("anthropic:claude-opus-5", "anthropic", "claude-opus-5"),
        ("openai:gpt-5", "openai", "gpt-5"),
        ("google:gemini-2.5-pro", "google", "gemini-2.5-pro"),
        ("ollama:qwen2.5:14b", "ollama", "qwen2.5:14b"),          # colon inside the model tag
        ("openai_compatible:meta/llama-3.3", "openai_compatible", "meta/llama-3.3"),
    ],
)
def test_model_specs_resolve(spec, provider, model):
    resolved, name = parse_model_spec(spec)
    assert resolved.name == provider
    assert name == model


def test_default_provider_is_configurable(monkeypatch):
    provider, model = parse_model_spec("gpt-5", default_provider="openai")
    assert provider.name == "openai"
    assert model == "gpt-5"


def test_an_unknown_prefix_is_kept_as_part_of_the_model_name():
    # Ollama-style tags must survive; only a known prefix selects a provider.
    provider, model = parse_model_spec("mymodel:v2")
    assert provider.name == "anthropic"
    assert model == "mymodel:v2"


def test_empty_spec_is_rejected():
    with pytest.raises(LLMError):
        parse_model_spec("")


def test_provider_named_without_a_model_is_rejected():
    with pytest.raises(LLMError):
        parse_model_spec("openai:")


# -- client construction --------------------------------------------------


def test_non_anthropic_client_omits_anthropic_only_parameters(openai_env):
    brain = Brain(load_settings(planner_model="openai:gpt-5", writer_model="openai:gpt-5"))
    client = brain._client("writer", with_fallback=False)
    assert type(client).__name__ == "ChatOpenAI"

    payload = client._get_request_payload([HumanMessage(content="u")])
    for anthropic_only in ("thinking", "output_config", "betas", "fallbacks"):
        assert anthropic_only not in payload
    # The provider's own token parameter is used, not Anthropic's spelling.
    assert payload["max_completion_tokens"] == PROVIDERS["openai"].default_max_tokens


def test_structured_output_still_works_on_another_provider(openai_env):
    brain = Brain(load_settings(planner_model="openai:gpt-5", writer_model="openai:gpt-5"))
    structured = brain._client("writer", False).with_structured_output(Flashcard, method="json_schema")
    payload = structured.first._get_request_payload([HumanMessage(content="u")], **structured.first.kwargs)
    assert payload["response_format"] is Flashcard


def test_max_tokens_can_be_overridden_for_small_context_models(openai_env, monkeypatch):
    monkeypatch.setenv("TA_MAX_TOKENS", "4096")
    brain = Brain(load_settings(planner_model="openai:gpt-5", writer_model="openai:gpt-5"))
    payload = brain._client("writer", False)._get_request_payload([HumanMessage(content="u")])
    assert payload["max_completion_tokens"] == 4096


def test_each_stage_can_use_a_different_provider(openai_env, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-real")
    brain = Brain(load_settings(planner_model="anthropic:claude-opus-5", writer_model="openai:gpt-5"))
    assert brain.provider_for("planner").name == "anthropic"
    assert brain.provider_for("writer").name == "openai"
    assert brain.models_used() == {"planner": "anthropic:claude-opus-5", "writer": "openai:gpt-5"}


# -- graceful degradation -------------------------------------------------


def test_cacheable_system_blocks_are_flattened_for_providers_without_caching(openai_env):
    brain = Brain(load_settings(planner_model="openai:gpt-5", writer_model="openai:gpt-5"))
    flattened = brain._system_content("writer", cached_system("STABLE", "VOLATILE"))
    assert flattened == "STABLE\n\nVOLATILE"


def test_cacheable_system_blocks_are_preserved_for_anthropic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-real")
    brain = Brain(load_settings())
    blocks = cached_system("STABLE", "VOLATILE")
    kept = brain._system_content("writer", blocks)
    assert kept is blocks
    assert kept[0]["cache_control"] == {"type": "ephemeral"}


def test_hosted_web_search_is_only_claimed_where_it_exists(openai_env, monkeypatch):
    assert not Brain(load_settings(planner_model="openai:gpt-5")).supports_server_web_search
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-real")
    assert Brain(load_settings()).supports_server_web_search


# -- credentials and missing packages -------------------------------------


def test_missing_credentials_are_named_precisely(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    problems = credential_problems(load_settings(planner_model="openai:gpt-5", writer_model="openai:gpt-5"))
    assert len(problems) == 1
    assert "OPENAI_API_KEY" in problems[0]


def test_build_brain_refuses_without_credentials_and_says_how_to_proceed(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError) as caught:
        build_brain(load_settings())
    assert "ANTHROPIC_API_KEY" in str(caught.value)
    assert "--dry-run" in str(caught.value)


def test_providers_without_a_key_env_are_not_flagged(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # A local Ollama needs no credential at all.
    assert credential_problems(
        load_settings(planner_model="ollama:qwen2.5", writer_model="ollama:qwen2.5")
    ) == []


def test_a_missing_provider_package_explains_the_install(monkeypatch):
    fake = PROVIDERS["openai"].__class__(
        name="nonexistent", package="langchain_definitely_not_installed",
        class_name="Chat", install="langchain-nonexistent", api_key_env=None,
        structured_method="function_calling", default_max_tokens=1000,
    )
    with pytest.raises(LLMError) as caught:
        load_chat_class(fake)
    assert "pip install langchain-nonexistent" in str(caught.value)


def test_offline_backend_matches_the_real_one(monkeypatch):
    brain = build_brain(load_settings(fake_llm=True))
    # The pipeline calls these on whichever backend it gets.
    assert brain.supports_server_web_search is False
    assert brain.provider_for("writer") is not None
    assert brain.model_for("writer")
    assert set(brain.models_used()) == {"planner", "writer"}


# -- a model that does not exist ------------------------------------------


def test_a_missing_model_is_fatal_not_retried_per_chapter():
    """`model 'qwen2.5:14b' not found (404)` ground through 26 chapters twice
    each before giving up. It fails identically every time - stop on the first."""
    from teaching_assistant.llm import _is_fatal

    assert _is_fatal(RuntimeError("model 'qwen2.5:14b' not found (status code: 404)"))
    assert _is_fatal(RuntimeError("The model `gpt-9` does not exist or you do not have access"))


def test_chapter_budget_shrinks_for_small_context_providers():
    """A local model cannot take the 140,000-character chapter a hosted one can."""
    from teaching_assistant.llm import PROVIDERS, chapter_budget

    hosted, _ = chapter_budget(PROVIDERS["anthropic"])
    local, local_chunk = chapter_budget(PROVIDERS["ollama"])
    assert local < hosted
    assert local_chunk < local


def test_chapter_budget_is_overridable(monkeypatch):
    from teaching_assistant.llm import PROVIDERS, chapter_budget

    monkeypatch.setenv("TA_CHAPTER_CHARS", "20000")
    assert chapter_budget(PROVIDERS["anthropic"])[0] == 20_000


def test_ollama_gets_a_usable_context_window(monkeypatch):
    """Ollama defaults to 2048 tokens, which silently truncates every chapter."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from teaching_assistant.config import load_settings
    from teaching_assistant.llm import Brain

    brain = Brain(load_settings(planner_model="ollama:qwen2.5:14b", writer_model="ollama:qwen2.5:14b"))
    # Constructing the client would hit the server (validate_model_on_init), so
    # check the decision rather than the object.
    assert brain.provider_for("writer").name == "ollama"
    assert brain.provider_for("writer").max_input_chars < 140_000


def test_ollama_model_check_reports_a_pull_command(monkeypatch):
    import httpx

    from teaching_assistant.llm import PROVIDERS, check_model_available

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": "llama3.2:latest"}]}

    monkeypatch.setattr(httpx, "get", lambda *a, **k: FakeResponse())
    problem = check_model_available(PROVIDERS["ollama"], "qwen2.5:14b")
    assert problem and "ollama pull qwen2.5:14b" in problem

    assert check_model_available(PROVIDERS["ollama"], "llama3.2") is None
    # Other providers are not probed.
    assert check_model_available(PROVIDERS["anthropic"], "claude-opus-5") is None
