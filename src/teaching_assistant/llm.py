"""The model layer: one place that knows how to talk to a language model.

Everything the pipeline asks of a model goes through :class:`Brain`. It resolves
which provider each stage uses, adapts the request to what that provider can
actually do, and degrades cleanly when a feature is missing rather than failing.

Any chat model with tool/structured-output support can drive this pipeline. The
Anthropic path is the tuned one - adaptive thinking, reasoning effort, prompt
caching and server-side web search are all used when available - but a model
that has none of those still works, just without those advantages. See
``docs/MODELS.md`` for the per-provider guide.

``Settings.fake_llm`` swaps in a deterministic offline backend so the whole
pipeline can be exercised (and tested) without any provider at all.
"""

from __future__ import annotations

import logging
import os
import typing
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from teaching_assistant.config import Settings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


# --------------------------------------------------------------------------
# Providers
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Provider:
    """What a provider is called, how to reach it, and what it can do.

    The capability flags exist so the pipeline can ask for the good path and
    silently take the plain one when a provider cannot offer it.
    """

    name: str
    package: str            # import name
    class_name: str
    install: str            # what to pip install
    api_key_env: str | None
    structured_method: str  # "json_schema" (native) or "function_calling"
    default_max_tokens: int
    model_kwarg: str = "model"
    max_tokens_kwarg: str = "max_tokens"
    timeout_kwarg: str = "timeout"
    adaptive_thinking: bool = False      # thinking={"type":"adaptive"} + effort
    prompt_cache_blocks: bool = False    # cache_control on system content blocks
    server_web_search: bool = False      # provider-hosted web search tool
    base_url_env: str | None = None
    extra_kwargs: tuple[tuple[str, Any], ...] = ()
    # Largest chapter, in characters, to send in a single call. Above this the
    # chapter is read in slices. Roughly 4 characters per token, so 140,000 is
    # ~35k tokens - fine for a million-token context, hopeless for a local model.
    max_input_chars: int = 140_000
    notes: str = ""


PROVIDERS: dict[str, Provider] = {
    "anthropic": Provider(
        name="anthropic",
        package="langchain_anthropic",
        class_name="ChatAnthropic",
        install="langchain-anthropic",
        api_key_env="ANTHROPIC_API_KEY",
        structured_method="json_schema",
        default_max_tokens=32_000,
        timeout_kwarg="default_request_timeout",
        adaptive_thinking=True,
        prompt_cache_blocks=True,
        server_web_search=True,
        notes="The tuned path. Everything the pipeline can use, it uses here.",
    ),
    "openai": Provider(
        name="openai",
        package="langchain_openai",
        class_name="ChatOpenAI",
        install="langchain-openai",
        api_key_env="OPENAI_API_KEY",
        structured_method="json_schema",
        default_max_tokens=16_000,
        notes="Native structured output. No prompt-cache control from here.",
    ),
    "google": Provider(
        name="google",
        package="langchain_google_genai",
        class_name="ChatGoogleGenerativeAI",
        install="langchain-google-genai",
        api_key_env="GOOGLE_API_KEY",
        structured_method="json_schema",
        default_max_tokens=16_000,
        max_tokens_kwarg="max_output_tokens",
        notes="Gemini via AI Studio. Large context suits whole-chapter reads.",
    ),
    "vertex": Provider(
        name="vertex",
        package="langchain_google_vertexai",
        class_name="ChatVertexAI",
        install="langchain-google-vertexai",
        api_key_env=None,  # uses application default credentials
        structured_method="json_schema",
        default_max_tokens=16_000,
        max_tokens_kwarg="max_output_tokens",
        notes="Gemini on GCP. Auth via `gcloud auth application-default login`.",
    ),
    "bedrock": Provider(
        name="bedrock",
        package="langchain_aws",
        class_name="ChatBedrockConverse",
        install="langchain-aws",
        api_key_env=None,  # uses the AWS credential chain
        structured_method="function_calling",
        default_max_tokens=8_000,
        max_input_chars=100_000,
        model_kwarg="model",
        notes="Any Bedrock model. Auth via the usual AWS credential chain.",
    ),
    "groq": Provider(
        name="groq",
        package="langchain_groq",
        class_name="ChatGroq",
        install="langchain-groq",
        api_key_env="GROQ_API_KEY",
        structured_method="json_schema",
        default_max_tokens=8_000,
        max_input_chars=60_000,
        notes="Fast and cheap. Watch the context window on long chapters.",
    ),
    "mistral": Provider(
        name="mistral",
        package="langchain_mistralai",
        class_name="ChatMistralAI",
        install="langchain-mistralai",
        api_key_env="MISTRAL_API_KEY",
        structured_method="function_calling",
        default_max_tokens=8_000,
        max_input_chars=80_000,
    ),
    "ollama": Provider(
        name="ollama",
        package="langchain_ollama",
        class_name="ChatOllama",
        install="langchain-ollama",
        api_key_env=None,  # local, no key
        structured_method="json_schema",
        default_max_tokens=8_000,
        max_tokens_kwarg="num_predict",
        base_url_env="OLLAMA_BASE_URL",
        # Local models run with a small context; keep chapters well inside it.
        max_input_chars=48_000,
        notes="Fully local and free. Needs a model that follows JSON schemas well.",
    ),
    "openai_compatible": Provider(
        name="openai_compatible",
        package="langchain_openai",
        class_name="ChatOpenAI",
        install="langchain-openai",
        api_key_env="OPENAI_COMPATIBLE_API_KEY",
        structured_method="function_calling",
        default_max_tokens=8_000,
        base_url_env="OPENAI_COMPATIBLE_BASE_URL",
        max_input_chars=60_000,
        notes="Anything speaking the OpenAI API: OpenRouter, Together, vLLM, LM Studio.",
    ),
}

DEFAULT_PROVIDER = "anthropic"

# Models that take `thinking: {type: "adaptive"}` and `output_config.effort`.
# Older Anthropic models reject both, so we simply do not send them.
ADAPTIVE_PREFIXES = (
    "claude-fable-5",
    "claude-mythos-5",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
)

# Server-side routing when a safety classifier declines a request, so a long
# unattended run does not die on one refused chapter. Anthropic only.
REFUSAL_FALLBACK_BETA = "server-side-fallback-2026-07-01"

REQUEST_TIMEOUT_SECONDS = 900.0


def parse_model_spec(spec: str, default_provider: str = DEFAULT_PROVIDER) -> tuple[Provider, str]:
    """Split ``"openai:gpt-5"`` into its provider and model name.

    A bare model name uses ``default_provider``, so existing configs that just
    say ``claude-opus-5`` keep working.
    """
    spec = (spec or "").strip()
    if not spec:
        raise LLMError("no model specified")
    if ":" in spec:
        prefix, _, model = spec.partition(":")
        key = prefix.strip().lower().replace("-", "_")
        if key in PROVIDERS:
            if not model.strip():
                raise LLMError(f"model spec {spec!r} names a provider but no model")
            return PROVIDERS[key], model.strip()
        # Not a provider prefix. Some model ids legitimately contain a colon
        # (Ollama tags like "qwen2.5:14b"), so fall through and treat it as one -
        # but a prefix that looks like a provider name is probably a typo.
        if key.isalpha():
            log.warning(
                "%r is not a known provider; treating %r as a model name. Known providers: %s",
                prefix, spec, ", ".join(sorted(PROVIDERS)),
            )
    provider = PROVIDERS.get(default_provider.lower().replace("-", "_"))
    if provider is None:
        raise LLMError(
            f"unknown provider {default_provider!r}. Known: {', '.join(sorted(PROVIDERS))}"
        )
    return provider, spec


def supports_adaptive(model: str) -> bool:
    return model.startswith(ADAPTIVE_PREFIXES)


def _supports_kwarg(cls, name: str) -> bool:
    """True if a chat model class accepts ``name``, by field name or alias."""
    fields = getattr(cls, "model_fields", {})
    if name in fields:
        return True
    return any(getattr(field, "alias", None) == name for field in fields.values())


def load_chat_class(provider: Provider):
    """Import a provider's chat model class, with an actionable error if absent."""
    try:
        module = __import__(provider.package, fromlist=[provider.class_name])
    except ImportError as exc:
        raise LLMError(
            f"provider {provider.name!r} needs the {provider.install!r} package. "
            f"Install it with: pip install {provider.install}"
        ) from exc
    return getattr(module, provider.class_name)


class LLMError(RuntimeError):
    """A model call failed in a way the pipeline cannot paper over."""


class FatalLLMError(LLMError):
    """The provider will refuse every call, so there is no point continuing.

    Billing, credentials and permissions fail the same way on call one and call
    two hundred. Retrying a book's worth of chapters against a dead key wastes
    the user's time and buries the one line that explains the problem.
    """


# Substrings that mean "every subsequent call will fail the same way".
# Per-minute rate limits are deliberately absent: those are transient.
_FATAL_MARKERS = (
    "credit balance",
    "billing",
    "insufficient_quota",
    "insufficient quota",
    "invalid api key",
    "invalid_api_key",
    "incorrect api key",
    "api key not valid",
    "authentication",
    "unauthorized",
    "permission denied",
    "permission_denied",
    "access denied",
    # A model that is not installed or not enabled fails the same way forever.
    "not found",
    "does not exist",
    "model_not_found",
    "unknown model",
    "no such model",
)

# A daily quota is spent until tomorrow, so retrying is pointless - but it
# arrives as the same 429 as a per-minute limit, which is very much worth
# retrying. The quota id is what separates them.
_DAILY_QUOTA_MARKERS = (
    "perday",
    "per day",
    "requestsperday",
    "daily limit",
    "free_tier_requests",
)


def _is_daily_quota(message: str) -> bool:
    return any(marker in message for marker in _DAILY_QUOTA_MARKERS)


def _is_fatal(exc: Exception) -> bool:
    message = str(exc).lower()
    if any(marker in message for marker in _FATAL_MARKERS):
        return True
    if ("429" in message or "resource_exhausted" in message or "quota" in message) and _is_daily_quota(
        message
    ):
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return status in (401, 403, 404)


def supports_adaptive(model: str) -> bool:
    return model.startswith(ADAPTIVE_PREFIXES)


def cached_system(stable: str, volatile: str = "") -> list[dict[str, Any]]:
    """Build a system prompt whose stable prefix is cached across calls.

    The stable half (role, goal, research brief) is identical for every call in
    a run, so marking it cacheable turns the per-chapter calls into cache reads.
    Anything that changes per call must go in ``volatile``, after the breakpoint.
    """
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": stable, "cache_control": {"type": "ephemeral"}}
    ]
    if volatile:
        blocks.append({"type": "text", "text": volatile})
    return blocks


# --------------------------------------------------------------------------
# Deterministic offline backend
# --------------------------------------------------------------------------


def _annotated_bounds(field) -> tuple[int | None, int | None]:
    low = high = None
    for item in getattr(field, "metadata", []) or []:
        low = getattr(item, "ge", None) if getattr(item, "ge", None) is not None else low
        high = getattr(item, "le", None) if getattr(item, "le", None) is not None else high
    return low, high


def _fabricate_value(annotation: Any, name: str, seed: str, depth: int = 0) -> Any:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)

    if origin is typing.Literal:
        return args[0]
    if origin in (list, typing.List):  # noqa: UP006
        inner = args[0] if args else str
        return [_fabricate_value(inner, name, f"{seed} {i + 1}", depth + 1) for i in range(3)]
    if origin is typing.Union or str(origin) == "<class 'types.UnionType'>":
        non_none = [a for a in args if a is not type(None)]
        return _fabricate_value(non_none[0], name, seed, depth) if non_none else None
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return fabricate(annotation, seed, depth + 1)
    if annotation is bool:
        return False
    if annotation is int:
        return 3
    if annotation is float:
        return 3.0
    return f"[offline placeholder] {name} — {seed}"


def fabricate(schema: type[T], seed: str, depth: int = 0) -> T:
    """Build a schema-valid instance without calling a model.

    Used by ``--dry-run`` and by the tests, so the pipeline's plumbing can be
    verified independently of model output.
    """
    values: dict[str, Any] = {}
    for name, field in schema.model_fields.items():
        value = _fabricate_value(field.annotation, name, seed, depth)
        if isinstance(value, int) and not isinstance(value, bool):
            low, high = _annotated_bounds(field)
            if low is not None:
                value = max(value, low)
            if high is not None:
                value = min(value, high)
        values[name] = value
    return schema(**values)


_SEGMENT_ID = __import__("re").compile(r"\bs\d{2,3}\b")


class _FakeBrain:
    """Offline stand-in for :class:`Brain` with the same surface.

    It fabricates schema-valid output, and reads the chapter ids back out of the
    prompt so the fabricated result is *structurally* coherent - triage covers
    every chapter, modules reference real chapters, and the renderers therefore
    get exercised for real. That is what makes ``--dry-run`` and the end-to-end
    test worth anything: everything except the prose is genuinely tested.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.calls: list[str] = []

    def structured(self, schema: type[T], *, system: Any, user: str, role: str = "planner", **_: Any) -> T:
        self.calls.append(f"{role}:{schema.__name__}")
        result = fabricate(schema, seed=user[:80].replace("\n", " "))
        return self._make_coherent(result, user)

    @staticmethod
    def _segment_ids(user: str) -> list[str]:
        seen: list[str] = []
        for match in _SEGMENT_ID.findall(user):
            if match not in seen:
                seen.append(match)
        return seen

    def _make_coherent(self, result: T, user: str) -> T:
        ids = self._segment_ids(user)
        if not ids:
            return result

        name = type(result).__name__
        if name == "TriageResult":
            template = result.verdicts[0]
            result.verdicts = [
                template.model_copy(update={"segment_id": segment_id, "est_minutes": 30}) for segment_id in ids
            ]
        elif name == "Curriculum":
            per_module = max(1, len(ids) // max(1, min(3, len(ids))))
            groups = [ids[i : i + per_module] for i in range(0, len(ids), per_module)]
            template = result.modules[0]
            result.modules = [
                template.model_copy(
                    update={
                        "order": index,
                        "title": f"Offline module {index}",
                        "segment_ids": group,
                        "est_minutes": 45,
                    }
                )
                for index, group in enumerate(groups, start=1)
            ]
        elif hasattr(result, "segment_id"):
            result.segment_id = ids[0]
        return result

    def text(self, *, system: Any, user: str, role: str = "planner", **_: Any) -> str:
        self.calls.append(f"{role}:text")
        return f"[offline placeholder response]\n\n{user[:200]}"

    def models_used(self) -> dict[str, str]:
        return {"planner": "offline", "writer": "offline"}

    def provider_for(self, role: str) -> Provider:  # noqa: ARG002 - same surface as Brain
        return PROVIDERS[DEFAULT_PROVIDER]

    def model_for(self, role: str) -> str:  # noqa: ARG002
        return "offline"

    @property
    def supports_server_web_search(self) -> bool:
        return False

    @property
    def offline(self) -> bool:
        return True


# --------------------------------------------------------------------------
# Real backend
# --------------------------------------------------------------------------


class Brain:
    """A language model, configured for this pipeline.

    Each stage can run on a different provider: set ``TA_PLANNER_MODEL`` and
    ``TA_WRITER_MODEL`` independently, e.g. a strong hosted model for planning
    and a cheap local one for the token-heavy chapter reads.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._clients: dict[tuple[str, bool], Any] = {}
        default = _env_provider()
        self._planner, self._planner_model = parse_model_spec(settings.planner_model, default)
        self._writer, self._writer_model = parse_model_spec(settings.writer_model, default)
        # Flipped off automatically if the account or model rejects the beta.
        self._use_refusal_fallback = os.environ.get("TA_REFUSAL_FALLBACK", "1") not in ("0", "false", "no")
        # Per-role structured-output method, downgraded on first failure.
        self._method: dict[str, str] = {
            "planner": self._planner.structured_method,
            "writer": self._writer.structured_method,
        }

    # -- role resolution ----------------------------------------------------

    def provider_for(self, role: str) -> Provider:
        return self._writer if role == "writer" else self._planner

    def model_for(self, role: str) -> str:
        return self._writer_model if role == "writer" else self._planner_model

    @property
    def supports_server_web_search(self) -> bool:
        """Whether the planner provider hosts its own web search tool."""
        return self._planner.server_web_search

    @property
    def offline(self) -> bool:
        """True for the fabricating backend, which must make no network calls."""
        return False

    def models_used(self) -> dict[str, str]:
        return {
            "planner": f"{self._planner.name}:{self._planner_model}",
            "writer": f"{self._writer.name}:{self._writer_model}",
        }

    # -- client construction ------------------------------------------------

    def _max_tokens_for(self, role: str) -> int:
        override = os.environ.get("TA_MAX_TOKENS")
        if override:
            try:
                return int(override)
            except ValueError:
                log.warning("TA_MAX_TOKENS=%r is not a number; ignoring it", override)
        return self.provider_for(role).default_max_tokens

    def _client(self, role: str, with_fallback: bool):
        key = (role, with_fallback)
        if key in self._clients:
            return self._clients[key]

        provider = self.provider_for(role)
        model = self.model_for(role)
        chat_class = load_chat_class(provider)

        kwargs: dict[str, Any] = {
            provider.model_kwarg: model,
            provider.max_tokens_kwarg: self._max_tokens_for(role),
        }
        # Optional extras, applied only where the class actually accepts them.
        optional = {
            provider.timeout_kwarg: REQUEST_TIMEOUT_SECONDS,
            "max_retries": 3,
            # Large max_tokens must stream, or the HTTP request can time out.
            "streaming": True,
        }
        for name, value in optional.items():
            if _supports_kwarg(chat_class, name):
                kwargs[name] = value

        if provider.base_url_env:
            base_url = os.environ.get(provider.base_url_env)
            if base_url and _supports_kwarg(chat_class, "base_url"):
                kwargs["base_url"] = base_url

        if provider.adaptive_thinking and supports_adaptive(model):
            # Current Claude models take adaptive thinking; `budget_tokens` is gone.
            kwargs["thinking"] = {"type": "adaptive"}
            kwargs["output_config"] = {"effort": self.settings.effort}
        if with_fallback and provider.name == "anthropic":
            kwargs["betas"] = [REFUSAL_FALLBACK_BETA]
            kwargs["model_kwargs"] = {"fallbacks": "default"}

        if provider.name == "ollama":
            # Ollama defaults to a 2048-token context, which silently truncates a
            # chapter into uselessness. Size it to the input budget with room for
            # the reply, unless the user has set their own.
            kwargs["num_ctx"] = _env_int("TA_NUM_CTX", 32_768)
            # Fail at construction with "model not found" rather than once per chapter.
            if _supports_kwarg(chat_class, "validate_model_on_init"):
                kwargs["validate_model_on_init"] = True

        for name, value in provider.extra_kwargs:
            kwargs.setdefault(name, value)

        # Note: temperature is deliberately unset everywhere. Current Claude
        # models reject sampling parameters, and every other provider has a
        # sensible default.
        client = chat_class(**kwargs)
        self._clients[key] = client
        return client

    # -- calling ------------------------------------------------------------

    @staticmethod
    def _is_unsupported_option_error(exc: Exception) -> bool:
        message = str(exc).lower()
        return ("fallback" in message or "beta" in message) and (
            "400" in message or "invalid" in message or "unsupported" in message or "not supported" in message
        )

    @staticmethod
    def _is_structured_output_error(exc: Exception) -> bool:
        """Whether a provider rejected native structured output specifically."""
        message = str(exc).lower()
        markers = ("json_schema", "response_format", "output_config", "structured output", "schema")
        return any(marker in message for marker in markers)

    def _invoke(self, runnable_for, messages: list[Any], role: str):
        """Run a call, dropping the refusal-fallback beta if it is not accepted."""
        provider = self.provider_for(role)
        if self._use_refusal_fallback and provider.name == "anthropic":
            try:
                return runnable_for(True).invoke(messages)
            except Exception as exc:  # noqa: BLE001 - inspected, then re-raised
                if not self._is_unsupported_option_error(exc):
                    raise
                log.warning("refusal fallback unavailable on this account/model; continuing without it")
                self._use_refusal_fallback = False
                self._clients.clear()
        return runnable_for(False).invoke(messages)

    def _system_content(self, role: str, system: Any) -> Any:
        """Flatten cacheable system blocks for providers that cannot use them."""
        if isinstance(system, str) or self.provider_for(role).prompt_cache_blocks:
            return system
        parts = [
            block.get("text", "")
            for block in system
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n\n".join(part for part in parts if part)

    def structured(
        self,
        schema: type[T],
        *,
        system: Any,
        user: str,
        role: str = "planner",
        retries: int = 1,
    ) -> T:
        """Call the model and get back a validated instance of ``schema``.

        Native structured output is preferred (on Anthropic it is also the only
        option compatible with adaptive thinking - forced tool calling is not).
        A provider that rejects it is downgraded to tool calling for the rest of
        the run rather than failing.
        """
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [SystemMessage(content=self._system_content(role, system)), HumanMessage(content=user)]

        def runnable_for(with_fallback: bool):
            return self._client(role, with_fallback).with_structured_output(
                schema, method=self._method[role]
            )

        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                result = self._invoke(runnable_for, messages, role)
                if isinstance(result, schema):
                    return result
                return schema.model_validate(result)
            except ValidationError as exc:
                last_error = exc
                log.warning("structured output failed validation (attempt %d/%d)", attempt + 1, retries + 1)
                messages = messages[:2] + [
                    HumanMessage(
                        content=(
                            "Your previous response did not match the required schema:\n"
                            f"{exc}\n\nReturn the same content, corrected to fit the schema exactly."
                        )
                    )
                ]
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if _is_fatal(exc):
                    raise FatalLLMError(
                        _fatal_message(self.provider_for(role), exc, self.model_for(role))
                    ) from exc
                if self._method[role] == "json_schema" and self._is_structured_output_error(exc):
                    log.warning(
                        "%s rejected native structured output; falling back to tool calling for this run",
                        self.provider_for(role).name,
                    )
                    self._method[role] = "function_calling"
                    continue
                if attempt >= retries:
                    break
                log.warning("model call failed (attempt %d/%d): %s", attempt + 1, retries + 1, exc)

        raise LLMError(
            f"could not get a valid {schema.__name__} from "
            f"{self.provider_for(role).name}:{self.model_for(role)}: {last_error}"
        ) from last_error

    def text(self, *, system: Any, user: str, role: str = "planner", tools: list[dict] | None = None) -> str:
        """A plain text call, optionally with provider-hosted tools bound."""
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [SystemMessage(content=self._system_content(role, system)), HumanMessage(content=user)]

        def runnable_for(with_fallback: bool):
            client = self._client(role, with_fallback)
            return client.bind_tools(tools) if tools else client

        try:
            response = self._invoke(runnable_for, messages, role)
        except Exception as exc:  # noqa: BLE001
            if _is_fatal(exc):
                raise FatalLLMError(
                        _fatal_message(self.provider_for(role), exc, self.model_for(role))
                    ) from exc
            raise
        return _message_text(response)


def _fatal_message(provider: Provider, exc: Exception, model: str = "") -> str:
    """Explain the failure and point at the ways out of it."""
    if _is_daily_quota(str(exc).lower()):
        return "\n".join(
            [
                f"{provider.name}: this model's free daily request allowance is spent.",
                f"  {exc}",
                "",
                "A book needs roughly one request per chapter plus a few per module -",
                "typically 40-80 for a full book, so a 20-a-day allowance will not finish one.",
                "",
                "Options:",
                "  - Wait for the quota to reset (usually midnight Pacific) and re-run the",
                "    same command; completed chapters are cached, so it resumes.",
                "  - Use a model with a larger free allowance. Check the per-model limits at",
                "    https://ai.dev/rate-limit - the older and lighter models generally allow",
                "    far more per day than the newest one.",
                "  - Run locally with Ollama, which has no quota at all. See docs/MODELS.md.",
                "  - Put a few dollars of credit on any paid provider; a full book is cheap.",
            ]
        )

    message = str(exc).lower()
    if "not found" in message or "does not exist" in message or "no such model" in message:
        lines = [
            f"{provider.name} does not have the model this run was configured to use:",
            f"  {exc}",
            "",
        ]
        if provider.name == "ollama":
            lines += [
                "Install it, then re-run the same command:",
                f"  ollama pull {model or '<model>'}",
                "",
                "`ollama list` shows what you already have, and `ta doctor` checks this",
                "before a run rather than after the first chapter fails.",
            ]
        else:
            lines += [
                "Check the model name against the provider's own list - names change,",
                "and some need enabling on the account first. `ta providers` shows how",
                "each provider is configured.",
            ]
        return "\n".join(lines)

    lines = [f"{provider.name} refused the request and will refuse every retry:", f"  {exc}", ""]
    if provider.name == "anthropic":
        lines.append("Add credit at https://console.anthropic.com/settings/billing")
    elif provider.api_key_env:
        lines.append(f"Check {provider.api_key_env} is set to a valid, funded key.")
    lines += [
        "",
        "To run without paying, switch provider - Google AI Studio has a free tier:",
        "  pip install langchain-google-genai",
        "  export GOOGLE_API_KEY=...        # free key: https://aistudio.google.com/apikey",
        "  ta study <book> --planner-model google:gemini-2.5-flash \\",
        "                  --writer-model google:gemini-2.5-flash --concurrency 1",
        "",
        "Or run entirely on your own machine with Ollama. See docs/MODELS.md,",
        "and `ta providers` for every option.",
    ]
    return "\n".join(lines)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        log.warning("%s=%r is not a number; using %d", name, raw, default)
        return default


def chapter_budget(provider: Provider) -> tuple[int, int]:
    """(largest single-call chapter, slice size) in characters, for this provider.

    ``TA_CHAPTER_CHARS`` overrides it, which is how you tune for a local model
    whose context you have made larger or smaller than the default.
    """
    single = _env_int("TA_CHAPTER_CHARS", provider.max_input_chars)
    single = max(8_000, single)
    return single, max(4_000, single // 3)


def _env_provider() -> str:
    return os.environ.get("TA_PROVIDER", DEFAULT_PROVIDER).strip() or DEFAULT_PROVIDER


def _message_text(message: Any) -> str:
    """Flatten a response into text, skipping thinking and tool blocks."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(p for p in parts if p).strip()


def check_model_available(provider: Provider, model: str) -> str | None:
    """Cheap pre-flight check. Returns a problem description, or None if fine.

    Only Ollama is checked, because it is the one provider where a missing model
    is both common and cheap to detect - and where discovering it mid-run costs
    a whole book's worth of failed calls.
    """
    if provider.name != "ollama":
        return None
    base_url = os.environ.get(provider.base_url_env or "", "") or "http://localhost:11434"
    try:
        import httpx

        response = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=5.0)
        response.raise_for_status()
        installed = [m.get("name", "") for m in response.json().get("models", [])]
    except Exception:  # noqa: BLE001 - a probe failure is not proof of anything
        return f"could not reach Ollama at {base_url} - is `ollama serve` running?"

    # Ollama reports "qwen2.5:14b"; a bare "qwen2.5" means the :latest tag.
    wanted = model if ":" in model else f"{model}:latest"
    if wanted in installed or model in installed:
        return None
    have = ", ".join(sorted(installed)[:6]) or "none"
    return f"model {model!r} is not pulled (run: ollama pull {model}). Installed: {have}"


def credential_problems(settings: Settings) -> list[str]:
    """Human-readable reasons the configured models cannot be reached.

    Empty list means everything needed is present. Providers that authenticate
    some other way (AWS credential chain, gcloud ADC, a local Ollama) declare no
    key, and are simply not checked here.
    """
    problems: list[str] = []
    default = _env_provider()
    seen: set[str] = set()
    for role, spec in (("planner", settings.planner_model), ("writer", settings.writer_model)):
        try:
            provider, model = parse_model_spec(spec, default)
        except LLMError as exc:
            problems.append(f"{role}: {exc}")
            continue
        if provider.api_key_env and provider.api_key_env not in seen:
            if not os.environ.get(provider.api_key_env):
                problems.append(
                    f"{provider.api_key_env} is not set (needed by the {role} model "
                    f"{provider.name}:{model})"
                )
            seen.add(provider.api_key_env)
        if provider.base_url_env and not os.environ.get(provider.base_url_env):
            if provider.name == "openai_compatible":
                problems.append(
                    f"{provider.base_url_env} is not set (the openai_compatible provider "
                    "needs the endpoint URL)"
                )
    return problems


def build_brain(settings: Settings) -> Brain | _FakeBrain:
    """Pick the real or offline backend based on settings and credentials."""
    if settings.fake_llm:
        return _FakeBrain(settings)
    problems = credential_problems(settings)
    if problems:
        raise LLMError(
            "; ".join(problems)
            + ". Copy .env.example to .env and fill it in, or run with --dry-run "
            "to exercise the pipeline offline."
        )
    return Brain(settings)
