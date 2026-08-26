"""The model layer: one place that knows how to talk to Claude.

Everything the pipeline asks of a model goes through :class:`Brain`, which
handles model selection per stage, adaptive thinking, reasoning effort, prompt
caching, structured output, and retries. ``Settings.fake_llm`` swaps in a
deterministic offline backend so the whole pipeline can be exercised (and
tested) without an API key.
"""

from __future__ import annotations

import logging
import os
import typing
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from teaching_assistant.config import PLANNER_MAX_TOKENS, WRITER_MAX_TOKENS, Settings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Models that take `thinking: {type: "adaptive"}` and `output_config.effort`.
# Older models reject both, so we simply do not send them.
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
# unattended run does not die on one refused chapter.
REFUSAL_FALLBACK_BETA = "server-side-fallback-2026-07-01"

REQUEST_TIMEOUT_SECONDS = 900.0


class LLMError(RuntimeError):
    """A model call failed in a way the pipeline cannot paper over."""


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


# --------------------------------------------------------------------------
# Real backend
# --------------------------------------------------------------------------


class Brain:
    """Claude, configured for this pipeline."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._clients: dict[tuple[str, bool], Any] = {}
        # Flipped off automatically if the account or model rejects the beta.
        self._use_refusal_fallback = os.environ.get("TA_REFUSAL_FALLBACK", "1") not in ("0", "false", "no")

    # -- client construction ------------------------------------------------

    def _model_for(self, role: str) -> str:
        return self.settings.writer_model if role == "writer" else self.settings.planner_model

    def _max_tokens_for(self, role: str) -> int:
        return WRITER_MAX_TOKENS if role == "writer" else PLANNER_MAX_TOKENS

    def _client(self, role: str, with_fallback: bool):
        key = (role, with_fallback)
        if key in self._clients:
            return self._clients[key]

        from langchain_anthropic import ChatAnthropic

        model = self._model_for(role)
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": self._max_tokens_for(role),
            # Large max_tokens must stream or the HTTP request can time out.
            "streaming": True,
            "default_request_timeout": REQUEST_TIMEOUT_SECONDS,
            "max_retries": 3,
        }
        if supports_adaptive(model):
            # Current models take adaptive thinking; `budget_tokens` is gone.
            kwargs["thinking"] = {"type": "adaptive"}
            kwargs["output_config"] = {"effort": self.settings.effort}
        if with_fallback:
            kwargs["betas"] = [REFUSAL_FALLBACK_BETA]
            kwargs["model_kwargs"] = {"fallbacks": "default"}

        # Note: temperature is deliberately unset. Current Claude models reject
        # sampling parameters outright.
        client = ChatAnthropic(**kwargs)
        self._clients[key] = client
        return client

    # -- calling ------------------------------------------------------------

    @staticmethod
    def _is_unsupported_option_error(exc: Exception) -> bool:
        message = str(exc).lower()
        return ("fallback" in message or "beta" in message) and (
            "400" in message or "invalid" in message or "unsupported" in message or "not supported" in message
        )

    def _invoke(self, runnable_for, messages: list[Any], role: str):
        """Run a call, dropping the refusal-fallback beta if it is not accepted."""
        if self._use_refusal_fallback:
            try:
                return runnable_for(True).invoke(messages)
            except Exception as exc:  # noqa: BLE001 - inspected, then re-raised
                if not self._is_unsupported_option_error(exc):
                    raise
                log.warning("refusal fallback unavailable on this account/model; continuing without it")
                self._use_refusal_fallback = False
                self._clients.clear()
        return runnable_for(False).invoke(messages)

    def structured(
        self,
        schema: type[T],
        *,
        system: Any,
        user: str,
        role: str = "planner",
        retries: int = 1,
    ) -> T:
        """Call Claude and get back a validated instance of ``schema``.

        Uses Claude's native structured output (``json_schema``) rather than
        forced tool calling, which is incompatible with adaptive thinking.
        """
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [SystemMessage(content=system), HumanMessage(content=user)]

        def runnable_for(with_fallback: bool):
            return self._client(role, with_fallback).with_structured_output(schema, method="json_schema")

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
                if attempt >= retries:
                    break
                log.warning("model call failed (attempt %d/%d): %s", attempt + 1, retries + 1, exc)

        raise LLMError(f"could not get a valid {schema.__name__} from {self._model_for(role)}: {last_error}") from last_error

    def text(self, *, system: Any, user: str, role: str = "planner", tools: list[dict] | None = None) -> str:
        """A plain text call, optionally with Anthropic server-side tools bound."""
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [SystemMessage(content=system), HumanMessage(content=user)]

        def runnable_for(with_fallback: bool):
            client = self._client(role, with_fallback)
            return client.bind_tools(tools) if tools else client

        response = self._invoke(runnable_for, messages, role)
        return _message_text(response)

    def models_used(self) -> dict[str, str]:
        return {"planner": self.settings.planner_model, "writer": self.settings.writer_model}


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


def build_brain(settings: Settings) -> Brain | _FakeBrain:
    """Pick the real or offline backend based on settings and credentials."""
    if settings.fake_llm:
        return _FakeBrain(settings)
    if not settings.has_api_key():
        raise LLMError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or run with --dry-run to exercise the pipeline offline."
        )
    return Brain(settings)
