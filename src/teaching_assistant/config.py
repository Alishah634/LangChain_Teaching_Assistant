"""Runtime settings, resolved from CLI flags then environment then defaults."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# `claude-opus-5` is the current top-tier model. Both stages default to it;
# override per stage with TA_PLANNER_MODEL / TA_WRITER_MODEL if you want to
# trade quality for cost on the token-heavy writing stage.
DEFAULT_PLANNER_MODEL = "claude-opus-5"
DEFAULT_WRITER_MODEL = "claude-opus-5"

# Anthropic requires streaming for very large max_tokens; we stream everywhere,
# so these can be generous. Guides are long documents.
PLANNER_MAX_TOKENS = 32_000
WRITER_MAX_TOKENS = 32_000

VALID_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def slugify(text: str, max_length: int = 60) -> str:
    """Filesystem-safe slug used for output directory names."""
    text = re.sub(r"[^\w\s-]", "", text.lower()).strip()
    text = re.sub(r"[\s_-]+", "-", text)
    return text[:max_length].strip("-") or "untitled"


@dataclass
class Settings:
    """Everything the pipeline needs to run one source end to end."""

    # What the learner wants out of the source.
    goal: str = "Learn the practical, job-usable core of this material."
    profile: str = "job"  # job | exam | both
    level: str = "intermediate"  # beginner | intermediate | advanced
    budget_hours: float | None = None

    # Models and generation.
    planner_model: str = field(default_factory=lambda: _env("TA_PLANNER_MODEL", DEFAULT_PLANNER_MODEL))
    writer_model: str = field(default_factory=lambda: _env("TA_WRITER_MODEL", DEFAULT_WRITER_MODEL))
    effort: str = field(default_factory=lambda: _env("TA_EFFORT", "high"))
    concurrency: int = field(default_factory=lambda: _env_int("TA_CONCURRENCY", 4))

    # Behaviour.
    research: bool = True
    verify: bool = True
    # Up to this many generation attempts per module; each rejected attempt is
    # rewritten using the verifier's specific complaints.
    max_attempts: int = field(default_factory=lambda: _env_int("TA_MAX_ATTEMPTS", 3))
    pdf: bool = True
    force: bool = False
    max_guides: int | None = None
    include_supporting: bool = True
    fake_llm: bool = False  # deterministic offline backend, used by tests and --dry-run

    # Paths.
    output_dir: Path = field(default_factory=lambda: Path(_env("TA_OUTPUT_DIR", "output")))
    inbox_dir: Path = field(default_factory=lambda: Path(_env("TA_INBOX_DIR", "inbox")))

    def __post_init__(self) -> None:
        if self.effort not in VALID_EFFORTS:
            raise ValueError(f"effort must be one of {VALID_EFFORTS}, got {self.effort!r}")
        if self.profile not in ("job", "exam", "both"):
            raise ValueError(f"profile must be job|exam|both, got {self.profile!r}")
        self.output_dir = Path(self.output_dir)
        self.inbox_dir = Path(self.inbox_dir)
        self.concurrency = max(1, self.concurrency)
        self.max_attempts = min(5, max(1, self.max_attempts))

    @property
    def audience_note(self) -> str:
        """A sentence the prompts use to describe who they are writing for."""
        aim = {
            "job": "applying this at work and passing technical interviews about it",
            "exam": "passing an exam or certification on this material",
            "both": "both passing an exam on this material and applying it at work",
        }[self.profile]
        return f"a {self.level} learner focused on {aim}"

    def credentials_ok(self) -> bool:
        """True if the configured providers have the credentials they need."""
        from teaching_assistant.llm import credential_problems

        return not credential_problems(self)


def load_settings(**overrides) -> Settings:
    """Load .env, then build Settings with any explicit overrides applied."""
    load_dotenv(override=False)
    clean = {k: v for k, v in overrides.items() if v is not None}
    return Settings(**clean)
