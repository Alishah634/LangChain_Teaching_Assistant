"""Command line entry point."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from teaching_assistant import __version__
from teaching_assistant.config import VALID_EFFORTS, Settings, load_settings

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Turn a book or paper into a triaged curriculum, study guides and test prep.",
)
console = Console()

STAGE_STYLE = {
    "acquire": "cyan",
    "extract": "cyan",
    "research": "magenta",
    "drafts": "yellow",
    "triage": "blue",
    "syllabus": "blue",
    "write": "green",
    "render": "green",
    "done": "bold green",
}


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        datefmt="%H:%M:%S",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=verbose, markup=False)],
    )
    if verbose:
        return
    # Provider SDKs are extremely chatty at INFO (per-engine search failures,
    # per-call notices, per-retry lines) and drown out the pipeline's own
    # progress. `--verbose` turns them back on.
    for noisy in ("httpx", "httpcore", "urllib3", "anthropic", "primp", "ddgs", "duckduckgo_search"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    for very_noisy in ("google_genai", "google.genai", "google.auth", "langchain_google_genai"):
        logging.getLogger(very_noisy).setLevel(logging.ERROR)


def _progress(stage: str, message: str) -> None:
    style = STAGE_STYLE.get(stage, "white")
    console.print(f"[{style}]{stage:>8}[/] {message}")


def _settings_from(
    goal: str | None, profile: str, level: str, hours: float | None, out: Path | None,
    inbox: Path | None, planner_model: str | None, writer_model: str | None, effort: str | None,
    concurrency: int | None, attempts: int | None, no_research: bool, no_verify: bool,
    no_pdf: bool, force: bool, max_guides: int | None, dry_run: bool,
) -> Settings:
    return load_settings(
        goal=goal,
        profile=profile,
        level=level,
        budget_hours=hours,
        output_dir=out,
        inbox_dir=inbox,
        planner_model=planner_model,
        writer_model=writer_model,
        effort=effort,
        concurrency=concurrency,
        max_attempts=attempts,
        research=False if no_research else None,
        verify=False if no_verify else None,
        pdf=False if no_pdf else None,
        force=force or None,
        max_guides=max_guides,
        fake_llm=dry_run or None,
    )


@app.command()
def study(
    source: str = typer.Argument(..., help="A file path, URL, arXiv id, DOI, or a title to search for."),
    goal: str = typer.Option(None, "--goal", "-g", help="What you want out of it, in your own words."),
    profile: str = typer.Option("job", "--profile", "-p", help="job | exam | both"),
    level: str = typer.Option("intermediate", "--level", "-l", help="beginner | intermediate | advanced"),
    hours: float = typer.Option(None, "--hours", help="Total study time budget, in hours."),
    out: Path = typer.Option(None, "--out", "-o", help="Output directory (default: ./output)."),
    planner_model: str = typer.Option(None, "--planner-model", help="Model for research, triage and syllabus."),
    writer_model: str = typer.Option(None, "--writer-model", help="Model for drafts and study material."),
    effort: str = typer.Option(None, "--effort", help=f"Reasoning effort: {' | '.join(VALID_EFFORTS)}"),
    concurrency: int = typer.Option(None, "--concurrency", "-j", help="Chapters/modules processed in parallel."),
    attempts: int = typer.Option(None, "--attempts", help="Max write-and-audit attempts per module (default 3)."),
    max_guides: int = typer.Option(None, "--max-modules", help="Stop after this many modules (useful for a trial run)."),
    no_research: bool = typer.Option(False, "--no-research", help="Skip the web research stage."),
    no_verify: bool = typer.Option(False, "--no-verify", help="Skip the independent coverage audit."),
    no_pdf: bool = typer.Option(False, "--no-pdf", help="Skip PDF rendering."),
    force: bool = typer.Option(False, "--force", "-f", help="Ignore cached stages and rebuild from scratch."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Run the full pipeline offline with placeholder text."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Build a complete study pack from one book or paper."""
    _setup_logging(verbose)
    from teaching_assistant.pipeline import run

    settings = _settings_from(
        goal, profile, level, hours, out, None, planner_model, writer_model, effort,
        concurrency, attempts, no_research, no_verify, no_pdf, force, max_guides, dry_run,
    )
    from teaching_assistant.llm import FatalLLMError

    try:
        result = run(source, settings, _progress)
    except FatalLLMError as exc:
        # Already a full explanation with the ways out; do not bury it.
        console.print()
        console.print(str(exc), highlight=False)
        raise typer.Exit(1) from exc
    except Exception as exc:  # noqa: BLE001 - the CLI reports, it does not traceback at the user
        console.print(f"\n[red]Failed:[/] {exc}")
        if verbose:
            console.print_exception()
        raise typer.Exit(1) from exc

    console.print()
    table = Table(title=result.pack.source.title, show_header=False, box=None, pad_edge=False)
    table.add_row("Output", str(result.out_dir))
    table.add_row("Start here", str(result.out_dir / "00-START-HERE.md"))
    table.add_row("Browse", str(result.out_dir / "index.html"))
    table.add_row("Modules", str(result.manifest["modules"]))
    table.add_row("Flashcards", str(result.manifest["flashcards"]))
    table.add_row("Questions", str(result.manifest["questions"]))
    table.add_row("Time", f"{result.seconds:.0f}s")
    console.print(table)


@app.command()
def watch(
    inbox: Path = typer.Option(None, "--inbox", "-i", help="Folder to watch (default: ./inbox)."),
    out: Path = typer.Option(None, "--out", "-o", help="Output directory (default: ./output)."),
    interval: float = typer.Option(20.0, "--interval", help="Seconds between polls."),
    goal: str = typer.Option(None, "--goal", "-g", help="Default goal applied to everything dropped in."),
    profile: str = typer.Option("job", "--profile", "-p", help="job | exam | both"),
    level: str = typer.Option("intermediate", "--level", "-l"),
    planner_model: str = typer.Option(None, "--planner-model"),
    writer_model: str = typer.Option(None, "--writer-model"),
    effort: str = typer.Option(None, "--effort"),
    concurrency: int = typer.Option(None, "--concurrency", "-j"),
    attempts: int = typer.Option(None, "--attempts"),
    once: bool = typer.Option(False, "--once", help="Process what is waiting, then exit (for cron)."),
    no_research: bool = typer.Option(False, "--no-research"),
    no_verify: bool = typer.Option(False, "--no-verify"),
    no_pdf: bool = typer.Option(False, "--no-pdf"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run continuously, building a study pack for anything dropped in the inbox."""
    _setup_logging(verbose)
    from teaching_assistant.watch import process_once
    from teaching_assistant.watch import watch as watch_loop

    settings = _settings_from(
        goal, profile, level, None, out, inbox, planner_model, writer_model, effort,
        concurrency, attempts, no_research, no_verify, no_pdf, False, None, False,
    )
    from teaching_assistant.llm import credential_problems

    problems = credential_problems(settings)
    if problems:
        for problem in problems:
            console.print(f"[red]{problem}[/]")
        console.print("Fix these in .env before starting the daemon, or run `ta doctor`.")
        raise typer.Exit(1)

    if once:
        count = process_once(settings, _progress)
        console.print(f"processed {count} source(s)")
        return
    watch_loop(settings, interval=interval, progress=_progress)


@app.command()
def serve(
    out: Path = typer.Option(None, "--out", "-o", help="Directory to serve (default: ./output)."),
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8777, "--port"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Serve the output folder over HTTP for browsing on your network."""
    _setup_logging(verbose)
    from teaching_assistant.render import write_root_catalog
    from teaching_assistant.serve import serve as serve_dir

    settings = load_settings(output_dir=out)
    write_root_catalog(settings.output_dir)
    console.print(f"[green]Serving[/] {settings.output_dir} on http://{host}:{port}/")
    serve_dir(settings.output_dir, host=host, port=port)


@app.command()
def doctor(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Check that the environment is ready to run."""
    _setup_logging(verbose)
    from teaching_assistant.llm import (
        DEFAULT_PROVIDER,
        LLMError,
        chapter_budget,
        check_model_available,
        credential_problems,
        load_chat_class,
        parse_model_spec,
    )

    settings = load_settings()
    default_provider = os.environ.get("TA_PROVIDER", DEFAULT_PROVIDER)

    table = Table(title=f"teaching-assistant {__version__}", show_header=True)
    table.add_column("Check")
    table.add_column("Status")

    def add(name: str, ok: bool, detail: str = "") -> None:
        table.add_row(name, f"[green]ok[/] {detail}" if ok else f"[red]missing[/] {detail}")

    problems_extra: list[str] = []
    add("Python", sys.version_info >= (3, 10), f"{sys.version_info.major}.{sys.version_info.minor}")
    for module, label, hint in [
        ("pypdf", "pypdf (PDF reading)", "pip install -r requirements.txt"),
        ("ebooklib", "EbookLib (EPUB reading)", "pip install -r requirements.txt"),
        ("bs4", "beautifulsoup4 (HTML)", "pip install -r requirements.txt"),
        ("reportlab", "reportlab (PDF output)", "pip install -r requirements.txt"),
        ("ddgs", "ddgs (web search fallback)", "optional: pip install ddgs"),
    ]:
        try:
            __import__(module)
            add(label, True)
        except ImportError:
            add(label, False, hint)

    # Each configured role, with its provider package and credentials.
    for role, spec in (("planner", settings.planner_model), ("writer", settings.writer_model)):
        try:
            provider, model = parse_model_spec(spec, default_provider)
        except LLMError as exc:
            add(f"{role} model", False, str(exc))
            continue
        try:
            load_chat_class(provider)
        except LLMError as exc:
            add(f"{role} model", False, str(exc))
            continue
        # The package being importable does not mean the model exists.
        unavailable = check_model_available(provider, model)
        add(f"{role} model", unavailable is None, unavailable or f"{provider.name}:{model}")
        if unavailable:
            problems_extra.append(f"{role}: {unavailable}")

    problems = credential_problems(settings) + problems_extra
    add("Credentials", not credential_problems(settings), "; ".join(credential_problems(settings)) or "")
    add("Inbox", settings.inbox_dir.exists(), str(settings.inbox_dir))
    add("Output", settings.output_dir.exists(), str(settings.output_dir))
    console.print(table)

    try:
        planner, planner_model = parse_model_spec(settings.planner_model, default_provider)
        writer, writer_model = parse_model_spec(settings.writer_model, default_provider)
        console.print(
            f"\nPlanner: [cyan]{planner.name}:{planner_model}[/]   "
            f"Writer: [cyan]{writer.name}:{writer_model}[/]   "
            f"Effort: [cyan]{settings.effort}[/]   "
            f"Attempts/module: [cyan]{settings.max_attempts}[/]   "
            f"Parallelism: [cyan]{settings.concurrency}[/]"
        )
        single, _ = chapter_budget(writer)
        console.print(
            f"Chapters over [cyan]{single:,}[/] characters are read in slices "
            f"(set TA_CHAPTER_CHARS to change)."
        )
        missing = [
            name
            for name, on in [
                ("adaptive thinking + effort", writer.adaptive_thinking),
                ("prompt caching", writer.prompt_cache_blocks),
                ("provider-hosted web search", planner.server_web_search),
            ]
            if not on
        ]
        if missing:
            console.print(
                f"[yellow]Not available on this provider:[/] {', '.join(missing)}. "
                "The pipeline still runs; see docs/MODELS.md."
            )
    except LLMError:
        pass

    if problems:
        raise typer.Exit(1)


@app.command()
def providers() -> None:
    """List the model providers you can use, and what each one supports."""
    from teaching_assistant.llm import DEFAULT_PROVIDER, PROVIDERS

    console.print("[bold]Model providers[/]\n")
    for name, provider in PROVIDERS.items():
        extras = []
        if provider.adaptive_thinking:
            extras.append("thinking+effort")
        if provider.prompt_cache_blocks:
            extras.append("prompt caching")
        if provider.server_web_search:
            extras.append("hosted web search")

        default = " [dim](default provider)[/]" if name == DEFAULT_PROVIDER else ""
        console.print(f"[bold cyan]{name}:<model>[/]{default}")
        console.print(f"    install     pip install {provider.install}")
        credential = provider.api_key_env or "provider's own default credentials"
        if provider.base_url_env:
            credential += f"  (+ {provider.base_url_env})"
        console.print(f"    credential  {credential}")
        schema = "native structured output" if provider.structured_method == "json_schema" else "tool calling"
        console.print(f"    schema      {schema}")
        console.print(f"    extras      {', '.join(extras) if extras else '[dim]none[/]'}")
        if provider.notes:
            console.print(f"    [dim]{provider.notes}[/]")
        console.print()

    console.print(
        "Set the two stages independently:\n"
        "  [cyan]TA_PLANNER_MODEL=anthropic:claude-opus-5[/]   (research, triage, syllabus, audit)\n"
        "  [cyan]TA_WRITER_MODEL=ollama:qwen2.5:14b[/]         (chapter reads and study material)\n"
        "Or for one run:\n"
        "  [cyan]ta study book.pdf --writer-model openai:gpt-5[/]\n\n"
        "Full guide with exact model names: [bold]docs/MODELS.md[/]"
    )


if __name__ == "__main__":  # pragma: no cover
    app()
