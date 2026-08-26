"""Command line entry point."""

from __future__ import annotations

import logging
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
    for noisy in ("httpx", "httpcore", "urllib3", "anthropic", "primp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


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
    try:
        result = run(source, settings, _progress)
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
    if not settings.has_api_key():
        console.print("[red]ANTHROPIC_API_KEY is not set.[/] Add it to .env before starting the daemon.")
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
    settings = load_settings()
    table = Table(title=f"teaching-assistant {__version__}", show_header=True)
    table.add_column("Check")
    table.add_column("Status")

    def add(name: str, ok: bool, detail: str = "") -> None:
        table.add_row(name, f"[green]ok[/] {detail}" if ok else f"[red]missing[/] {detail}")

    add("Python", sys.version_info >= (3, 10), f"{sys.version_info.major}.{sys.version_info.minor}")
    for module, label in [
        ("langchain_anthropic", "langchain-anthropic"),
        ("pypdf", "pypdf"),
        ("ebooklib", "EbookLib"),
        ("bs4", "beautifulsoup4"),
        ("reportlab", "reportlab"),
        ("ddgs", "ddgs (web search fallback)"),
    ]:
        try:
            __import__(module)
            add(label, True)
        except ImportError:
            add(label, False, "pip install -r requirements.txt")

    add("ANTHROPIC_API_KEY", settings.has_api_key(), "" if settings.has_api_key() else "set it in .env")
    add("Inbox", settings.inbox_dir.exists(), str(settings.inbox_dir))
    add("Output", settings.output_dir.exists(), str(settings.output_dir))
    console.print(table)
    console.print(
        f"\nPlanner model: [cyan]{settings.planner_model}[/]   "
        f"Writer model: [cyan]{settings.writer_model}[/]   "
        f"Effort: [cyan]{settings.effort}[/]   "
        f"Attempts/module: [cyan]{settings.max_attempts}[/]"
    )
    if not settings.has_api_key():
        raise typer.Exit(1)


if __name__ == "__main__":  # pragma: no cover
    app()
