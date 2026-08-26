"""Browsable HTML indexes, so the output is usable over a home network.

These are plain static files with no external assets: point any web server (or
``ta serve``) at the output directory and everything is reachable in a browser.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

CSS = """
:root{color-scheme:light dark;--bg:#ffffff;--fg:#18181b;--muted:#6b7280;--line:#e4e4e7;
--card:#fafafa;--accent:#1d4ed8;--chip:#eef2ff;--chipfg:#3730a3}
@media (prefers-color-scheme:dark){:root{--bg:#0d0d0f;--fg:#ededf0;--muted:#9ca3af;
--line:#27272a;--card:#151518;--accent:#7ea2ff;--chip:#1e213a;--chipfg:#c7d2fe}}
*{box-sizing:border-box}
body{margin:0;padding:2.5rem 1.25rem 5rem;background:var(--bg);color:var(--fg);
font:16px/1.6 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:860px;margin:0 auto}
h1{font-size:1.9rem;line-height:1.25;margin:0 0 .35rem}
h2{font-size:1.15rem;margin:2.4rem 0 .9rem;padding-bottom:.4rem;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);margin:0 0 1.5rem}
a{color:var(--accent)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:1rem 1.15rem;margin:0 0 .85rem}
.card h3{margin:0 0 .3rem;font-size:1.02rem}
.card p{margin:.2rem 0 .6rem;color:var(--muted);font-size:.93rem}
.links a{display:inline-block;margin:0 .8rem .2rem 0;font-size:.9rem;text-decoration:none}
.links a:hover{text-decoration:underline}
.chip{display:inline-block;background:var(--chip);color:var(--chipfg);border-radius:999px;
padding:.13rem .6rem;font-size:.76rem;margin-right:.35rem}
.stats{display:flex;flex-wrap:wrap;gap:.5rem;margin:0 0 1.6rem}
.stat{border:1px solid var(--line);border-radius:9px;padding:.5rem .8rem;font-size:.85rem}
.stat b{display:block;font-size:1.25rem}
.empty{color:var(--muted);font-style:italic}
"""


def _page(title: str, body: str) -> str:
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        f"<title>{escape(title)}</title><style>{CSS}</style></head>"
        f"<body><main>{body}</main></body></html>"
    )


def write_pack_index(pack, out_dir: Path, module_pdfs: list[tuple[int, str, Path]]) -> Path:
    """One study pack's landing page."""
    modules = {m.order: m for m in (pack.curriculum.modules if pack.curriculum else [])}
    segments = {s.id: s for s in pack.source.segments}
    studied = sum(1 for v in pack.verdicts if v.read_mode == "study")
    minutes = sum(v.est_minutes for v in pack.verdicts if v.read_mode in ("study", "skim"))

    body = [
        f"<h1>{escape(pack.source.title)}</h1>",
        f"<p class='sub'>{escape(pack.goal)}</p>",
        "<div class='stats'>",
        f"<div class='stat'><b>{len(pack.guides)}</b>modules</div>",
        f"<div class='stat'><b>{studied}/{len(pack.verdicts)}</b>chapters worth studying</div>",
        f"<div class='stat'><b>{minutes // 60}h {minutes % 60:02d}m</b>planned</div>",
        f"<div class='stat'><b>{sum(len(g.flashcards) for g in pack.guides)}</b>flashcards</div>",
        f"<div class='stat'><b>{sum(len(g.practice) for g in pack.guides)}</b>questions</div>",
        "</div>",
        "<div class='card'><h3>Start here</h3>"
        "<p>The reading plan: what to study, what to skip, and in what order.</p>"
        "<div class='links'><a href='00-START-HERE.md'>Plan</a>"
        "<a href='syllabus.md'>Syllabus</a><a href='research-brief.md'>Research brief</a>"
        "<a href='coverage-report.md'>Coverage report</a></div></div>",
        "<h2>Test prep</h2>",
        "<div class='card'><div class='links'>"
        "<a href='test-prep/flashcards.csv'>flashcards.csv (Anki)</a>"
        "<a href='test-prep/mock-exam.md'>Mock exam</a>"
        "<a href='test-prep/answer-key.md'>Answer key</a></div></div>",
        "<h2>Modules</h2>",
    ]

    if not pack.guides:
        body.append("<p class='empty'>No modules were generated.</p>")
    for guide in sorted(pack.guides, key=lambda g: g.module_order):
        module = modules.get(guide.module_order)
        if module is None:
            continue
        stem = f"{module.order:02d}"
        covered = ", ".join(segments[sid].label for sid in module.segment_ids if sid in segments)
        has_pdf = any(order == module.order for order, _, _ in module_pdfs)
        links = [
            f"<a href='cheatsheets/{stem}.md'>Cheat sheet</a>",
            f"<a href='guides/{stem}.md'>Full guide</a>",
            f"<a href='deep-dives/{stem}.md'>Deep dive</a>",
        ]
        if has_pdf:
            links.append(f"<a href='pdf/{stem}.pdf'>PDF</a>")
        body.append(
            f"<div class='card'><h3>{module.order}. {escape(guide.title)}</h3>"
            f"<p>{escape(module.objective)}</p>"
            f"<span class='chip'>{escape(covered)}</span>"
            f"<span class='chip'>{module.est_minutes} min</span>"
            f"<div class='links'>{''.join(links)}</div></div>"
        )

    body += [
        "<h2>Reference</h2>",
        "<div class='card'><p>The per-chapter first drafts everything was built from, and the "
        "machine-readable record.</p><div class='links'>"
        "<a href='chapter-drafts/'>Chapter drafts</a>"
        "<a href='data/studypack.json'>studypack.json</a></div></div>",
    ]
    path = out_dir / "index.html"
    path.write_text(_page(pack.source.title, "".join(body)), encoding="utf-8")
    return path


def write_root_catalog(output_dir: Path) -> Path:
    """The top-level list of every study pack produced so far."""
    entries = []
    for manifest_path in sorted(output_dir.glob("*/data/manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - a half-written pack should not break the index
            continue
        entries.append((manifest_path.parent.parent.name, manifest))
    entries.sort(key=lambda pair: pair[1].get("generated_at", ""), reverse=True)

    body = [
        "<h1>Study packs</h1>",
        f"<p class='sub'>{len(entries)} generated from books and papers.</p>",
    ]
    if not entries:
        body.append("<p class='empty'>Nothing yet. Drop a PDF in the inbox, or add a link to links.txt.</p>")
    for folder, manifest in entries:
        body.append(
            f"<div class='card'><h3><a href='{escape(folder)}/index.html'>"
            f"{escape(manifest.get('title', folder))}</a></h3>"
            f"<p>{escape(manifest.get('goal', ''))}</p>"
            f"<span class='chip'>{manifest.get('modules', 0)} modules</span>"
            f"<span class='chip'>{manifest.get('flashcards', 0)} cards</span>"
            f"<span class='chip'>{manifest.get('questions', 0)} questions</span>"
            f"<span class='chip'>{escape(str(manifest.get('generated_at', ''))[:16])}</span></div>"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "index.html"
    path.write_text(_page("Study packs", "".join(body)), encoding="utf-8")
    return path
