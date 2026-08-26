# Teaching Assistant

Give it a book or a paper. It reads the whole thing, works out which parts are
worth your time, and builds the study material — a syllabus, cheat sheets,
in-depth explanations as labelled PDFs, Anki flashcards, and a mock exam with an
answer key.

The point is not "summarise this book". The point is **not reading the parts you
don't need**. Every chapter gets an explicit verdict — study, skim, reference or
skip — with page numbers and a blunt reason, so you know what to open and what
to leave alone.

Runs as a one-off command, or as a daemon that watches a folder 24/7. Works with
Claude, GPT, Gemini, Bedrock, Groq, Mistral, or a local Ollama model.

```bash
./setup.sh                                    # install
echo "ANTHROPIC_API_KEY=sk-ant-..." >> .env   # add your key
ta study ~/books/ddia.pdf --goal "Get job-ready on distributed systems"
```

📖 **[docs/USAGE.md](docs/USAGE.md)** — the full walkthrough: every command, every
output file, and how to actually study from them.
🤖 **[docs/MODELS.md](docs/MODELS.md)** — which models work, how to set each one
up, and how to run it cheaply or entirely offline.

---

## How it works

The pipeline reads every chapter *before* it decides anything, which is what
lets it plan against the whole work rather than a table of contents.

| Stage | What happens | Why it is separate |
|---|---|---|
| **0. Ingest** | Parse the file, chunk it by chapter using the PDF's own bookmarks, the EPUB spine, or heading detection | Page-accurate chapter boundaries are what make "read pp. 151–172" possible |
| **1. First drafts** | Read each chapter **in isolation** and write an exhaustive draft: every concept, fact, formula, example, and practical takeaway | One chapter at a time means nothing competes for context. These drafts are the source of truth for everything downstream |
| **2. Triage & syllabus** | With all drafts in hand, decide each chapter's fate, then group the survivors into modules | Compact drafts of 50 chapters fit in one call where 50 chapters of prose would not |
| **3. Write** | Per module: a cheat sheet, concepts, a worked example, practice questions, flashcards, and a long-form explanatory summary | Two calls per module so neither the cheat sheet nor the deep dive is squeezed by the other's token budget |
| **4. Audit** | A **separate** pass checks the finished material back against the stage-1 drafts for missing concepts and for material that is accurate but useless | Catching omissions is the whole game. A guide that reads beautifully while dropping four of a chapter's concepts is the failure long inputs make most likely |

Stage 4 rejects work. When it does, stage 3 runs again with the auditor's
specific complaints — up to 3 attempts (`--attempts`). If a module is never
accepted, the best version is kept and its remaining gaps are written into
`coverage-report.md` rather than hidden.

Every stage is cached. A run that dies at chapter 40 of 50 resumes at chapter 41.

---

## What you get

```
output/designing-data-intensive-applications/
├── 00-START-HERE.md        ← the reading plan: triage table, page pointers, sequence
├── syllabus.md             ← modules, objectives, outcomes, deliverables
├── research-brief.md       ← what the wider world says about this work
├── coverage-report.md      ← what the independent audit found
├── index.html              ← browsable landing page
├── cheatsheets/01.md       ← bulleted core concepts, the print-and-pin layer
├── guides/01.md            ← full study guide: concepts, worked example, practice
├── deep-dives/01.md        ← in-depth explanatory summary
├── pdf/01.pdf              ← labelled, bookmarked PDF per module
├── pdf/00-…-study-pack.pdf ← everything in one document
├── test-prep/
│   ├── flashcards.csv      ← Anki-ready, tagged by module and topic
│   ├── mock-exam.md        ← recall, applied, interview and debug questions
│   └── answer-key.md
└── chapter-drafts/s01-….md ← the raw per-chapter record everything was built from
```

The per-module PDFs carry a labelled cover (module number, chapters covered,
page ranges, time budget, objective, what to build) and a bookmark outline, so
they are usable on a tablet away from the machine that made them.

`flashcards.csv` starts with Anki's import directives, so **File → Import** picks
up the separator, note type and tag column without any configuration.

---

## Usage

```bash
# a local file
ta study ~/books/ddia.pdf --goal "Get job-ready on distributed data systems"

# a paper, by link or arXiv id
ta study https://arxiv.org/abs/1706.03762 --goal "Understand transformers well enough to implement one"
ta study 2103.00020 --profile exam

# exam-focused, with a time budget
ta study ~/books/textbook.epub --profile exam --level beginner --hours 12

# try the shape of the output before spending tokens on a real run
ta study ~/books/big.pdf --max-modules 2

# exercise the whole pipeline offline, with placeholder text and no API calls
ta study tests/fixtures/sample_book.pdf --dry-run
```

Useful flags: `--profile job|exam|both`, `--level`, `--hours`, `--attempts`,
`--concurrency`, `--effort low|medium|high|xhigh|max`, `--no-research`,
`--no-verify`, `--no-pdf`, `--force`, `--out`.

`ta doctor` checks the install and shows the models in use.

---

## Running it 24/7

Two ways in, both designed to work from a phone or a file manager rather than a
shell:

- **drop a file** into the inbox directory
- **append a link** (URL, arXiv id or DOI) to `inbox/links.txt`

Processed files move to `inbox/processed/`, and handled links are commented out
in place with a timestamp, so `links.txt` doubles as a log. A source that fails
is retried twice more, then quarantined in `inbox/failed/` — one bad PDF never
stops the queue.

```bash
ta watch                  # poll forever
ta watch --once           # process what is waiting, then exit (for cron)
ta serve --port 8777      # browse everything at http://<server>:8777/
```

### systemd (a Linux home server)

```bash
sudo cp deploy/teaching-assistant*.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now teaching-assistant teaching-assistant-web
journalctl -u teaching-assistant -f
```

Edit the paths in the unit files first. `Restart=always` covers crashes and
reboots; `SIGTERM` lets the current source finish before shutdown.

### Docker

```bash
cp .env.example .env      # add your key
docker compose up -d
```

Drop files into `./data/inbox`, read results at `http://<server>:8777/`.

### cron

```cron
*/15 * * * * cd /opt/teaching-assistant && .venv/bin/ta watch --once >> /var/log/ta.log 2>&1
```

**On the poll loop:** it polls rather than using inotify because the inbox
usually lives on a network share, and SMB/NFS do not deliver filesystem events
reliably. A file is only picked up once its size stops changing, so a large PDF
still copying over the network is never read half-written.

**On the web view:** `ta serve` is a static file server with no authentication.
Keep it on a trusted network, or put a reverse proxy in front of it.

---

## Configuration

Everything is settable by flag or in `.env`:

| Variable | Default | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | or the key for whichever provider you use |
| `TA_PROVIDER` | `anthropic` | provider used when a model name has no `provider:` prefix |
| `TA_PLANNER_MODEL` | `claude-opus-5` | research, triage, syllabus, audit |
| `TA_WRITER_MODEL` | `claude-opus-5` | chapter drafts and study material — the token-heavy stage |
| `TA_EFFORT` | `high` | `low` … `max`, Anthropic only |
| `TA_MAX_TOKENS` | per provider | output cap per call; lower for small-context models |
| `TA_CONCURRENCY` | `4` | chapters/modules in parallel |
| `TA_MAX_ATTEMPTS` | `3` | write-and-audit attempts per module |
| `TA_OUTPUT_DIR` | `output` | point this at a shared folder to make results reachable |
| `TA_INBOX_DIR` | `inbox` | |

Models are written `provider:model`, and the two stages are independent — so a
strong model can make the decisions while a cheap or local one does the volume:

```bash
TA_PLANNER_MODEL=anthropic:claude-opus-5     # ~4 calls per book
TA_WRITER_MODEL=ollama:qwen2.5:14b           # one call per chapter, free
```

`ta providers` lists every provider with its install command and capabilities.

**Cost.** A full book is a lot of tokens: one call per chapter, then two to four
per module. The stable half of every prompt is marked cacheable, so the
per-chapter calls read the shared prefix from cache rather than re-paying for it.
To spend less, set `TA_WRITER_MODEL=claude-sonnet-5` (the drafts and guides are
the bulk of the spend) or lower `TA_EFFORT`. Try `--max-modules 2` first on
anything large.

---

## Design notes

**Why per-chapter drafts before planning.** Deciding what matters from a table of
contents means guessing. Reading everything first costs one call per chapter and
makes every later decision evidence-based — and because the drafts are compact,
the planner can hold the entire work in view at once.

**Why a separate auditor.** Asking the writer to check its own work grades the
intent rather than the output. The auditor is a distinct call with a distinct
framing, given the drafts and the finished material and nothing about how the
material came to be, so it evaluates what a learner would actually receive.

**Why the model layer is one file.** `llm.py` holds a provider registry with
per-provider capability flags, so the pipeline asks for the good path — native
structured output, adaptive thinking, reasoning effort, prompt caching, hosted
web search — and silently takes the plain one where a provider cannot offer it.
Adding a provider is a dozen lines. On Anthropic, structured output uses the
native `json_schema` mode rather than forced tool calling, because forced tool
calls are incompatible with adaptive thinking and this pipeline wants both.

**Why ReportLab for PDFs.** It is pure Python. A daemon on a home server should
not depend on cairo, pango or LaTeX being installed and staying installed. The
cost is a deliberate Markdown subset — headings, lists, fenced code, tables,
blockquotes, rules, inline emphasis — which is what the generated material uses.

**Scanned PDFs are not handled.** There is no OCR; a scan produces an error
telling you to run `ocrmypdf in.pdf out.pdf` first.

**On accuracy.** The material is generated. The audit stage checks it against the
drafts, and the drafts against the book, but neither is a guarantee — treat
`coverage-report.md` as the honest signal, and keep the source handy for anything
you are betting on.

---

## Development

```bash
make setup    # venv + dependencies
make test     # 64 offline tests, no API key needed
make dry      # full pipeline offline against the bundled fixture
```

The test suite runs the whole pipeline with a deterministic offline backend that
fabricates schema-valid content and reads chapter ids back out of the prompts.
Everything except the prose is genuinely exercised: PDF parsing, chapter
detection, caching, rendering, PDF generation, and the daemon's failure
handling. `tests/test_llm_contract.py` asserts the shape of the request sent to Claude, so
a dependency upgrade cannot silently drop adaptive thinking, reasoning effort or
strict structured output; `tests/test_providers.py` does the same for the
non-Anthropic paths, checking that provider-specific parameters are never sent
to a provider that would reject them.

```
src/teaching_assistant/
├── ingest/       acquire.py · extract.py · outline.py
├── llm.py        provider registry, capability handling, offline backend
├── prompts.py    the shared cacheable prefix
├── drafts.py     stage 1
├── planner.py    stage 2
├── guides.py     stage 3 (+ the retry loop)
├── verify.py     stage 4
├── render/       markdown.py · pdf.py · catalog.py
├── pipeline.py   orchestration and caching
├── watch.py      the daemon
└── cli.py

docs/
├── USAGE.md      every command, every output file, how to study from them
└── MODELS.md     provider setup, cost control, running locally
```
