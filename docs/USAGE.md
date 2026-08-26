# How to use this, exactly

A complete walkthrough: install it, run it, and — the part that actually
matters — know what to do with the twelve-odd files it produces.

- [1. Install](#1-install)
- [2. Your first run](#2-your-first-run)
- [3. What happens during a run](#3-what-happens-during-a-run)
- [4. The output, file by file](#4-the-output-file-by-file)
- [5. How to actually study from it](#5-how-to-actually-study-from-it)
- [6. Importing the flashcards into Anki](#6-importing-the-flashcards-into-anki)
- [7. Every command](#7-every-command)
- [8. Every setting](#8-every-setting)
- [9. Running it 24/7](#9-running-it-247)
- [10. Controlling cost](#10-controlling-cost)
- [11. Troubleshooting](#11-troubleshooting)

---

## 1. Install

You need Python 3.10 or newer and an API key from one provider
(see [MODELS.md](MODELS.md) — Anthropic is the default, but it runs on OpenAI,
Gemini, Groq, Bedrock, or a local Ollama).

```bash
git clone https://github.com/Alishah634/LangChain_Teaching_Assistant
cd LangChain_Teaching_Assistant
./setup.sh
```

That creates `.venv/`, installs everything, and copies `.env.example` to `.env`.
Open `.env` and put your key in:

```bash
ANTHROPIC_API_KEY=sk-ant-...
```

Check it worked:

```bash
.venv/bin/ta doctor
```

Every row should say `ok`. If a row is red, it tells you what to do about it.

To use `ta` without the `.venv/bin/` prefix, activate the venv
(`source .venv/bin/activate`) or add an alias to your shell config:

```bash
alias ta="$HOME/LangChain_Teaching_Assistant/.venv/bin/ta"
```

**Docker instead:** `cp .env.example .env`, add your key, then
`docker compose up -d`. Skip to [section 9](#9-running-it-247).

---

## 2. Your first run

Try it without spending anything first. This runs the entire pipeline offline
with placeholder text, so you can see the shape of the output:

```bash
ta study tests/fixtures/sample_book.pdf --dry-run --out /tmp/demo
open /tmp/demo/sample-book/index.html    # or xdg-open on Linux
```

Now a real one. **Tell it what you want** — the goal is not decoration, it
drives every read/skip decision the pipeline makes:

```bash
ta study ~/books/ddia.pdf \
    --goal "Get job-ready on distributed data systems for a backend role" \
    --profile job
```

On a large book this takes a while and costs real money, so on your first real
book cap it:

```bash
ta study ~/books/ddia.pdf --goal "..." --max-modules 2
```

That builds the full plan for the whole book but only writes study material for
the first two modules. Look at the result, adjust your `--goal` if the triage
isn't targeting what you wanted, then re-run without `--max-modules` — the
cached work is reused, so you only pay for the remaining modules.

### Writing a good `--goal`

The goal is the single biggest lever you have. It is what the triage stage
judges every chapter against.

| Weak | Strong |
|---|---|
| "learn this book" | "Get job-ready on distributed data systems for a backend role" |
| "study for exam" | "Pass the AWS Solutions Architect Associate exam in 3 weeks" |
| "understand ML" | "Implement a transformer from scratch and explain attention in an interview" |

Pair it with `--profile`:

- `--profile job` — weights practical application and interview questions
- `--profile exam` — weights recall, definitions and testable detail
- `--profile both` — covers both, produces more material

And `--level beginner|intermediate|advanced`, which sets how much is assumed.

---

## 3. What happens during a run

You will see stages scroll past. Here is what each one is doing and roughly
how long it takes on a 500-page book.

| Stage | What it is doing | Rough time |
|---|---|---|
| `acquire` | Fetching or opening the file | seconds |
| `extract` | Parsing and chunking by chapter | seconds |
| `research` | Looking up what this work is known for | ~1 min |
| `drafts` | **Reading every chapter, one at a time** | the bulk of the run |
| `triage` | Deciding study/skim/reference/skip per chapter | ~1 min |
| `syllabus` | Grouping the survivors into modules | ~1 min |
| `write` | Writing each module's material, then auditing it | most of the rest |
| `render` | Writing files and PDFs | seconds |

Two lines are worth watching:

```
extract  Designing Data-Intensive Applications — 12 chapters, 187,432 words (structure via document-toc)
```

`structure via document-toc` means it used the PDF's real bookmarks — chapter
boundaries and page numbers are exact. `heuristic` means it detected headings
itself, which is usually right but worth sanity-checking against
`00-START-HERE.md`. `fallback-slices` means it found no structure at all and cut
the text into equal parts — the plan will still be useful but page pointers
will be approximate.

```
  write  module 3 accepted after 2 attempt(s), coverage 94/100
```

That is the audit stage doing its job: attempt 1 was rejected for missing
concepts, attempt 2 fixed them. `kept with gaps` means it never passed —
the best version was kept and the gaps are listed in `coverage-report.md`.

**You can stop it at any time.** Every stage is cached. Re-running the same
command picks up where it left off; it does not re-read the book.

---

## 4. The output, file by file

```
output/designing-data-intensive-applications/
├── 00-START-HERE.md
├── syllabus.md
├── research-brief.md
├── coverage-report.md
├── index.html
├── cheatsheets/01.md, 02.md …
├── guides/01.md, 02.md …
├── deep-dives/01.md, 02.md …
├── pdf/01.pdf, 02.pdf … and 00-…-study-pack.pdf
├── test-prep/flashcards.csv, mock-exam.md, answer-key.md
└── chapter-drafts/s01-….md …
```

### `00-START-HERE.md` — read this first, always

The reading plan. Its centre is the triage table:

| Chapter | Pages | Verdict | Job | Test | Time | Why |
|---|---|---|---|---|---|---|
| Ch. 5 Replication | pp. 151–198 | **STUDY** | 5/5 | 5/5 | 95 min | Leader/follower replication and replication lag are the backbone of every interview question about consistency |
| Ch. 4 Encoding | pp. 111–150 | SKIM | 2/5 | 1/5 | 20 min | Thrift/Avro comparisons are dated; the schema-evolution idea takes ten minutes |
| Ch. 12 Future of Data Systems | pp. 489–558 | ~~skip~~ | 1/5 | 0/5 | 0 min | Speculative essay written in 2017; nothing here you would act on |

**Use it like this:** the STUDY rows are your reading list. Everything else you
do not open. The "If you open the book, open it here" section below the table
narrows it further, to specific page ranges inside those chapters.

### `syllabus.md` — the sequence

Modules in order, each with an objective, the chapters it covers, a time
estimate, checkable outcomes, and a **deliverable** — a small thing you build
that proves the module landed. Do the deliverables. They are the difference
between recognising the material and being able to use it.

### `cheatsheets/NN.md` — the daily driver

Dense one-line bullets covering every concept, formula, threshold and rule of
thumb in the module. This is the file you keep open in a second window while
working, and re-read the morning of an interview or exam.

### `deep-dives/NN.md` and `pdf/NN.pdf` — the reading

The in-depth explanatory summary, written to be read **instead of** the
chapters it covers. The PDF is the same content with a labelled cover (module
number, chapters, page ranges, time budget, what to build) and a bookmark
outline — made for a tablet or an e-reader, away from your machine.

### `guides/NN.md` — the full study guide

Everything: concepts explained with worked examples and pitfalls, a substantial
end-to-end worked example, how to apply it at work, common mistakes, practice
questions with collapsible answers, and a self-check list.

### `test-prep/`

- `flashcards.csv` — [import into Anki](#6-importing-the-flashcards-into-anki)
- `mock-exam.md` — questions only, no answers. Sit it properly, closed-book.
- `answer-key.md` — model answers with reasoning, for marking yourself

### `coverage-report.md` — the honesty file

What the independent audit found. Scores per module, and for anything below
100, exactly which concepts from the chapter drafts did not make it into the
final material. **If a module scored poorly, read the original chapter for the
listed gaps.** This file is why you can trust the rest.

### `chapter-drafts/sNN-….md` — the raw record

The exhaustive per-chapter notes everything else was built from. Two uses:
checking whether something was dropped in summarising, and as a fast reference
for a chapter the plan told you to skip but you now need.

### `research-brief.md`

What the wider world says about this work: reputation, which parts practitioners
value, known errata, and what it does not cover. Useful for deciding whether
this is even the right source.

---

## 5. How to actually study from it

A workflow that uses the pieces in the order they are designed for:

**Before anything:** read `00-START-HERE.md` end to end. Ten minutes. You now
know what you are not going to read, which is most of the value.

**Per module:**

1. Read the module's **deep dive** (or its PDF on a tablet). ~20–40 min.
2. Open the book only at the pages `00-START-HERE.md` names — usually far fewer
   than the chapter. Skip this entirely for `skim` chapters.
3. Work the **worked example** in `guides/NN.md` yourself. Do not read it as
   prose; type it out, run it, break it.
4. Build the module's **deliverable** from `syllabus.md`.
5. Answer the **practice questions** in `guides/NN.md` before opening the answers.
6. Add that module's flashcards to your Anki reviews.

**Then:** keep the **cheat sheets** to hand while you work. Re-read them cold.

**Before an exam or interview:** sit `mock-exam.md` closed-book, mark against
`answer-key.md`. Anything you got wrong points at a module to revisit.

**Rule of thumb:** if you find yourself reading a chapter the triage marked
`skip`, either your `--goal` was wrong (re-run with a better one) or you are
procrastinating with something that feels like studying.

---

## 6. Importing the flashcards into Anki

`flashcards.csv` starts with Anki's import directives, so it configures itself.

1. Anki → **File → Import**
2. Choose `output/<your-book>/test-prep/flashcards.csv`
3. The dialog should already show: **Basic** note type, **Comma** separator,
   field 1 → Front, field 2 → Back, and **Tags** in column 3. Leave it alone.
4. Pick or create a deck, then **Import**.

Every card is tagged with the source, the module (`module-01`, `module-02` …)
and a topic. So you can study one module at a time with a filtered deck on
`tag:module-03`, or the whole book with `tag:designing-data-intensive-applications`.

Re-importing after a re-run updates existing cards rather than duplicating them,
as long as the front text is unchanged.

**AnkiDroid / AnkiMobile:** import on desktop and sync; the mobile apps' CSV
import is more limited.

---

## 7. Every command

### `ta study` — build a study pack

```bash
ta study SOURCE [options]
```

`SOURCE` can be:

| Kind | Example |
|---|---|
| Local file | `~/books/ddia.pdf`, `paper.epub`, `notes.md` |
| Any URL | `https://example.com/book.pdf` |
| arXiv id or link | `1706.03762`, `https://arxiv.org/abs/1706.03762` |
| DOI | `10.1145/3292500.3330701` |
| A title | `"Designing Data-Intensive Applications"` (searched for) |

Formats: PDF, EPUB, HTML, TXT, Markdown. Scanned PDFs need OCR first —
`ocrmypdf in.pdf out.pdf`.

| Option | Default | What it does |
|---|---|---|
| `--goal`, `-g` | generic | **The most important option.** What you want out of it |
| `--profile`, `-p` | `job` | `job`, `exam`, or `both` |
| `--level`, `-l` | `intermediate` | `beginner`, `intermediate`, `advanced` |
| `--hours` | none | Total time budget; the plan is cut to fit |
| `--out`, `-o` | `output` | Where to write |
| `--planner-model` | env | Model for research, triage, syllabus, audit |
| `--writer-model` | env | Model for chapter reads and study material |
| `--effort` | `high` | `low`…`max` (Anthropic only) |
| `--concurrency`, `-j` | `4` | Chapters/modules in parallel |
| `--attempts` | `3` | Write-and-audit attempts per module |
| `--max-modules` | all | Stop after N modules — use this for a trial run |
| `--no-research` | off | Skip web research (faster, slightly worse triage) |
| `--no-verify` | off | Skip the audit (faster, cheaper, less reliable) |
| `--no-pdf` | off | Markdown only |
| `--force`, `-f` | off | Ignore the cache and rebuild everything |
| `--dry-run` | off | Full pipeline offline, placeholder text, no API calls |
| `--verbose`, `-v` | off | Debug logging |

### `ta watch` — the daemon

```bash
ta watch [--inbox DIR] [--out DIR] [--interval 20] [--once] [--goal ...] [--profile ...]
```

Processes anything dropped in the inbox, forever. `--once` does a single pass
and exits, for cron. Takes the same model and profile options as `study`.

### `ta serve` — browse the results

```bash
ta serve [--out DIR] [--host 0.0.0.0] [--port 8777]
```

Static file server over the output directory. **No authentication** — trusted
networks only, or put a reverse proxy in front of it.

### `ta doctor` — check the setup

Verifies Python, dependencies, your configured models, and credentials. Run it
first whenever something is not working.

### `ta providers` — list model providers

Shows every provider, its install command, its credential variable, and which
features it supports. See [MODELS.md](MODELS.md).

---

## 8. Every setting

Anything settable by flag is also settable in `.env`, and the flag wins.

| Variable | Default | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Or the key for whichever provider you use |
| `TA_PROVIDER` | `anthropic` | Provider used when a model name has no prefix |
| `TA_PLANNER_MODEL` | `claude-opus-5` | Research, triage, syllabus, audit |
| `TA_WRITER_MODEL` | `claude-opus-5` | Chapter reads and material — the expensive stage |
| `TA_EFFORT` | `high` | `low`…`max`, Anthropic only |
| `TA_MAX_TOKENS` | per provider | Output cap per call; lower for small-context models |
| `TA_CONCURRENCY` | `4` | Parallel chapters/modules; lower it if rate-limited |
| `TA_MAX_ATTEMPTS` | `3` | Write-and-audit attempts per module |
| `TA_OUTPUT_DIR` | `output` | Point at a shared folder to reach results elsewhere |
| `TA_INBOX_DIR` | `inbox` | Watched by `ta watch` |
| `TA_REFUSAL_FALLBACK` | `1` | Anthropic refusal routing; set `0` to disable |

---

## 9. Running it 24/7

Two ways to feed it, both usable from a phone or a file manager:

- **drop a file** into the inbox directory
- **append a link** to `inbox/links.txt` — one URL, arXiv id or DOI per line

Handled files move to `inbox/processed/`. Handled links are commented out in
place with a timestamp, so `links.txt` doubles as a log:

```
# [done 2026-08-26 14:03] https://arxiv.org/abs/1706.03762
2103.00020
```

A source that fails is retried on the next two passes, then quarantined in
`inbox/failed/`. One bad PDF never stops the queue.

### systemd (Linux home server)

```bash
sudo mkdir -p /opt/teaching-assistant /srv/study/inbox /srv/study/output
sudo cp -r . /opt/teaching-assistant && cd /opt/teaching-assistant && ./setup.sh
sudoedit /opt/teaching-assistant/.env          # add your key

sudo cp deploy/teaching-assistant.service /etc/systemd/system/
sudo cp deploy/teaching-assistant-web.service /etc/systemd/system/
sudoedit /etc/systemd/system/teaching-assistant.service    # check User= and paths

sudo systemctl daemon-reload
sudo systemctl enable --now teaching-assistant teaching-assistant-web
journalctl -u teaching-assistant -f
```

`Restart=always` covers crashes and reboots. `SIGTERM` lets the current source
finish before shutdown, so an update never corrupts a half-written pack.

### Docker

```bash
cp .env.example .env      # add your key
docker compose up -d
docker compose logs -f worker
```

Drop files into `./data/inbox`, read results at `http://<server>:8777/`.

### cron

```cron
*/15 * * * * cd /opt/teaching-assistant && .venv/bin/ta watch --once >> /var/log/ta.log 2>&1
```

### Making the output reachable

Point `TA_OUTPUT_DIR` at a folder you already sync or share — a Samba share,
a Syncthing folder, `~/Dropbox/study`. The PDFs and Markdown are ordinary files;
nothing needs this tool to read them. `ta serve` is the option if you would
rather browse than sync.

---

## 10. Controlling cost

A full book is a lot of tokens: one call per chapter for the drafts, then two
to four per module. Roughly, the drafts and the study material are ~90% of it.

Things that help, most effective first:

1. **`--max-modules 2` on the first run.** Check the triage is targeting what
   you wanted before paying for the whole thing. The cache means the rest costs
   only the difference.
2. **A cheaper writer model.** The writer does the heavy lifting; the planner
   makes the decisions. Keeping a strong planner and downgrading the writer
   loses much less than downgrading both:
   ```bash
   TA_PLANNER_MODEL=claude-opus-5
   TA_WRITER_MODEL=claude-sonnet-5
   ```
3. **`TA_EFFORT=medium`** (Anthropic). Noticeably cheaper, modestly worse.
4. **`--no-verify`.** Removes roughly a third of the calls, and removes the
   guarantee that nothing was dropped. Not recommended.
5. **`--no-research`.** Saves one call. Marginal.

Prompt caching is on automatically for Anthropic: the shared prefix of every
prompt sits behind a cache breakpoint, so the per-chapter calls read it rather
than re-paying for it.

---

## 11. Troubleshooting

**`only extracted 43 words from book.pdf`**
It is a scanned image, not text. Run `ocrmypdf in.pdf out.pdf` and use the
output.

**`structure via fallback-slices`**
No chapter structure was found — common in badly-made PDFs. The pipeline still
works but "chapters" are equal-sized slices and page pointers are approximate.
An EPUB of the same book, if you have one, will do much better.

**Chapters look wrong in the triage table**
Check the `structure via` line. If it says `heuristic`, detection guessed. Try
the EPUB, or a different PDF of the same book.

**`ANTHROPIC_API_KEY is not set`**
`.env` is missing or not in the directory you ran from. `ta doctor` confirms.
Note that `.env` is read from the *current working directory*.

**Rate limit errors**
Lower `--concurrency` to 1 or 2.

**A module says `kept with gaps`**
The audit never fully accepted it. Read `coverage-report.md` for exactly what is
missing, and read those pages in the original. Raising `--attempts` to 4 or 5
sometimes helps; a persistently failing module usually means the chapter is
genuinely dense.

**The run died partway**
Just run the same command again. Everything completed is cached. Use `--force`
only if you want to genuinely rebuild.

**Output looks generic**
Your `--goal` was too vague. See [writing a good goal](#writing-a-good-goal),
then re-run with `--force`.

**It picked the wrong title / made a weird folder name**
Title detection uses PDF metadata and the first page. Harmless — the folder name
is cosmetic. Rename it if you like; nothing depends on it.

**Model errors on a non-Anthropic provider**
See [MODELS.md § Troubleshooting](MODELS.md#troubleshooting-by-provider).
