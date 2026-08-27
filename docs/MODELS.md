# Which models does this work with?

**Short answer: any chat model that can reliably return structured JSON.**
Anthropic is the default and the tuned path, but the pipeline runs on OpenAI,
Google Gemini, AWS Bedrock, Groq, Mistral, a local Ollama, or anything speaking
the OpenAI API.

Run `ta providers` to see what is available and what each one supports.

- [Running it for free](#running-it-for-free)
- [What a model actually has to do](#what-a-model-actually-has-to-do)
- [Choosing a model](#choosing-a-model)
- [Setup per provider](#setup-per-provider)
- [Mixing providers](#mixing-providers)
- [Recommended configurations](#recommended-configurations)
- [What you give up away from Anthropic](#what-you-give-up-away-from-anthropic)
- [Running fully local](#running-fully-local)
- [Troubleshooting by provider](#troubleshooting-by-provider)

---

## Running it for free

Two genuinely free routes. Neither needs a paid account.

### First, the honest version

Free hosted tiers are capped **per day**, and a full book needs roughly
**40-80 requests** — one per chapter, plus a few per module. Some models allow
only 20 requests a day, which will not finish a textbook.

Before committing to a provider, check its per-model daily limit. `ta study`
prints its own estimate before making any call:

```
extract  Fundamentals of Aerodynamics — 21 chapters, 389,465 words
extract  this will take roughly 48-54 model requests
```

If that exceeds your daily allowance you have three good options, and the run
is resumable either way — completed chapters are cached, so re-running after a
quota reset picks up where it stopped.

### Google AI Studio

Free key at **https://aistudio.google.com/apikey**, and a large context window,
which suits reading a chapter whole.

```bash
pip install -e ".[google]"                 # or: pip install langchain-google-genai
```

```bash
GOOGLE_API_KEY=...
TA_PROVIDER=google
TA_PLANNER_MODEL=google:gemini-2.5-flash
TA_WRITER_MODEL=google:gemini-2.5-flash
TA_CONCURRENCY=1
```

**Check the daily limit for the model you pick** at
https://ai.dev/rate-limit — they differ enormously between models, and the
newest model usually has the *smallest* free allowance. Lighter and older
models (`-flash`, `-flash-lite`) generally allow far more requests per day than
the current flagship.

`TA_CONCURRENCY=1` matters: free tiers are also capped per minute.

When a daily allowance runs out mid-run, the pipeline stops immediately and
says so rather than burning retries. Re-run the same command after the reset
(usually midnight Pacific) and it resumes from the cache.

### Ollama (free, local, private)

No key, no account, no rate limits — but slower, and only as good as the model
your hardware runs. See [running fully local](#running-fully-local).

### Not free, but nearly

Groq's free tier is fast and its daily allowance is generous; its context
windows are smaller, so long chapters may get split. OpenRouter carries some
`:free` models via the `openai_compatible` provider.

And be clear about the alternative: a full book on a paid model costs a few
dollars at most. If a daily quota is the only thing standing between you and a
finished study pack, that is usually the cheaper resource to spend.

---

## What a model actually has to do

Three hard requirements. A model that fails any of them will not work, whatever
its benchmark scores:

1. **Structured output.** Every stage returns a validated JSON object against a
   strict schema — some with 16 fields and nested arrays. Native structured
   output (`json_schema`) is preferred; tool calling is the fallback. A model
   with neither cannot drive this.
2. **A context window that fits a chapter.** The whole design is reading one
   chapter at a time, uninterrupted. A dense 40-page chapter is ~30k tokens, and
   the writing stage adds the chapter drafts on top. **32k context is the
   practical floor; 128k or more is comfortable.** Below that, chapters get
   split into slices and quality drops.
3. **Instruction-following over long inputs.** The triage stage is asked to be
   decisive about what to skip. Weaker models hedge and mark everything
   "important", which produces a plan that says "read the whole book" — exactly
   the thing you were trying to avoid.

Two soft requirements: it should be honest about uncertainty (the research and
audit stages depend on it), and it should write prose someone wants to read.

---

## Choosing a model

The two stages have genuinely different jobs, and you set them separately.

| | Planner | Writer |
|---|---|---|
| `TA_PLANNER_MODEL` | `TA_WRITER_MODEL` | |
| **Does** | Research, chapter triage, syllabus design, the coverage audit | Reads every chapter, writes every guide and deep dive |
| **Calls** | ~4 per run | 1 per chapter + 2–4 per module |
| **Cost share** | small | ~90% |
| **Needs** | Judgement. Decisiveness. Willingness to say "skip this" | Throughput, long context, good prose |

**This is the important consequence:** the planner is where quality comes from
and it is cheap, because it runs a handful of times. The writer is where the
money goes. Keeping a strong planner and downgrading the writer costs far less
quality than downgrading both.

---

## Setup per provider

Model names below were current when this was written; check your provider's
docs for what exists today. The `provider:model` form is what goes in
`TA_PLANNER_MODEL` / `TA_WRITER_MODEL` or `--planner-model` / `--writer-model`.

### Anthropic (default)

```bash
pip install langchain-anthropic     # already installed
```
```bash
# .env
ANTHROPIC_API_KEY=sk-ant-...
TA_PLANNER_MODEL=claude-opus-5
TA_WRITER_MODEL=claude-opus-5
```

Also: `claude-sonnet-5` (cheaper, very capable), `claude-haiku-4-5` (cheapest,
200k context). A bare name with no prefix is assumed to be Anthropic.

This is the only provider where the pipeline uses adaptive thinking, reasoning
effort (`--effort`), prompt caching, and hosted web search for the research
stage.

### OpenAI

```bash
pip install langchain-openai
```
```bash
OPENAI_API_KEY=sk-...
TA_PLANNER_MODEL=openai:gpt-5
TA_WRITER_MODEL=openai:gpt-5
```

Native structured output, large context. Solid all-round choice.

### Google Gemini (AI Studio)

```bash
pip install langchain-google-genai
```
```bash
GOOGLE_API_KEY=...
TA_PLANNER_MODEL=google:gemini-2.5-pro
TA_WRITER_MODEL=google:gemini-2.5-flash
```

Very large context suits the whole-chapter reads, and Flash is cheap enough to
make it a good writer model.

### Google Vertex AI

```bash
pip install langchain-google-vertexai
gcloud auth application-default login
```
```bash
TA_PLANNER_MODEL=vertex:gemini-2.5-pro
```

No API key variable; it uses application default credentials.

### AWS Bedrock

```bash
pip install langchain-aws
```
```bash
# uses the standard AWS credential chain (env, profile, or instance role)
AWS_REGION=us-east-1
TA_PLANNER_MODEL=bedrock:anthropic.claude-opus-5
TA_WRITER_MODEL=bedrock:anthropic.claude-sonnet-5
```

Note Bedrock's `anthropic.`-prefixed model ids. Structured output goes through
tool calling here rather than the native path.

### Groq

```bash
pip install langchain-groq
```
```bash
GROQ_API_KEY=gsk_...
TA_WRITER_MODEL=groq:llama-3.3-70b-versatile
```

Very fast and cheap. Watch the context window — Groq's are smaller, so raise
concurrency and expect long chapters to be split.

### Mistral

```bash
pip install langchain-mistralai
```
```bash
MISTRAL_API_KEY=...
TA_PLANNER_MODEL=mistral:mistral-large-latest
```

### Ollama (local, free)

```bash
pip install langchain-ollama
ollama pull qwen2.5:14b
```
```bash
TA_PROVIDER=ollama
TA_PLANNER_MODEL=ollama:qwen2.5:14b
TA_WRITER_MODEL=ollama:qwen2.5:14b
OLLAMA_BASE_URL=http://localhost:11434    # only if not the default
```

No key, no cost. See [running fully local](#running-fully-local) for what to
expect.

### Anything OpenAI-compatible (OpenRouter, Together, vLLM, LM Studio)

```bash
pip install langchain-openai
```
```bash
OPENAI_COMPATIBLE_BASE_URL=https://openrouter.ai/api/v1
OPENAI_COMPATIBLE_API_KEY=sk-or-...
TA_PLANNER_MODEL=openai_compatible:anthropic/claude-opus-5
TA_WRITER_MODEL=openai_compatible:meta-llama/llama-3.3-70b-instruct
```

Structured output defaults to tool calling here, since compatibility with the
native path varies by endpoint.

---

## Mixing providers

The two stages are fully independent. This is the most useful thing in this
document:

```bash
# Strong judgement where it counts, cheap throughput where the volume is
TA_PLANNER_MODEL=anthropic:claude-opus-5
TA_WRITER_MODEL=google:gemini-2.5-flash
```

```bash
# Keep the book on your own hardware, buy judgement by the handful of calls
TA_PLANNER_MODEL=openai:gpt-5
TA_WRITER_MODEL=ollama:qwen2.5:32b
```

Or per run, without touching `.env`:

```bash
ta study book.pdf --planner-model anthropic:claude-opus-5 --writer-model groq:llama-3.3-70b-versatile
```

---

## Recommended configurations

| You want | Planner | Writer | Notes |
|---|---|---|---|
| **Best quality** | `claude-opus-5` | `claude-opus-5` | The default. Everything enabled |
| **Balanced** | `claude-opus-5` | `claude-sonnet-5` | Most of the quality, much less cost |
| **Cheap** | `claude-sonnet-5` | `google:gemini-2.5-flash` | Fine for surveying a book |
| **No Anthropic** | `openai:gpt-5` | `openai:gpt-5` | Native structured output throughout |
| **Fully local** | `ollama:qwen2.5:32b` | `ollama:qwen2.5:32b` | Free, private, slower and weaker |
| **Hybrid** | `openai:gpt-5` | `ollama:qwen2.5:32b` | Book never leaves your machine except in triage summaries |
| **No cost at all** | `--dry-run` | — | Placeholder text; tests the plumbing only |

---

## What you give up away from Anthropic

The pipeline detects what each provider supports and drops the rest silently.
Nothing breaks; some things get slightly worse. `ta doctor` prints exactly what
is unavailable for your current configuration.

| Feature | Effect when missing |
|---|---|
| **Adaptive thinking + effort** | The triage and audit stages reason less before answering. `--effort` is ignored |
| **Prompt caching** | The shared prompt prefix is re-sent on every call. Costs more; changes nothing about quality |
| **Hosted web search** | Research falls back to a plain web search whose snippets are handed to the model, then to the model's own knowledge. The brief is marked `confidence: low` when that happens |
| **Refusal fallback** | A refused chapter fails instead of being rerouted. Rare |

Native structured output vs. tool calling is handled automatically: the
pipeline asks for the native path and downgrades to tool calling for the rest
of the run the first time a provider rejects it.

---

## Running fully local

Free, private, no quota. Slower, and only as good as the model your hardware
runs — but it will finish a textbook, which a capped free tier will not.

### Setup

```bash
pip install -e ".[ollama]"          # or: pip install langchain-ollama
ollama pull qwen2.5:14b             # ~9 GB
```

```bash
TA_PROVIDER=ollama
TA_PLANNER_MODEL=ollama:qwen2.5:14b
TA_WRITER_MODEL=ollama:qwen2.5:14b
TA_CONCURRENCY=1                    # one GPU, one request at a time
```

Then **check it before running a whole book**:

```bash
ta doctor
```

`doctor` asks your Ollama server which models it actually has. A model you have
not pulled shows as a red row with the exact `ollama pull` command — which is
worth more than it sounds, because otherwise the failure appears once per
chapter, deep into a run.

### Context window

Two things are handled for you:

- **`num_ctx`** is set to 32,768 rather than Ollama's default of 2,048. The
  default silently truncates a chapter to its first couple of pages, which
  produces confident, plausible, wrong study material. Override with
  `TA_NUM_CTX` if your hardware wants something different.
- **Chapter size** is capped at 48,000 characters (~12k tokens) for local
  models, against 140,000 for a hosted one. Longer chapters are read in slices
  and merged. `ta doctor` prints the threshold; `TA_CHAPTER_CHARS` changes it.

If you raise `TA_NUM_CTX`, raise `TA_CHAPTER_CHARS` with it — fewer slices means
fewer calls and a better draft, but the chapter plus its reply must fit in the
context with room to spare.

### Picking a model

**Context window first, parameter count second.** A 14B model with a 32k window
beats a 32B with 8k here, because the whole design rests on reading a chapter
whole.

It must also follow JSON schemas reliably — every stage returns a validated
object, some with 16 fields. This is the usual reason a small model fails.
`qwen2.5:14b` is a reasonable starting point; `qwen2.5:32b` or `llama3.3:70b`
if you have the VRAM.

### What to expect

A 400-page textbook is an overnight job, not an hour. Triage is the weakest
part: smaller models hedge and mark everything "study", which is precisely the
failure this tool exists to prevent. The audit stage catches thin material, but
do not raise `--attempts` past 3 — if a local model cannot cover a chapter in
three tries, more tries rarely help.

**The hybrid is usually the better trade.** The planner runs about four times
per book; the writer runs once per chapter. Paying for a strong planner costs
very little and fixes the weakest part of a local setup, while the book's text
still only goes to your local model:

```bash
TA_PLANNER_MODEL=openai:gpt-5          # ~4 calls
TA_WRITER_MODEL=ollama:qwen2.5:14b     # one per chapter, free
```

### Prove it works first

Before committing a whole textbook to an overnight run, do a small one:

```bash
ta study https://arxiv.org/abs/1706.03762 --goal "understand attention" --max-modules 1
```

That exercises every stage end to end in a handful of requests.

## Troubleshooting by provider

**`provider 'X' needs the 'langchain-X' package`**
Run the `pip install` line the error gives you. `ta providers` lists them all.

**`OPENAI_API_KEY is not set (needed by the planner model openai:gpt-5)`**
The variable is missing from `.env`, or you ran from a different directory —
`.env` is read from the current working directory. `ta doctor` confirms.

**`'mymodel' is not a known provider; treating 'mymodel:v2' as a model name`**
A warning, not an error. You either mistyped a provider prefix, or you are using
a model whose name legitimately contains a colon (Ollama tags). Harmless in the
second case.

**Context-length / token-limit errors**
Lower `TA_MAX_TOKENS`, and prefer a model with a bigger context window. On
Ollama, raise `num_ctx` as shown above — the default is the usual culprit.

**Structured output failures, or schema validation errors on every call**
The model is not reliable enough at JSON schemas. The pipeline retries once and
downgrades to tool calling automatically; if it still fails, use a stronger
model for that stage. This is the most common reason a small local model does
not work.

**Everything is marked "study" in the triage table**
The model is hedging rather than deciding. Use a stronger planner model — this
is exactly the failure a cheap planner produces, and it defeats the point of the
tool.

**Rate limits**
Lower `TA_CONCURRENCY`. The default of 4 is aimed at paid tiers.

**"You exceeded your current quota" / RESOURCE_EXHAUSTED**
Check whether it is the per-minute or the per-day limit — the `quotaId` in the
error says which. Per-minute: lower `TA_CONCURRENCY`. Per-day: the pipeline
stops rather than burning retries; re-run after the reset and it resumes from
the cache, or switch to a model with a larger allowance (see
[Running it for free](#running-it-for-free)).

**Bedrock: `model not found`**
Bedrock ids carry a vendor prefix (`anthropic.claude-opus-5`) and models must be
enabled in your account, per region, before use.
