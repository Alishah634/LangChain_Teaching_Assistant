"""Data model for the pipeline.

Two families of model live here:

* *Document* models (`Segment`, `SourceDoc`) describe what we extracted from
  the file. They are produced by code, not by the LLM.
* *Output* models (`SegmentVerdict`, `Curriculum`, `StudyGuide`, ...) are the
  JSON schemas handed to Claude's structured-output mode. Their field
  descriptions are part of the prompt, so they are written for the model to
  read. Every field is required and non-nullable: strict structured output
  rejects loose schemas, and a missing field here means a hole in the study
  material.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ReadMode = Literal["study", "skim", "reference", "skip"]
Priority = Literal["core", "supporting", "reference", "skip"]

# --------------------------------------------------------------------------
# Document models
# --------------------------------------------------------------------------


class Segment(BaseModel):
    """One chapter, section, or fallback slice of the source document."""

    id: str
    number: str = ""
    title: str
    level: int = 1
    char_start: int
    char_end: int
    start_page: int | None = None
    end_page: int | None = None
    word_count: int = 0

    @property
    def label(self) -> str:
        return f"{self.number} {self.title}".strip()

    @property
    def page_range(self) -> str:
        if self.start_page is None:
            return "n/a"
        if self.end_page is None or self.end_page == self.start_page:
            return f"p. {self.start_page}"
        return f"pp. {self.start_page}-{self.end_page}"


class SourceDoc(BaseModel):
    """A fully ingested book or paper."""

    title: str
    authors: list[str] = Field(default_factory=list)
    kind: Literal["book", "paper", "unknown"] = "unknown"
    origin: str = ""
    sha256: str = ""
    page_count: int | None = None
    word_count: int = 0
    segments: list[Segment] = Field(default_factory=list)
    outline_source: str = "heuristic"  # pdf-outline | epub-toc | heuristic | fallback

    def segment(self, segment_id: str) -> Segment | None:
        return next((s for s in self.segments if s.id == segment_id), None)


# --------------------------------------------------------------------------
# Research
# --------------------------------------------------------------------------


class ResearchBrief(BaseModel):
    """What the wider world says about this source, used to steer triage."""

    what_it_is: str = Field(description="Two or three sentences: what this work is, who wrote it, why it is known.")
    reputation: str = Field(description="How practitioners actually regard it: what it is genuinely good for, and where it is weak, dated, or superseded.")
    assumed_background: list[str] = Field(description="Prerequisite knowledge the author assumes the reader already has.")
    high_value_parts: list[str] = Field(description="Chapters, sections or topics that practitioners and instructors consistently single out as the valuable ones. Name them as they appear in the work.")
    low_value_parts: list[str] = Field(description="Parts widely considered skippable: dated material, filler, tangents, or content better learned elsewhere.")
    real_world_uses: list[str] = Field(description="Concrete ways this material shows up in day-to-day work: tasks it enables, decisions it informs, tools built on it.")
    assessment_focus: list[str] = Field(description="What exams, certifications, or technical interviews typically probe from this material.")
    known_errata: list[str] = Field(description="Known errors, outdated claims, or API/notation drift a reader should be warned about. Empty list if none are known.")
    companion_resources: list[str] = Field(description="Resources that pair well with this: papers it depends on, better treatments of specific topics, canonical exercises or datasets.")
    confidence: Literal["high", "medium", "low"] = Field(description="How well-sourced this brief is. Use 'low' if you are working from memory without search results.")
    sources: list[str] = Field(description="URLs or citations backing this brief. Empty list if none were consulted.")


# --------------------------------------------------------------------------
# Triage + curriculum
# --------------------------------------------------------------------------


class SegmentVerdict(BaseModel):
    """The read/skip decision for one chapter. This is the core deliverable."""

    segment_id: str = Field(description="The exact segment id given in the input. Copy it verbatim.")
    read_mode: ReadMode = Field(description="'study' = work through it properly. 'skim' = read headings, figures and summaries only. 'reference' = do not read now, come back when you hit the problem. 'skip' = skip entirely.")
    priority: Priority = Field(description="How central this is to the learner's stated goal.")
    rationale: str = Field(description="One or two sentences justifying the verdict IN TERMS OF THE LEARNER'S GOAL. Be blunt: if it is skippable, say why.")
    job_relevance: int = Field(ge=0, le=5, description="0-5: how often this content is actually needed in practice.")
    assessment_relevance: int = Field(ge=0, le=5, description="0-5: how likely this content is to be tested in an exam or interview.")
    what_to_extract: list[str] = Field(description="If read_mode is study or skim: the specific things worth taking away. If skipping, an empty list.")
    focus_pages: str = Field(description="The pages actually worth opening, e.g. 'pp. 45-52, 61'. Use 'all' if the whole segment matters, or '-' if none does.")
    est_minutes: int = Field(ge=0, description="Realistic minutes for this segment at the assigned read_mode. 0 for skip.")
    depends_on: list[str] = Field(description="segment_ids that should be read before this one. Empty list if none.")


class TriageResult(BaseModel):
    """Container so triage can return every chapter's verdict in one call."""

    verdicts: list[SegmentVerdict] = Field(description="Exactly one verdict per chapter given in the input, in the same order. Do not omit chapters, and do not invent segment ids.")


class Module(BaseModel):
    """A teaching unit: a group of segments studied together toward one outcome."""

    order: int = Field(description="1-based position in the study sequence.")
    title: str = Field(description="A concrete title naming the capability gained, not just the book's chapter name.")
    objective: str = Field(description="One sentence: what the learner will be able to DO after this module.")
    segment_ids: list[str] = Field(description="segment_ids covered by this module, in reading order.")
    outcomes: list[str] = Field(description="3-6 checkable learning outcomes, each starting with a verb.")
    est_minutes: int = Field(ge=0, description="Total realistic minutes for the module.")
    deliverable: str = Field(description="A small artifact the learner produces to prove the module landed: a script, a diagram, a written explanation, a benchmark.")


class Curriculum(BaseModel):
    """The structured study plan for one source."""

    headline: str = Field(description="One sentence telling the learner what this plan gets them and roughly how long it takes.")
    executive_summary: str = Field(description="A short briefing (3-6 sentences) in the second person: what matters in this work, what does not, and the route you recommend through it.")
    prerequisites: list[str] = Field(description="What the learner should already know or shore up first. Empty list if none.")
    modules: list[Module] = Field(description="The study sequence, ordered. Group related segments; do not emit one module per chapter unless the chapters really are independent.")
    skip_guidance: list[str] = Field(description="Explicit, quotable instructions about what NOT to read and why, naming the chapters.")
    fast_track: list[str] = Field(description="If the learner had only a few hours total, the ordered shortlist of what to do. Name modules or segments.")
    beyond_the_source: list[str] = Field(description="Important things the learner needs for the stated goal that this work does NOT cover, with where to get them.")


# --------------------------------------------------------------------------
# Study guides
# --------------------------------------------------------------------------


class ChunkNotes(BaseModel):
    """Extraction from one slice of a chapter (the map step of the first draft)."""

    key_points: list[str] = Field(description="Every substantive claim, technique or result stated in this text. Concrete and specific - never 'the author discusses X'. Err on the side of including too much; this is a first-pass draft and nothing else will re-read this text.")
    definitions: list[str] = Field(description="Terms defined here, each as 'Term: definition in plain language'.")
    formulas_or_apis: list[str] = Field(description="Formulas, algorithms, commands, configuration or API signatures worth remembering, each with a note on what it is for.")
    examples: list[str] = Field(description="Worked examples, case studies, benchmarks or concrete numbers, compressed to their point.")
    practical_takeaways: list[str] = Field(description="Things a practitioner could act on: rules of thumb, decision criteria, trade-offs, operational warnings.")
    caveats: list[str] = Field(description="Conditions, assumptions, failure modes or warnings stated here.")
    skippable: bool = Field(description="True only if this slice is narrative padding or pure restatement with nothing worth retaining.")


class ChapterDraft(BaseModel):
    """The first-draft document for one chapter, read in isolation.

    This is the pipeline's source of truth for what the chapter actually
    contains. The syllabus is planned from these, the study material is written
    from these, and the verifier checks the finished material back against
    these. Everything downstream depends on this being complete.
    """

    segment_id: str = Field(description="The exact segment id given in the input. Copy it verbatim.")
    chapter_title: str = Field(description="The chapter's real subject, as a reader would describe it.")
    one_line_summary: str = Field(description="What this chapter is about, in one sentence.")
    summary: str = Field(description="A faithful summary of the chapter's argument and content, 200-400 words. Cover the whole chapter, not just the opening.")
    core_concepts: list[str] = Field(description="Every concept the chapter teaches, each as 'Name: what it means and why it is introduced here'. Be exhaustive - a concept missing here is a concept missing from the final study material.")
    key_facts: list[str] = Field(description="Specific retainable facts, numbers, thresholds, names and results stated in the chapter.")
    formulas_or_apis: list[str] = Field(description="Formulas, algorithms, commands or API signatures, each with what it is for.")
    worked_examples: list[str] = Field(description="Examples and case studies the chapter uses, compressed but keeping the numbers and the point.")
    practical_knowledge: list[str] = Field(description="What a working practitioner takes from this chapter: decisions it informs, rules of thumb, trade-offs, things that break in production.")
    theory_only: list[str] = Field(description="Content that is academic, historical, or otherwise not directly actionable. Naming it here is what lets the learner skip it later.")
    prerequisites: list[str] = Field(description="What a reader needs to already understand to follow this chapter.")
    depends_on_segments: list[str] = Field(description="segment_ids of earlier chapters this one builds on. Empty list if none.")
    difficulty: Literal["easy", "moderate", "hard"] = Field(description="How hard this chapter is to work through.")
    density: Literal["dense", "moderate", "padded"] = Field(description="How much of the page count is load-bearing content.")
    suggested_read_mode: ReadMode = Field(description="Your recommendation for how to read this chapter, before the learner's goal is taken into account.")
    est_minutes: int = Field(ge=0, description="Realistic minutes to work through this chapter properly.")


# --------------------------------------------------------------------------
# Study material
# --------------------------------------------------------------------------


class Concept(BaseModel):
    name: str = Field(description="The concept's name, as the field actually calls it.")
    plain_english: str = Field(description="Explain it to a competent peer who has not met it: 2-4 sentences, no jargon that is not itself defined here.")
    why_it_matters: str = Field(description="The practical consequence: what breaks without it, what decision it drives, where it shows up in real systems.")
    precise_form: str = Field(description="The rigorous statement: the formula, algorithm, invariant, or API contract. Use '-' only if the concept genuinely has no formal form.")
    example: str = Field(description="A concrete example with real values, code, or a named system. Markdown; use fenced code blocks for code.")
    pitfalls: list[str] = Field(description="Specific mistakes people make with this, and the correction.")


class PracticeQuestion(BaseModel):
    kind: Literal["recall", "applied", "interview", "debug"] = Field(description="'recall' tests memory, 'applied' requires working something out, 'interview' is how it gets asked in a technical interview, 'debug' presents a broken case to diagnose.")
    question: str = Field(description="The question, self-contained - it must make sense without the book in hand. Markdown.")
    answer: str = Field(description="A model answer good enough to grade against, including the reasoning, not just the conclusion. Markdown.")
    difficulty: Literal["easy", "medium", "hard"]


class Flashcard(BaseModel):
    front: str = Field(description="The prompt side. A question or a term, never a whole paragraph.")
    back: str = Field(description="The answer side. One or two sentences.")
    tag: str = Field(description="A single lowercase topic tag for filtering, e.g. 'consistency' or 'backprop'.")


class StudyGuide(BaseModel):
    """The cheat-sheet-and-drills half of a module's material."""

    module_order: int = Field(description="The module's 1-based position. Copy it from the input.")
    title: str = Field(description="The module title.")
    tldr: str = Field(description="The whole module in 3-5 sentences. If the learner reads nothing else, this is what they keep.")
    why_this_module: str = Field(description="Why this is worth the learner's time given their goal, and what it unlocks.")
    read_this: list[str] = Field(description="Precise reading instructions, e.g. 'Ch. 4, pp. 88-101 - read properly' or 'Ch. 5 - skim the figures, skip the proofs'.")
    prerequisites: list[str] = Field(description="What to be comfortable with before starting. Empty list if none.")
    cheat_sheet: list[str] = Field(description="The printable cheat sheet: 15-40 dense one-line bullets covering every core concept, formula, threshold, command and rule of thumb in this module. Each line must stand alone and carry real information - 'Quorum: R+W>N guarantees read-your-writes', not 'Understand quorums'. This is the single most-used artifact; make it complete.")
    concepts: list[Concept] = Field(description="The concepts that carry the module. 3-8 of them; depth beats coverage.")
    worked_example: str = Field(description="One substantial end-to-end example that exercises several concepts together. Markdown with fenced code blocks where code helps. This is the centrepiece - do not make it trivial.")
    practical_application: str = Field(description="How to use this at work on Monday: the tasks it applies to, how to recognise them, and what good practice looks like. Markdown.")
    assessment_focus: list[str] = Field(description="What gets asked about this in exams and interviews, phrased as the actual question shapes.")
    common_mistakes: list[str] = Field(description="Errors learners and practitioners reliably make here, each with the fix.")
    practice: list[PracticeQuestion] = Field(description="6-12 questions spanning recall, applied, interview and debug kinds. These become the mock exam, so they must be answerable from the study material alone.")
    flashcards: list[Flashcard] = Field(description="10-25 spaced-repetition cards covering the retainable facts. These are exported to Anki.")
    self_check: list[str] = Field(description="Statements the learner should be able to affirm before moving on, e.g. 'I can explain X without notes'.")
    going_deeper: list[str] = Field(description="Where to go next on this specific topic, with what each resource adds.")


class DeepDive(BaseModel):
    """The in-depth explanatory summary rendered to the module's PDF."""

    module_order: int = Field(description="The module's 1-based position. Copy it from the input.")
    title: str = Field(description="The module title.")
    body: str = Field(description=(
        "A long, self-contained explanatory summary in Markdown - the document the learner reads INSTEAD of the "
        "chapters it covers. Teach the material; do not describe the book. Use '## ' section headings, prose that "
        "builds an argument, fenced code blocks, worked numbers, and concrete named examples. Explain WHY each idea "
        "exists and what goes wrong without it. Target 1200-2500 words. Do not include a title heading - it is added "
        "when the document is rendered."
    ))
    figures_to_look_up: list[str] = Field(description="Figures, tables or diagrams in the original worth opening the book for, with page numbers where known. Empty list if none.")


class CoverageIssue(BaseModel):
    severity: Literal["blocking", "major", "minor"] = Field(description="'blocking' = the material teaches something wrong or omits a load-bearing concept. 'major' = a real gap a learner would notice. 'minor' = polish.")
    kind: Literal["missing", "shallow", "impractical", "inaccurate"] = Field(description="'missing' = present in the chapter draft, absent from the material. 'shallow' = mentioned but not actually taught. 'impractical' = academic where the learner needed something actionable. 'inaccurate' = contradicts the draft.")
    detail: str = Field(description="What is wrong, naming the specific concept or fact from the chapter draft.")
    fix: str = Field(description="The concrete instruction for the writer to fix it on the next attempt.")


class CoverageReport(BaseModel):
    """A separate model's audit of generated material against the chapter drafts."""

    covered_concepts: list[str] = Field(description="Concepts from the chapter drafts that the material genuinely teaches.")
    missing_concepts: list[str] = Field(description="Concepts present in the chapter drafts that the material does not teach. This is the check that matters most.")
    issues: list[CoverageIssue] = Field(description="Everything wrong with the material, most severe first. Empty list if it is genuinely sound.")
    coverage_score: int = Field(ge=0, le=100, description="Percentage of the chapter drafts' load-bearing content that the material actually teaches.")
    practicality_score: int = Field(ge=0, le=100, description="How well the material serves the learner's stated goal rather than merely summarising the source.")
    verdict: Literal["accept", "revise"] = Field(description="'accept' only if coverage and practicality are both strong and there are no blocking or major issues.")


# --------------------------------------------------------------------------
# Assembled result
# --------------------------------------------------------------------------


class StudyPack(BaseModel):
    """Everything produced for one source. Serialised to curriculum.json."""

    source: SourceDoc
    goal: str
    profile: str
    level: str
    research: ResearchBrief | None = None
    drafts: list[ChapterDraft] = Field(default_factory=list)
    verdicts: list[SegmentVerdict] = Field(default_factory=list)
    curriculum: Curriculum | None = None
    guides: list[StudyGuide] = Field(default_factory=list)
    deep_dives: list[DeepDive] = Field(default_factory=list)
    coverage: list[CoverageReport] = Field(default_factory=list)
    generated_at: str = ""
    models_used: dict[str, str] = Field(default_factory=dict)

    def draft_for(self, segment_id: str) -> ChapterDraft | None:
        return next((d for d in self.drafts if d.segment_id == segment_id), None)

    def deep_dive_for(self, module_order: int) -> DeepDive | None:
        return next((d for d in self.deep_dives if d.module_order == module_order), None)

    def verdict_for(self, segment_id: str) -> SegmentVerdict | None:
        return next((v for v in self.verdicts if v.segment_id == segment_id), None)
