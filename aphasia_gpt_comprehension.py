#!/usr/bin/env python3
"""
Evaluate GPT's comprehension of aphasic Cinderella narratives.

Paired design:
  - human transcript (reference transcription)
  - Whisper transcript (ASR transcription)
Both are independently supplied to the same model with the same fixed question bank.
The model answers using transcript evidence only. A second model call scores each
answer against that same transcript. Scores are exploratory AI-assisted ratings:
human review is required before research use.

Inspired by the discourse domains discussed in:
Dutta et al. (2025), "Let's Chat About Spoken Discourse..."
This is an adaptation for evaluating an LLM's comprehension, NOT a validated
aphasia discourse-production measure or a validated comprehension test.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

QUESTION_BANK = [
    # Explicit semantic content / main concepts
    {"id": "Q01", "domain": "main_concept_explicit", "type": "explicit",
     "question": "Who does Cinderella live with, and what is her relationship to them according to the transcript?"},
    {"id": "Q02", "domain": "main_concept_explicit", "type": "explicit",
     "question": "How is Cinderella treated or what work is she expected to do at home?"},
    {"id": "Q03", "domain": "main_concept_explicit", "type": "explicit",
     "question": "What event or opportunity is important to the story, and what happens that makes it possible for Cinderella to attend?"},
    {"id": "Q04", "domain": "main_concept_explicit", "type": "explicit",
     "question": "What does Cinderella receive or use to get ready for the event? Include only details supported by the transcript."},
    {"id": "Q05", "domain": "main_concept_explicit", "type": "explicit",
     "question": "What condition, warning, or time limit is Cinderella given, if any?"},
    {"id": "Q06", "domain": "main_concept_explicit", "type": "explicit",
     "question": "What happens when Cinderella leaves the event, and what item or clue is left behind, if stated?"},
    {"id": "Q07", "domain": "main_concept_explicit", "type": "explicit",
     "question": "What does the prince do after Cinderella leaves, according to the transcript?"},
    {"id": "Q08", "domain": "main_concept_explicit", "type": "explicit",
     "question": "How is the identity of the woman the prince is looking for determined, and what is the outcome?"},
    # Macrostructure / story grammar / temporal and causal integration
    {"id": "Q09", "domain": "story_grammar_causal", "type": "inferential",
     "question": "Why does Cinderella leave the event when she does? Explain the connection between the relevant events."},
    {"id": "Q10", "domain": "story_grammar_causal", "type": "inferential",
     "question": "How does the item left behind help move the story toward its resolution?"},
    {"id": "Q11", "domain": "story_grammar_causal", "type": "inferential",
     "question": "What is the connection between the prince's search and the earlier event Cinderella attended?"},
    # Mental state / perspective
    {"id": "Q12", "domain": "mental_state_perspective", "type": "inferential",
     "question": "What might Cinderella want or hope for in the story? Give the transcript evidence that supports your interpretation."},
    {"id": "Q13", "domain": "mental_state_perspective", "type": "inferential",
     "question": "What does the prince's behaviour suggest about his interest or intention? Explain using the transcript."},
    # Global coherence / referential and event integration
    {"id": "Q14", "domain": "global_coherence_integration", "type": "inferential",
     "question": "Explain how the beginning situation, the event, and the ending are connected. Do not add events that are not in the transcript."},
    {"id": "Q15", "domain": "referential_cohesion", "type": "explicit",
     "question": "Identify one person or object referred to indirectly (for example, by a pronoun or description). What does that reference refer to in context? If the transcript does not provide enough context, say so."},
]

ANSWER_SYSTEM = """You are completing a research task about an LLM's comprehension of an aphasic speaker's narrative transcript.
Use ONLY the supplied transcript as evidence. Do not fill gaps from your knowledge of the canonical Cinderella story or from assumptions about what usually happens.
A transcript may be incomplete, disfluent, ungrammatical, repetitive, or affected by speech-recognition errors. Interpret it charitably, but do not invent missing content.
For each question:
- answer concisely;
- quote a short exact span from the transcript as evidence when possible;
- distinguish explicit information from an inference;
- if the information is absent or too unclear to determine, say "not stated/unclear in this transcript" rather than guessing.
Return valid JSON only, matching the requested schema."""

EVALUATOR_SYSTEM = """You are an independent evaluator in a research study of GPT comprehension of aphasic speech.
Judge the proposed answer ONLY against the supplied transcript and question. Do not use canonical-story knowledge to fill gaps.
Aphasic speech may be incomplete or grammatically atypical; give credit for meaning that is reasonably recoverable from context.
A plausible answer is not supported merely because it is true in the familiar Cinderella story.
Return valid JSON only. Apply the scoring rules consistently:
- answerability: "sufficient" if the transcript contains enough information for a reasonable answer; "partial" if some but not all is present; "absent" if it is not recoverable.
- comprehension_score: 2 = accurate and sufficiently complete for the information available; 1 = partly accurate/incomplete or a reasonable but weakly supported inference; 0 = incorrect, contradictory, or materially unsupported. Use null when answerability is "absent".
- evidence_score: 2 = answer is grounded in relevant transcript evidence; 1 = evidence is partial/indirect; 0 = no relevant support or contradicts the transcript. Use null when answerability is "absent".
- appropriate_abstention: true when the answer correctly says the information is absent/unclear; false otherwise.
- unsupported_claims: list claims in the answer that go beyond or contradict the transcript.
- rationale: brief explanation tied to the transcript.
Do not penalize a concise answer for not adding details that the transcript itself does not contain."""

def read_transcript(path: Path) -> str:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove only empty leading/trailing whitespace; retain transcript content and annotations.
    return text.strip()

def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Model did not return valid JSON: {text[:500]}")

def call_json(client: OpenAI, model: str, system: str, payload: dict[str, Any],
              retries: int = 3) -> dict[str, Any]:
    last_error = None
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                response_format={"type": "json_object"},
                store=False,
            )
            content = response.choices[0].message.content or ""
            return extract_json(content)
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"API request failed after {retries} attempts: {last_error}")

def answer_transcript(client: OpenAI, model: str, transcript: str) -> list[dict[str, Any]]:
    payload = {
        "task": "Answer each question based only on this transcript.",
        "transcript": transcript,
        "questions": QUESTION_BANK,
        "required_output": {
            "answers": [
                {"question_id": "Q01", "answer": "string",
                 "answer_status": "answered | not_stated | unclear",
                 "evidence_quote": "short exact quote or empty string",
                 "reasoning_type": "explicit | inferential"}
            ]
        },
    }
    result = call_json(client, model, ANSWER_SYSTEM, payload)
    answers = result.get("answers", [])
    by_id = {str(a.get("question_id")): a for a in answers if isinstance(a, dict)}
    normalized = []
    for q in QUESTION_BANK:
        a = by_id.get(q["id"], {})
        normalized.append({
            **q,
            "answer": str(a.get("answer", "")),
            "answer_status": str(a.get("answer_status", "unclear")),
            "evidence_quote": str(a.get("evidence_quote", "")),
            "reasoning_type": str(a.get("reasoning_type", q["type"])),
        })
    return normalized

def score_answers(client: OpenAI, model: str, transcript: str,
                  answers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payload = {
        "task": "Evaluate each answer against the transcript using the specified scoring rubric.",
        "transcript": transcript,
        "answers_to_evaluate": [
            {k: a[k] for k in ("id", "domain", "type", "question", "answer",
                               "answer_status", "evidence_quote")}
            for a in answers
        ],
        "required_output": {
            "evaluations": [
                {"question_id": "Q01", "answerability": "sufficient | partial | absent",
                 "comprehension_score": 0, "evidence_score": 0,
                 "appropriate_abstention": False, "unsupported_claims": [],
                 "rationale": "string"}
            ]
        },
    }
    result = call_json(client, model, EVALUATOR_SYSTEM, payload)
    evaluations = result.get("evaluations", [])
    by_id = {str(e.get("question_id")): e for e in evaluations if isinstance(e, dict)}
    merged = []
    for a in answers:
        e = by_id.get(a["id"], {})
        merged.append({
            **a,
            "answerability": e.get("answerability", "unscored"),
            "comprehension_score": e.get("comprehension_score"),
            "evidence_score": e.get("evidence_score"),
            "appropriate_abstention": e.get("appropriate_abstention"),
            "unsupported_claims": json.dumps(e.get("unsupported_claims", []), ensure_ascii=False),
            "evaluator_rationale": e.get("rationale", ""),
        })
    return merged

def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["file"], r["source"]), []).append(r)
    out = []
    for (filename, source), items in sorted(groups.items()):
        scored = [x for x in items if isinstance(x.get("comprehension_score"), (int, float))]
        sufficient = [x for x in items if x.get("answerability") == "sufficient"]
        partial = [x for x in items if x.get("answerability") == "partial"]
        absent = [x for x in items if x.get("answerability") == "absent"]
        explicit = [x for x in scored if x["type"] == "explicit"]
        inferential = [x for x in scored if x["type"] == "inferential"]
        mean = lambda xs: round(sum(float(x["comprehension_score"]) for x in xs) / len(xs), 3) if xs else ""
        evmean = lambda xs: round(sum(float(x["evidence_score"]) for x in xs if isinstance(x.get("evidence_score"), (int, float))) /
                                   max(1, sum(isinstance(x.get("evidence_score"), (int, float)) for x in xs)), 3) if xs else ""
        abstain = sum(x.get("appropriate_abstention") is True for x in items)
        out.append({
            "file": filename, "source": source, "n_questions": len(items),
            "n_answerable_sufficient": len(sufficient), "n_answerable_partial": len(partial),
            "n_absent": len(absent), "mean_comprehension_0_2": mean(scored),
            "mean_explicit_0_2": mean(explicit), "mean_inferential_0_2": mean(inferential),
            "mean_evidence_0_2": evmean(scored), "appropriate_abstentions": abstain,
            "unsupported_claim_count": sum(
                len(json.loads(x["unsupported_claims"])) if x.get("unsupported_claims") else 0
                for x in items
            ),
        })
    return out

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Paired GPT comprehension evaluation for human and Whisper aphasia transcripts."
    )
    parser.add_argument("--human-dir", required=True, type=Path,
                        help="Directory containing cleaned human/reference .txt transcripts.")
    parser.add_argument("--whisper-dir", required=True, type=Path,
                        help="Directory containing Whisper .txt transcripts.")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--model", default="gpt-6-luna",
                        help="OpenAI API model name (default: gpt-6-luna, matching your prior setup).")
    parser.add_argument("--limit", type=int, default=0,
                        help="Process only first N matched transcript pairs (0 = all).")
    parser.add_argument("--pause", type=float, default=0.2,
                        help="Seconds between API calls.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-run files even if output files already exist.")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not set in this shell.", file=sys.stderr)
        return 2
    if not args.human_dir.is_dir() or not args.whisper_dir.is_dir():
        print("ERROR: Both input directories must exist.", file=sys.stderr)
        return 2

    human_files = {p.stem: p for p in args.human_dir.glob("*.txt")}
    whisper_files = {p.stem: p for p in args.whisper_dir.glob("*.txt")}
    common = sorted(set(human_files) & set(whisper_files))
    if args.limit > 0:
        common = common[:args.limit]
    if not common:
        print("No matching .txt filename stems found between the two directories.", file=sys.stderr)
        print("Ensure each human/Whisper pair has the same basename, e.g. speaker01.txt.", file=sys.stderr)
        return 2

    client = OpenAI()
    all_rows: list[dict[str, Any]] = []
    for index, stem in enumerate(common, 1):
        print(f"[{index}/{len(common)}] {stem}", flush=True)
        for source, path in (("human", human_files[stem]), ("whisper", whisper_files[stem])):
            answer_path = args.out_dir / "answers" / f"{stem}_{source}_answers.csv"
            score_path = args.out_dir / "scores" / f"{stem}_{source}_scores.csv"
            if score_path.exists() and not args.overwrite:
                print(f"  Skipping {source}: {score_path.name} already exists")
                with score_path.open(encoding="utf-8-sig", newline="") as f:
                    all_rows.extend(list(csv.DictReader(f)))
                continue
            transcript = read_transcript(path)
            if not transcript:
                print(f"  WARNING: empty transcript: {path}")
                continue
            try:
                answers = answer_transcript(client, args.model, transcript)
                time.sleep(args.pause)
                scored = score_answers(client, args.model, transcript, answers)
                time.sleep(args.pause)
                answer_rows = [{
                    "file": stem, "source": source, **{
                        k: a[k] for k in ("id", "domain", "type", "question", "answer",
                                          "answer_status", "evidence_quote", "reasoning_type")
                    }
                } for a in answers]
                score_rows = [{"file": stem, "source": source, **a} for a in scored]
                write_csv(answer_path, answer_rows)
                write_csv(score_path, score_rows)
                all_rows.extend(score_rows)
            except Exception as exc:
                print(f"  ERROR processing {source} transcript: {exc}", file=sys.stderr)
                continue

    if all_rows:
        write_csv(args.out_dir / "comprehension_scores_all.csv", all_rows)
        write_csv(args.out_dir / "comprehension_summary.csv", summarize(all_rows))
        print(f"\nFinished. Results saved in: {args.out_dir}")
        print("Key files: comprehension_scores_all.csv and comprehension_summary.csv")
    else:
        print("No results were produced.", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
