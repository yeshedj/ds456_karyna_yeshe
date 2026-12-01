#!/usr/bin/env python3
"""
gpt_summaries.py  -  Step 4: understanding

  summarize  Send each transcript (human reference AND Whisper) to GPT and save a
             short summary of each retelling.
  rubric     Create the set of concepts/rules the summaries are compared to
             (a ready-made Cinderella checklist, or --generate a draft with GPT).
  score      Have GPT code every summary against the rubric, then compare the
             summary made from the Whisper transcript with the one made from the
             human transcript, recording by recording.

Setup (once)
    pip install openai
    export OPENAI_API_KEY="sk-..."          # Mac/Linux; never paste the key into code
    export OPENAI_MODEL="<model name>"      # or pass --model each time; pick one
                                            # from OpenAI's models page

Typical run (add --limit 2 --dry-run first to check what would be sent)
    python gpt_summaries.py summarize --ref cleaned --hyp whisper_out --out summaries.csv
    python gpt_summaries.py rubric --out rubric.json
    python gpt_summaries.py score --summaries summaries.csv --rubric rubric.json

PRIVACY: this sends transcripts to OpenAI's API. Requests are sent with
store=False, so responses are not kept as stored objects, but OpenAI may still
keep abuse-monitoring logs unless your organization has Zero Data Retention.
Check that your data-use terms (e.g. AphasiaBank / TalkBank) and ethics approval
allow sending the data to a third-party service before running without --dry-run.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

# ----------------------------------------------------------------------------
# Prompts and the default rubric
# ----------------------------------------------------------------------------

SUMMARY_INSTRUCTIONS = """You are helping evaluate how well a language model understands speech from people who may have had a stroke.
The text is a transcript of one person retelling the story of Cinderella from memory. It may contain repetitions, false starts, missing words or transcription errors.

Write a summary of the retelling in 3 to 6 sentences.
Rules:
- Use ONLY what the speaker actually said. Do not add story events, characters or details that are not in the transcript, even if you know the Cinderella story.
- If the speaker skipped part of the story or the meaning is unclear, leave it out rather than guessing.
- Use plain, neutral language and make no judgments about the speaker.
Return only the summary."""

RUBRIC_INSTRUCTIONS = """Write a checklist of the main concepts of the well-known Cinderella story, for scoring how completely someone retold it.
Give 12 to 16 concepts. Each concept is one key event or fact, written as one short sentence, in story order, and independent of the others.
Return ONLY JSON in this form: {"concepts": ["...", "..."]}"""

SCORE_INSTRUCTIONS = """You are coding a short summary of a person's retelling of the Cinderella story against a checklist of story concepts.
For EACH concept assign one code:
  AC = accurate and complete: the summary clearly conveys the concept
  AI = accurate but incomplete: only part of the concept is conveyed
  IN = inaccurate: the topic is mentioned but a key element is wrong
  AB = absent: not mentioned
Rules:
{rules}

Checklist:
{checklist}

Return ONLY JSON: {{"concepts": [{{"id": "C01", "code": "AC", "evidence": "short quote from the summary, or empty"}}, ...]}}
Include one entry for every concept id."""

CODES = ["AC", "AI", "IN", "AB"]

DEFAULT_CONCEPTS = [
    "Cinderella lives with a cruel stepfamily (stepmother and stepsisters).",
    "Cinderella is made to do the housework and is treated like a servant.",
    "An invitation to a royal ball is announced.",
    "The stepsisters (and stepmother) go to the ball and Cinderella is left at home.",
    "A fairy godmother appears and helps Cinderella.",
    "Magic transforms things (pumpkin into a coach, rags into a gown, glass slippers).",
    "Cinderella goes to the ball and dances with the prince.",
    "The prince is charmed by her and falls in love.",
    "Cinderella must leave before midnight because the magic will end.",
    "Cinderella runs away at midnight and loses a glass slipper.",
    "The prince finds the slipper and searches the kingdom for its owner.",
    "The stepsisters try on the slipper but it does not fit.",
    "Cinderella tries the slipper and it fits.",
    "Cinderella marries the prince and they live happily ever after.",
]

DEFAULT_RULES = [
    "Code only what the text says. Do not credit events the text does not state, even though they are part of the well-known story.",
    "Credit the gist: different wording, names or minor details are fine as long as the concept is recognizable.",
    "Use AI when only part of a concept is present, and IN when a key element is wrong or contradicted.",
    "Code each concept once, using the best evidence anywhere in the text; order does not matter.",
    "Leaving a concept out is not an error in itself, and one concept must not be inferred from another.",
]

# ----------------------------------------------------------------------------
# OpenAI helpers
# ----------------------------------------------------------------------------


def get_client():
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("Install the OpenAI library first:  pip install openai")
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("Set your API key first:  export OPENAI_API_KEY=\"sk-...\"")
    return OpenAI()


def need_model(a):
    if not a.model:
        sys.exit("Choose a model: pass --model NAME or set the OPENAI_MODEL "
                 "environment variable (see OpenAI's models page for names).")


def ask(client, model, instructions, text, temperature=None, retries=3):
    """One call to the Responses API; retries on rate limits / network errors."""
    # store=False: do not keep the response on OpenAI's servers (the Responses API
    # stores responses for at least 30 days by default)
    kwargs = dict(model=model, instructions=instructions, input=text, store=False)
    if temperature is not None:          # some models reject this, so opt-in only
        kwargs["temperature"] = temperature
    try:
        import openai
        retryable = (openai.RateLimitError, openai.APIConnectionError,
                     openai.APITimeoutError, openai.InternalServerError)
    except ImportError:
        retryable = ()
    for attempt in range(retries):
        try:
            return client.responses.create(**kwargs).output_text.strip()
        except retryable as e:
            if attempt == retries - 1:
                raise
            wait = 2 ** (attempt + 1)
            print(f"  {type(e).__name__}; retrying in {wait}s ...")
            time.sleep(wait)


def parse_json(text):
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object found")
    return json.loads(t[start:end + 1])


def ask_json(client, model, instructions, text, temperature=None):
    raw = ""
    for _ in range(2):
        raw = ask(client, model, instructions, text, temperature)
        try:
            return parse_json(raw)
        except ValueError:
            instructions += "\nReturn ONLY valid JSON, with no other text."
    sys.exit("The model did not return valid JSON. Last reply began: " + raw[:200])


# ----------------------------------------------------------------------------
# File helpers
# ----------------------------------------------------------------------------


def key_of(path: Path):
    return re.sub(r"_(cinderella|whisper)$", "", path.stem)


def read_csv(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------
# summarize
# ----------------------------------------------------------------------------


def cmd_summarize(a):
    refs = {key_of(p): p for p in Path(a.ref).glob("*.txt")}
    hyps = {key_of(p): p for p in Path(a.hyp).glob("*.txt")}
    keys = sorted(set(refs) & set(hyps))
    if a.limit:
        keys = keys[:a.limit]
    if not keys:
        sys.exit("No matching reference/Whisper file pairs found.")
    items = [(k, src, d[k]) for k in keys
             for src, d in (("human", refs), ("whisper", hyps))]

    if a.dry_run:
        k, src, path = items[0]
        print(f"--- DRY RUN: would send {len(items)} transcripts. First one ({k}, {src}):\n")
        print(SUMMARY_INSTRUCTIONS + "\n\n[transcript]\n" + path.read_text(encoding="utf-8").strip())
        return

    need_model(a)
    client = get_client()
    rows = [] if a.overwrite else read_csv(a.out)
    done = {(r["file"], r["source"]) for r in rows}
    fields = ["file", "source", "transcript_words", "model", "summary"]
    for n, (k, src, path) in enumerate(items, 1):
        if (k, src) in done:
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        print(f"[{n}/{len(items)}] {k} ({src})")
        summary = ask(client, a.model, SUMMARY_INSTRUCTIONS, text, a.temperature)
        rows.append({"file": k, "source": src, "transcript_words": len(text.split()),
                     "model": a.model, "summary": summary})
        write_csv(a.out, rows, fields)          # save after every call
    print(f"Saved {a.out} ({len(rows)} summaries)")


# ----------------------------------------------------------------------------
# rubric
# ----------------------------------------------------------------------------


def cmd_rubric(a):
    out = Path(a.out)
    if out.exists() and not a.overwrite:
        sys.exit(f"{out} already exists, so your edits are safe. Use --overwrite to replace it.")
    concepts = DEFAULT_CONCEPTS
    if a.generate:
        need_model(a)
        data = ask_json(get_client(), a.model, RUBRIC_INSTRUCTIONS,
                        "Write the checklist now.", a.temperature)
        concepts = [c if isinstance(c, str) else c.get("concept", str(c))
                    for c in data["concepts"]]
    rubric = {
        "task": "Retelling of the Cinderella story",
        "codes": {"AC": "accurate and complete", "AI": "accurate but incomplete",
                  "IN": "inaccurate", "AB": "absent"},
        "concepts": [{"id": f"C{i:02d}", "concept": c} for i, c in enumerate(concepts, 1)],
        "rules": DEFAULT_RULES,
    }
    out.write_text(json.dumps(rubric, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {out} with {len(concepts)} concepts and {len(DEFAULT_RULES)} rules.")
    print("Review and edit it (it is plain JSON) before scoring: the rubric is your "
          "ground truth, so it should be something you and your teacher agree on.")


# ----------------------------------------------------------------------------
# score
# ----------------------------------------------------------------------------


def build_score_instructions(rubric):
    rules = "\n".join(f"- {r}" for r in rubric["rules"])
    checklist = "\n".join(f"{c['id']}: {c['concept']}" for c in rubric["concepts"])
    return SCORE_INSTRUCTIONS.format(rules=rules, checklist=checklist)


def compare(long_rows, concept_ids):
    by = {}
    for r in long_rows:
        by.setdefault((r["file"], r["source"]), {})[r["concept_id"]] = r["code"]
    credited = lambda d: {c for c, v in d.items() if v in ("AC", "AI")}
    out = []
    for f in sorted({f for f, _ in by}):
        h, w = by.get((f, "human")), by.get((f, "whisper"))
        if not (h and w):
            continue
        hs, ws, n = credited(h), credited(w), len(concept_ids)
        out.append({
            "file": f, "n_concepts": n,
            "human_coverage": round(len(hs) / n, 3),
            "whisper_coverage": round(len(ws) / n, 3),
            "concept_jaccard": round(len(hs & ws) / len(hs | ws), 3) if hs | ws else "",
            "same_code_rate": round(sum(h.get(c) == w.get(c) for c in concept_ids) / n, 3),
            "lost_in_whisper": ";".join(sorted(hs - ws)),
            "gained_in_whisper": ";".join(sorted(ws - hs)),
        })
    return out


def cmd_score(a):
    rubric = json.loads(Path(a.rubric).read_text(encoding="utf-8"))
    ids = [c["id"] for c in rubric["concepts"]]
    summaries = read_csv(a.summaries)
    if a.limit:
        summaries = summaries[:a.limit]
    if not summaries:
        sys.exit(f"No summaries found in {a.summaries}. Run `summarize` first.")
    instructions = build_score_instructions(rubric)

    if a.dry_run:
        print(f"--- DRY RUN: would send {len(summaries)} summaries. Prompt:\n")
        print(instructions + "\n\n[summary text]\n" + summaries[0]["summary"])
        return

    need_model(a)
    client = get_client()
    fields = ["file", "source", "concept_id", "code", "evidence"]
    long_rows = [] if a.overwrite else read_csv(a.out)
    done = {(r["file"], r["source"]) for r in long_rows}
    for n, s in enumerate(summaries, 1):
        if (s["file"], s["source"]) in done:
            continue
        print(f"[{n}/{len(summaries)}] {s['file']} ({s['source']})")
        data = ask_json(client, a.model, instructions,
                        "Summary to code:\n" + s["summary"], a.temperature)
        coded = {str(c.get("id")): c for c in data.get("concepts", []) if isinstance(c, dict)}
        for cid in ids:
            c = coded.get(cid, {})
            code = str(c.get("code", "AB")).strip().upper()
            long_rows.append({"file": s["file"], "source": s["source"], "concept_id": cid,
                              "code": code if code in CODES else "AB",
                              "evidence": c.get("evidence", "")})
        write_csv(a.out, long_rows, fields)
    print(f"Saved {a.out}")

    rows = compare(long_rows, ids)
    if rows:
        write_csv(a.compare_out, rows, list(rows[0]))
        print(f"\n{'file':<22}{'human':>8}{'whisper':>9}{'Jaccard':>9}{'same code':>11}")
        for r in rows:
            j = f"{r['concept_jaccard']:.0%}" if r["concept_jaccard"] != "" else "n/a"
            print(f"{r['file']:<22}{r['human_coverage']:>8.0%}{r['whisper_coverage']:>9.0%}"
                  f"{j:>9}{r['same_code_rate']:>11.0%}")
        print(f"\nCoverage = share of concepts credited (AC or AI). Saved {a.compare_out}")


# ----------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", default=os.environ.get("OPENAI_MODEL"),
                       help="model name (or set OPENAI_MODEL)")
        p.add_argument("--temperature", type=float, default=None,
                       help="optional; omitted by default because some models reject it")

    s = sub.add_parser("summarize", help="summarize every transcript with GPT")
    s.add_argument("--ref", default="cleaned", help="folder of human reference .txt files")
    s.add_argument("--hyp", default="whisper_out", help="folder of Whisper .txt files")
    s.add_argument("--out", default="summaries.csv")
    s.add_argument("--limit", type=int, help="only the first N recordings")
    s.add_argument("--dry-run", action="store_true", help="show the prompt, send nothing")
    s.add_argument("--overwrite", action="store_true")
    common(s)
    s.set_defaults(func=cmd_summarize)

    r = sub.add_parser("rubric", help="create the concepts/rules checklist")
    r.add_argument("--out", default="rubric.json")
    r.add_argument("--generate", action="store_true", help="draft the concepts with GPT")
    r.add_argument("--overwrite", action="store_true")
    common(r)
    r.set_defaults(func=cmd_rubric)

    c = sub.add_parser("score", help="code summaries against the rubric and compare")
    c.add_argument("--summaries", default="summaries.csv")
    c.add_argument("--rubric", default="rubric.json")
    c.add_argument("--out", default="concept_scores.csv")
    c.add_argument("--compare-out", default="concept_comparison.csv")
    c.add_argument("--limit", type=int, help="only the first N summaries")
    c.add_argument("--dry-run", action="store_true")
    c.add_argument("--overwrite", action="store_true")
    common(c)
    c.set_defaults(func=cmd_score)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
