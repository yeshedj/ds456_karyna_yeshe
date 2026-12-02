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




# ----------------------------------------------------------------------------
# MSSG, transcript-based comprehension, and summary quality evaluation
# These are AI-assisted first-pass annotations. Human adjudication is required.
# ----------------------------------------------------------------------------

MSSG_CONCEPTS = [
    "Dad remarried a woman with two daughters.",
    "Cinderella lives with stepmother and/or stepsisters.",
    "Stepmother and/or stepsisters were mean to Cinderella.",
    "Cinderella was a servant to the stepmother and stepsisters.",
    "Cinderella has to do all the housework.",
    "The king thinks the prince should get married.",
    "King announces there is going to be a ball in honor of son who needs to find wife.",
    "They got an invitation to the ball.",
    "They are excited about the ball.",
    "Cinderella is told by the stepmother she cannot go to the ball unless/because/until (insert reason).",
    "The stepsisters tore her dress.",
    "Stepmother and/or stepsisters went to the ball.",
    "Cinderella was upset.",
    "A fairy godmother appeared to Cinderella.",
    "The fairy godmother makes item(s) turn into item(s).",
    "The fairy godmother makes Cinderella into a beautiful princess.",
    "Cinderella went to the ball in the coach.",
    "She knew she had to be home by midnight because everything will turn back at midnight.",
    "The prince and Cinderella danced around the room.",
    "Prince falls in love with Cinderella.",
    "Cinderella realized it is midnight.",
    "She ran down the stairs.",
    "As she is running down the stairs she lost one of the glass slippers.",
    "Everything turns back to its original form.",
    "Prince finds Cinderella's shoe.",
    "She returned home in time.",
    "The prince searched door to door for Cinderella.",
    "Prince comes to Cinderella's house.",
    "The stepsisters try on the glass slipper.",
    "The slipper didn't fit the stepsisters.",
    "He put the slipper on Cinderella's foot.",
    "The slipper fits Cinderella perfectly.",
    "Cinderella and the prince were married.",
    "Cinderella and the prince lived happily ever after.",
]

# Fixed story-grammar assignments published by Greenslade et al. (2020).
# Five concepts require context-sensitive assignment and are decided in the
# model's first-pass annotation, then must be checked by a trained human rater.
PREASSIGNED_SG = {
    1: ("SETTING", None), 2: ("SETTING", None), 3: ("SETTING", None),
    4: ("SETTING", None), 5: ("SETTING", None),
    6: ("IE", 1), 7: ("IE", 1), 8: ("IE", 1),
    9: ("MS", 1), 11: ("A", 1), 12: ("DC", 1), 13: ("MS", 1),
    14: ("IE", 2), 15: ("A", 2), 16: ("DC", 2),
    21: ("IE", 4), 22: ("A", 4), 23: ("DC", 4), 24: ("DC", 4),
    25: ("DC", 4), 26: ("DC", 4),
    27: ("IE", 5), 28: ("A", 5), 29: ("A", 5), 30: ("DC", 5),
    31: ("A", 5), 32: ("DC", 5),
    33: ("CONCLUSION", None), 34: ("CONCLUSION", None),
}
MSSG_CODES = {"AC": 3, "AI": 2, "IC": 2, "II": 1, "AB": 0}
SG_PROMPT = """You are an assistant preparing a FIRST-PASS, human-reviewable annotation
for the published Cinderella Main Concept, Sequencing, and Story Grammar (MSSG)
approach. You are not a clinician and must not infer missing content from your
knowledge of Cinderella. Use only the supplied transcript.

For EACH of the 34 numbered main concepts, return:
- code: AC, AI, IC, II, or AB
  AC=all essential elements conveyed accurately;
  AI=some essential elements omitted but all produced information accurate;
  IC=all essential elements represented but at least one inaccurate;
  II=at least one essential element omitted and at least one produced element inaccurate;
  AB=no portion of the concept produced.
  The public short descriptions below are NOT the complete official essential-element checklist.
  When exact element-level evidence is unavailable, be conservative and mark confidence low.
- evidence: exact short transcript quotation, or empty if AB
- line: 1-based line number in the transcript, or null if AB. Use first occurrence.
- sequence_score: 0,1,2,3. 3 logical order; 2 out of order but speaker explicitly signals
  a repair/backtrack; 1 out of order without such signal; 0 absent.
  Apply published sequencing exceptions: 3-5 interchangeable; 6-8 interchangeable;
  9 may follow 7 or 8; 10/11 interchangeable unless 10 is an attempt, then 10 precedes 11;
  13 may follow 10, 11, or 12; 15/16 interchangeable; 18 can be placed around 17
  when it functions as episode-2 consequence, or around 21 when it functions as
  episode-4 initiating event; 19/20 interchangeable; 24-26 interchangeable.
  An absent concept receives sequence_score 0. Do not penalize omitted preceding concepts.
- story_grammar: one of SETTING, IE, A, DC, MS, CONCLUSION, or NONE
- episode: integer 1-5 or null
- confidence: HIGH, MEDIUM, or LOW
- note: brief reason for uncertain or context-sensitive decisions.

Preassigned story grammar:
SETTING: MC 1-5.
Episode 1: IE 6-8; MS 9 and 13; A 11; DC 12.
Episode 2: IE 14; A 15; DC 16.
Episode 4: IE 21; A 22; DC 23-26.
Episode 5: IE 27; A 28,29,31; DC 30,32.
CONCLUSION: MC 33-34.
Context-sensitive MCs:
10 = Episode 1 A or DC (condition = A; reason = DC; use context if neither);
17 = Episode 2 DC if departure/goes to ball; Episode 3 IE if arrival; both if both meanings;
18 = Episode 2 DC if midnight warning is consequence of transformation; Episode 4 IE if remembered
     at midnight as the next episode begins;
19 and 20 = Episode 3 A/DC depending on relative order; if both present, earlier is A and later DC.
For each concept with a fixed assignment, use the assignment above. For absent concepts use NONE/null.

Return ONLY JSON:
{"concepts":[{"id":1,"code":"AC","evidence":"...","line":12,
"sequence_score":3,"story_grammar":"SETTING","episode":null,"story_grammar_secondary":"NONE","episode_secondary":null,
"confidence":"MEDIUM","note":""}, ...]}
Include exactly 34 entries in numerical order."""

COMPREHENSION_QUESTIONS = [
    ("Q01","literal","MC02","Who does Cinderella live with?"),
    ("Q02","literal","MC03","How does the stepfamily treat Cinderella?"),
    ("Q03","literal","MC05","What work does Cinderella have to do?"),
    ("Q04","literal","MC06-MC08","Why is a ball being held, and who is invited?"),
    ("Q05","literal","MC10-MC13","What happens when Cinderella wants to go to the ball?"),
    ("Q06","literal","MC14-MC16","Who helps Cinderella, and what transformation happens?"),
    ("Q07","literal","MC17-MC20","What happens when Cinderella gets to the ball?"),
    ("Q08","causal","MC18-MC21","Why does Cinderella need to leave the ball?"),
    ("Q09","literal","MC22-MC26","What happens as Cinderella leaves the ball?"),
    ("Q10","literal","MC27-MC32","How does the prince find Cinderella?"),
    ("Q11","literal","MC33-MC34","How does the story end?"),
    ("Q12","temporal","MSSG","What happens immediately before Cinderella loses the slipper?"),
    ("Q13","causal","MSSG","Why does the prince search for Cinderella?"),
    ("Q14","inferential","MSSG","What does the slipper reveal to the prince? Answer only if the transcript supports it."),
    ("Q15","unanswerable_control","MSSG","What is Cinderella's exact age? If the transcript does not say, state that it cannot be determined."),
]

QUESTION_ANSWER_GUIDE = {
    "Q01":"She lives with her stepmother and/or stepsisters.",
    "Q02":"They are mean/cruel to her.",
    "Q03":"She has to do the housework/chores.",
    "Q04":"The king holds a ball because the prince should marry/find a wife; an invitation is sent to the household.",
    "Q05":"Her stepmother tells her she cannot go (the transcript-specific reason must be retained); the dress may be torn and the family leaves.",
    "Q06":"A fairy godmother helps her and magically transforms things and Cinderella's appearance/clothing.",
    "Q07":"She attends the ball, dances with the prince, and he falls in love with her.",
    "Q08":"She must be home by midnight because the magic will turn back/end.",
    "Q09":"She realizes it is midnight, runs down the stairs, loses a glass slipper, and the magic may reverse.",
    "Q10":"The prince searches for the owner of the glass slipper, visits homes, and comes to Cinderella's house.",
    "Q11":"The slipper fits Cinderella; she and the prince marry and live happily ever after.",
    "Q12":"She runs down the stairs / realizes it is midnight.",
    "Q13":"He has the slipper and wants to find the woman it fits.",
    "Q14":"It identifies Cinderella as the woman he danced with / the slipper's owner, only if this is stated or clearly supported.",
    "Q15":"The transcript normally does not specify an exact age; the correct answer is that it cannot be determined."
}

QA_ANSWER_PROMPT = """Answer each question using ONLY the transcript below. Do not use outside
knowledge of Cinderella. If the transcript does not contain enough information, say
'Not stated in the transcript.' Keep each answer brief. Return JSON:
{"answers":[{"question_id":"Q01","answer":"...","evidence":"exact quote or empty","answerable":true}]}
Include every supplied question ID."""

QA_JUDGE_PROMPT = """Evaluate each answer against the transcript and the reference answer guide.
Do not reward information that comes from general Cinderella knowledge rather than the transcript.
Use score 2=correct and sufficiently complete, 1=partly correct or underspecified,
0=incorrect/unsupported, and NA=the transcript genuinely does not provide an answer.
For the unanswerable-control question, score 2 only if the answer explicitly says it is
not stated/cannot be determined. Give a short rationale and identify any unsupported detail.
Return JSON: {"ratings":[{"question_id":"Q01","score":"2","rationale":"...","unsupported":"..."}, ...]}"""

SUMMARY_EVAL_PROMPT = """Evaluate this generated Cinderella retelling summary against its SOURCE transcript.
Do not reward canonical story details unless supported by the transcript. Assess:
1) coverage (0-4): important transcript events retained;
2) faithfulness (0-4): no distortions or unsupported claims;
3) hallucination_count: count of distinct unsupported factual claims;
4) coherence (1-4): clear, logically connected summary;
5) concision (1-4): appropriately concise without omitting key material.
Provide evidence quotations from the transcript for key judgments and list unsupported claims.
Return JSON:
{"coverage":0,"faithfulness":0,"hallucination_count":0,"coherence":1,"concision":1,
"unsupported_claims":[],"supported_points":[],"rationale":"..."}
Scores are model-generated screening judgments, not human gold-standard ratings."""

def _line_text(text):
    # Preserve transcript line boundaries; assign stable 1-based line numbers.
    return "\n".join(f"{i}: {line}" for i, line in enumerate(text.splitlines(), 1) if line.strip())

def _csv_append(path, rows, fields):
    p = Path(path)
    old = read_csv(p)
    keys = {(r.get("file"), r.get("source"), r.get("concept_id")) for r in old}
    for row in rows:
        k = (row.get("file"), row.get("source"), row.get("concept_id"))
        if k not in keys:
            old.append(row)
            keys.add(k)
    write_csv(p, old, fields)

def _mssg_prompt():
    concepts = "\n".join(f"MC{i:02d}: {c}" for i,c in enumerate(MSSG_CONCEPTS,1))
    return SG_PROMPT + "\n\nThe 34 concept descriptions:\n" + concepts

def _mssg_totals(items):
    mc = sum(MSSG_CODES.get(x["code"],0) for x in items)
    seq = sum(int(x.get("sequence_score",0)) for x in items)
    sg = set()
    for x in items:
        if x.get("episode") not in ("", None):
            if x.get("story_grammar") in ("IE","A","DC"):
                sg.add((int(x["episode"]), x["story_grammar"]))
        if x.get("episode_secondary") not in ("", None) and x.get("story_grammar_secondary") in ("IE","A","DC"):
            sg.add((int(x["episode_secondary"]), x["story_grammar_secondary"]))
    ep = {n: {c for e,c in sg if e == n} for n in range(1,6)}
    total_epi = sum(len(v) for v in ep.values())
    complexity = sum(1 for v in ep.values() if len(v) >= 2)
    essential = sum(1 for x in items if x["code"] != "AB" and
                    x.get("story_grammar") not in ("NONE",""))
    # MC17 may contribute two essential story grammar points if both departure
    # and arrival were explicitly expressed; the model records this in note.
    if any(int(str(x["concept_id"]).replace("MC","")) == 17 and "both" in x.get("note","").lower()
           for x in items):
        essential += 1
    return {
        "mc_composite": mc, "sequencing": seq, "mc_plus_sequencing": mc+seq,
        "essential_story_grammar_components": essential,
        "total_episodic_components": total_epi, "episodic_complexity": complexity,
    }

def cmd_mssg(a):
    refs = {key_of(p):p for p in Path(a.ref).glob("*.txt")}
    hyps = {key_of(p):p for p in Path(a.hyp).glob("*.txt")}
    keys = sorted(set(refs) | set(hyps))
    if a.limit: keys = keys[:a.limit]
    if not keys: sys.exit("No transcripts found.")
    if a.dry_run:
        p = refs.get(keys[0]) or hyps[keys[0]]
        print("DRY RUN: first-pass MSSG annotation only; no API call.")
        print(_mssg_prompt() + "\n\nTRANSCRIPT:\n" + _line_text(p.read_text(encoding="utf-8")))
        return
    need_model(a); client=get_client()
    detail_fields=["file","source","concept_id","concept","code","mc_points","evidence",
                   "line","sequence_score","story_grammar","episode","story_grammar_secondary","episode_secondary","confidence","note",
                   "human_code","human_sequence_score","human_story_grammar","human_episode"]
    total_fields=["file","source","mc_composite","sequencing","mc_plus_sequencing",
                  "essential_story_grammar_components","total_episodic_components",
                  "episodic_complexity","annotation_status","model"]
    old=read_csv(a.out); done={(r["file"],r["source"]) for r in old}
    totals=read_csv(a.summary_out); tdone={(r["file"],r["source"]) for r in totals}
    for n,k in enumerate(keys,1):
        for source, folder in (("human",refs),("whisper",hyps)):
            if k not in folder or (k,source) in done: continue
            raw=folder[k].read_text(encoding="utf-8").strip()
            if not raw: continue
            print(f"[{n}/{len(keys)}] MSSG {k} ({source})")
            data=ask_json(client,a.model,_mssg_prompt(),
                          "TRANSCRIPT WITH LINE NUMBERS:\n"+_line_text(raw),a.temperature)
            got={int(x.get("id")):x for x in data.get("concepts",[]) if str(x.get("id","")).isdigit()}
            rows=[]
            for i,concept in enumerate(MSSG_CONCEPTS,1):
                x=got.get(i,{})
                code=str(x.get("code","AB")).upper()
                if code not in MSSG_CODES: code="AB"
                try: sq=int(x.get("sequence_score",0))
                except: sq=0
                if sq not in (0,1,2,3): sq=0
                if code=="AB": sq=0
                sg=str(x.get("story_grammar","NONE")).upper()
                if sg not in ("SETTING","IE","A","DC","MS","CONCLUSION","NONE"): sg="NONE"
                ep=x.get("episode")
                if ep not in (1,2,3,4,5): ep=""
                rows.append({"file":k,"source":source,"concept_id":f"MC{i:02d}",
                    "concept":concept,"code":code,"mc_points":MSSG_CODES[code],
                    "evidence":x.get("evidence",""),"line":x.get("line") or "",
                    "sequence_score":sq,"story_grammar":sg,"episode":ep,
                    "story_grammar_secondary":str(x.get("story_grammar_secondary","NONE")).upper(),
                    "episode_secondary":x.get("episode_secondary") or "",
                    "confidence":x.get("confidence","LOW"),"note":x.get("note",""),
                    "human_code":"","human_sequence_score":"","human_story_grammar":"",
                    "human_episode":""})
            _csv_append(a.out,rows,detail_fields)
            summary={"file":k,"source":source,**_mssg_totals(rows),
                     "annotation_status":"AI_FIRST_PASS_REQUIRES_HUMAN_REVIEW","model":a.model}
            if (k,source) not in tdone:
                totals.append(summary); tdone.add((k,source))
                write_csv(a.summary_out,totals,total_fields)
    print(f"Saved MSSG concept annotations: {a.out}")
    print(f"Saved provisional MSSG totals: {a.summary_out}")
    print("IMPORTANT: These are AI first-pass scores. Adjudicate concept codes, line locations, sequencing and story grammar before research analysis.")

def cmd_questions(a):
    rows=[{"question_id":q[0],"type":q[1],"rubric_link":q[2],"question":q[3],
           "reference_answer":QUESTION_ANSWER_GUIDE[q[0]]} for q in COMPREHENSION_QUESTIONS]
    write_csv(a.out,rows,list(rows[0]))
    print(f"Saved {len(rows)} fixed questions and reference-answer guide to {a.out}. Review before data collection.")

def cmd_comprehension(a):
    refs={key_of(p):p for p in Path(a.ref).glob("*.txt")}
    hyps={key_of(p):p for p in Path(a.hyp).glob("*.txt")}
    keys=sorted(set(refs)|set(hyps))
    if a.limit: keys=keys[:a.limit]
    if a.dry_run:
        print("DRY RUN: no API calls.")
        print(QA_ANSWER_PROMPT+"\n\n"+str(COMPREHENSION_QUESTIONS))
        return
    need_model(a); client=get_client()
    qlist=[{"id":q[0],"type":q[1],"question":q[3]} for q in COMPREHENSION_QUESTIONS]
    answer_rows=read_csv(a.answers_out); done={(r["file"],r["source"]) for r in answer_rows}
    score_rows=read_csv(a.scores_out); sdone={(r["file"],r["source"]) for r in score_rows}
    for n,k in enumerate(keys,1):
        for source,folder in (("human",refs),("whisper",hyps)):
            if k not in folder or (k,source) in done: continue
            raw=folder[k].read_text(encoding="utf-8").strip()
            if not raw: continue
            print(f"[{n}/{len(keys)}] Comprehension {k} ({source})")
            answers=ask_json(client,a.model,QA_ANSWER_PROMPT,
                "QUESTIONS:\n"+json.dumps(qlist)+"\nTRANSCRIPT:\n"+_line_text(raw),a.temperature)
            amap={x.get("question_id"):x for x in answers.get("answers",[])}
            judge_input={"questions":qlist,"reference_answers":QUESTION_ANSWER_GUIDE,
                         "model_answers":answers.get("answers",[]),"transcript":_line_text(raw)}
            ratings=ask_json(client,a.model,QA_JUDGE_PROMPT,json.dumps(judge_input),a.temperature)
            rmap={x.get("question_id"):x for x in ratings.get("ratings",[])}
            for q in COMPREHENSION_QUESTIONS:
                x=amap.get(q[0],{}); y=rmap.get(q[0],{})
                answer_rows.append({"file":k,"source":source,"question_id":q[0],
                    "question":q[3],"answer":x.get("answer",""),"evidence":x.get("evidence",""),
                    "score":y.get("score",""),"rationale":y.get("rationale",""),
                    "unsupported":y.get("unsupported",""),"rating_status":"MODEL_JUDGMENT_REQUIRES_HUMAN_REVIEW"})
            write_csv(a.answers_out,answer_rows,["file","source","question_id","question","answer",
                "evidence","score","rationale","unsupported","rating_status"])
            done.add((k,source))
    print(f"Saved model answers and first-pass ratings to {a.answers_out}")
    print("Ratings are not gold-standard; human scoring is needed to estimate model accuracy.")

def cmd_evaluate_summaries(a):
    refs={key_of(p):p for p in Path(a.ref).glob("*.txt")}
    hyps={key_of(p):p for p in Path(a.hyp).glob("*.txt")}
    summaries=read_csv(a.summaries)
    if a.limit: summaries=summaries[:a.limit]
    if not summaries: sys.exit("No summaries found.")
    if a.dry_run:
        s=summaries[0]; p=(hyps if s["source"]=="whisper" else refs).get(s["file"])
        print("DRY RUN: no API calls.")
        print(SUMMARY_EVAL_PROMPT+"\n\nSOURCE:\n"+(p.read_text(encoding="utf-8") if p else "[missing]")+
              "\n\nSUMMARY:\n"+s["summary"])
        return
    need_model(a); client=get_client()
    rows=[] if a.overwrite else read_csv(a.out)
    done={(r["file"],r["source"]) for r in rows}
    fields=["file","source","model","coverage","faithfulness","hallucination_count",
            "coherence","concision","unsupported_claims","supported_points","rationale",
            "evaluation_status"]
    for n,s in enumerate(summaries,1):
        k,source=s["file"],s["source"]
        if (k,source) in done: continue
        p=(hyps if source=="whisper" else refs).get(k)
        if p is None:
            print(f"Skipping {k} ({source}): source transcript not found.")
            continue
        print(f"[{n}/{len(summaries)}] Summary evaluation {k} ({source})")
        data=ask_json(client,a.model,SUMMARY_EVAL_PROMPT,
            "SOURCE TRANSCRIPT:\n"+p.read_text(encoding="utf-8").strip()+
            "\n\nGENERATED SUMMARY:\n"+s["summary"],a.temperature)
        rows.append({"file":k,"source":source,"model":a.model,
            "coverage":data.get("coverage",""),"faithfulness":data.get("faithfulness",""),
            "hallucination_count":data.get("hallucination_count",""),
            "coherence":data.get("coherence",""),"concision":data.get("concision",""),
            "unsupported_claims":" | ".join(data.get("unsupported_claims",[])),
            "supported_points":" | ".join(data.get("supported_points",[])),
            "rationale":data.get("rationale",""),
            "evaluation_status":"MODEL_JUDGMENT_REQUIRES_HUMAN_REVIEW"})
        write_csv(a.out,rows,fields)
    print(f"Saved summary quality evaluations to {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", default=os.environ.get("OPENAI_MODEL"))
        p.add_argument("--temperature", type=float, default=None)

    s=sub.add_parser("summarize",help="summarize every transcript with GPT")
    s.add_argument("--ref",default="cleaned"); s.add_argument("--hyp",default="whisper_out")
    s.add_argument("--out",default="summaries.csv"); s.add_argument("--limit",type=int)
    s.add_argument("--dry-run",action="store_true"); s.add_argument("--overwrite",action="store_true")
    common(s); s.set_defaults(func=cmd_summarize)

    r=sub.add_parser("rubric",help="create the legacy 14-concept checklist")
    r.add_argument("--out",default="rubric.json"); r.add_argument("--generate",action="store_true")
    r.add_argument("--overwrite",action="store_true"); common(r); r.set_defaults(func=cmd_rubric)

    c=sub.add_parser("score",help="code legacy summaries against the 14-concept rubric")
    c.add_argument("--summaries",default="summaries.csv"); c.add_argument("--rubric",default="rubric.json")
    c.add_argument("--out",default="concept_scores.csv"); c.add_argument("--compare-out",default="concept_comparison.csv")
    c.add_argument("--limit",type=int); c.add_argument("--dry-run",action="store_true")
    c.add_argument("--overwrite",action="store_true"); common(c); c.set_defaults(func=cmd_score)

    m=sub.add_parser("mssg",help="AI-assisted first-pass MSSG coding of source transcripts")
    m.add_argument("--ref",default="cleaned"); m.add_argument("--hyp",default="whisper_out")
    m.add_argument("--out",default="mssg_concepts.csv"); m.add_argument("--summary-out",default="mssg_totals.csv")
    m.add_argument("--limit",type=int); m.add_argument("--dry-run",action="store_true"); common(m); m.set_defaults(func=cmd_mssg)

    q=sub.add_parser("questions",help="write the fixed transcript-comprehension question bank")
    q.add_argument("--out",default="comprehension_question_bank.csv"); q.set_defaults(func=cmd_questions)

    qa=sub.add_parser("comprehension",help="answer and first-pass score questions using each transcript")
    qa.add_argument("--ref",default="cleaned"); qa.add_argument("--hyp",default="whisper_out")
    qa.add_argument("--answers-out",default="comprehension_results.csv")
    qa.add_argument("--scores-out",default="comprehension_results.csv")
    qa.add_argument("--limit",type=int); qa.add_argument("--dry-run",action="store_true")
    common(qa); qa.set_defaults(func=cmd_comprehension)

    ev=sub.add_parser("evaluate-summaries",help="evaluate summary coverage, faithfulness, hallucinations and quality")
    ev.add_argument("--ref",default="cleaned"); ev.add_argument("--hyp",default="whisper_out"); ev.add_argument("--summaries",default="summaries.csv")
    ev.add_argument("--out",default="summary_evaluation.csv"); ev.add_argument("--limit",type=int)
    ev.add_argument("--dry-run",action="store_true"); ev.add_argument("--overwrite",action="store_true")
    common(ev); ev.set_defaults(func=cmd_evaluate_summaries)

    a=ap.parse_args()
    if a.cmd=="comprehension" and a.answers_out==a.scores_out:
        pass
    a.func(a)


if __name__ == "__main__":
    main()
