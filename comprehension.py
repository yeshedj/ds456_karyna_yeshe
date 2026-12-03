#!/usr/bin/env python3
"""Stage 5: yes / no / maybe comprehension questions.

GPT reads ONE transcript at a time (the human one, then the Whisper one) and answers 16 questions with
yes / no / maybe:  yes = the text says so, no = the text contradicts it, maybe = not stated / unclear.
14 content questions are each tied to one main concept of the rubric; 2 control questions can never be
answered from a retelling, so the right answer is always "maybe" (a model that says yes is answering from
memory of the fairy tale, not from the transcript).

Does Whisper's transcript change what the model understands?
  agreement_whisper_vs_human   share of questions answered the same from both transcripts
  yes_no_flips                 questions where one gave yes and the other no (the serious disagreement)
  accuracy_*_vs_key            answers vs an answer key, in this priority order:
                                 1. gpt/comprehension_gold.csv (your own answers; columns file,question_id,gold)
                                 2. "maybe" for the control questions
                                 3. PROVISIONAL key from the main-concept coding of the human transcript
                                    (AC/AI -> yes, IC/II -> no, AB -> maybe); needs concept_rubric.py first
  control_pass_*               share of control questions answered "maybe" (should be 100%)

Outputs (gpt/)
  comprehension_answers.csv      every answer, with its evidence quote and evidence_verified
  comprehension_comparison.csv   one row per recording
"""

import argparse
import json
import sys

import rubric_data as rd
from Other.common import (add_gpt_args, ask_json, get_client, index_dir, numbered, PRIVACY_NOTE, read_csv,
                    read_text, write_csv)
from Other.concept_rubric import eff, verified

ANS_FIELDS = ["file", "source", "question_id", "segment", "question_type", "concept_ids", "question", "answer", "evidence", "evidence_verified", "model"]
QINFO = {q[0]: {"mc": q[1], "expected": q[2], "text": q[3]} for q in rd.QUESTIONS}
QIDS = [q[0] for q in rd.QUESTIONS]
CONTROLS = [q for q in QIDS if QINFO[q]["expected"]]


def ask_questions(client, model, text, temperature):
    qlist = [{"id": q[0], "question": q[3]} for q in rd.QUESTIONS]
    data = ask_json(client, model, rd.QA_PROMPT,
                    "QUESTIONS:\n" + json.dumps(qlist, indent=1) + "\n\nTEXT:\n" + numbered(text), temperature)
    return {x.get("id"): x for x in data.get("answers", []) if isinstance(x, dict)}


def run(a):
    refs, hyps = index_dir(a.ref), index_dir(a.hyp)
    keys = sorted(set(refs) & set(hyps))
    keys = keys[:a.limit] if a.limit else keys
    items = [(k, s, d[k]) for k in keys for s, d in (("human", refs), ("whisper", hyps))]
    if not items:
        sys.exit("No matching human/Whisper transcript pairs found.")
    if a.dry_run:
        print(f"--- DRY RUN: would ask {len(QIDS)} questions about each of {len(items)} transcripts.\n")
        return print(rd.QA_PROMPT + "\n\n" + "\n".join(f"{q[0]}: {q[3]}" for q in rd.QUESTIONS))

    print(PRIVACY_NOTE)
    client = get_client()
    out = f"{a.gpt_dir}/comprehension_answers.csv"
    rows = [] if a.overwrite else read_csv(out)
    done = {(r["file"], r["source"]) for r in rows}
    todo = [i for i in items if (i[0], i[1]) not in done]
    for n, (k, s, p) in enumerate(todo, 1):
        text = read_text(p)
        if not text:
            continue
        print(f"[{n}/{len(todo)}] questions {k} ({s})")
        got = ask_questions(client, a.model, text, a.temperature)
        for q in rd.QUESTIONS:
            x = got.get(q[0], {})
            ans = str(x.get("answer", "maybe")).strip().lower()
            ans = ans if ans in rd.ANSWERS else "maybe"
            ev = x.get("evidence", "") or ""
            rows.append({"file": k, "source": s, "question_id": q[0], "question": q[3], "answer": ans,
                         "evidence": ev, "evidence_verified": verified(ev, text) if ans != "maybe" else "",
                         "model": a.model})
        write_csv(out, rows, ANS_FIELDS)
    report(a.gpt_dir)


# ---------------------------------------------------------------------------


def build_key(gpt_dir, files):
    key = {}
    for r in read_csv(f"{gpt_dir}/mssg_concepts.csv"):            # provisional, from the human transcript
        if r["source"] == "human":
            for qid, q in QINFO.items():
                if q["mc"] and r["concept_id"] == f"MC{q['mc']:02d}":
                    c = eff(r, "code")
                    key[(r["file"], qid)] = "yes" if c in ("AC", "AI") else "no" if c in ("IC", "II") else "maybe"
    for f in files:                                               # controls
        for qid in CONTROLS:
            key[(f, qid)] = QINFO[qid]["expected"]
    for r in read_csv(f"{gpt_dir}/comprehension_gold.csv"):       # your own answers win
        g = (r.get("gold") or "").strip().lower()
        if g in rd.ANSWERS:
            key[(r["file"], r["question_id"])] = g
    return key


def rate(num, den):
    return round(num / den, 4) if den else ""


def report(gpt_dir):
    rows = read_csv(f"{gpt_dir}/comprehension_answers.csv")
    if not rows:
        return print("No comprehension answers yet.")
    ans = {(r["file"], r["source"], r["question_id"]): r["answer"] for r in rows}
    have = {(r["file"], r["source"]) for r in rows}
    files = sorted(f for f, s in have if s == "human" and (f, "whisper") in have)
    key = build_key(gpt_dir, files)

    out = []
    for f in files:
        h = [ans[(f, "human", q)] for q in QIDS]
        w = [ans[(f, "whisper", q)] for q in QIDS]
        keyed = [q for q in QIDS if (f, q) in key]
        out.append({
            "file": f, "n_questions": len(QIDS),
            "agreement_whisper_vs_human": rate(sum(a == b for a, b in zip(h, w)), len(QIDS)),
            "yes_no_flips": sum({a, b} == {"yes", "no"} for a, b in zip(h, w)),
            "n_keyed": len(keyed),
            "accuracy_human_vs_key": rate(sum(ans[(f, "human", q)] == key[(f, q)] for q in keyed), len(keyed)),
            "accuracy_whisper_vs_key": rate(sum(ans[(f, "whisper", q)] == key[(f, q)] for q in keyed), len(keyed)),
            "control_pass_human": rate(sum(ans[(f, "human", q)] == "maybe" for q in CONTROLS), len(CONTROLS)),
            "control_pass_whisper": rate(sum(ans[(f, "whisper", q)] == "maybe" for q in CONTROLS), len(CONTROLS)),
            "disagreeing_questions": ";".join(q for q, a, b in zip(QIDS, h, w) if a != b)})
    write_csv(f"{gpt_dir}/comprehension_comparison.csv", out)

    print(f"\n{'file':<22}{'agree':>7}{'flips':>7}{'acc human':>11}{'acc whisper':>13}{'controls':>10}")
    for r in out:
        print(f"{r['file']:<22}{(r['agreement_whisper_vs_human'] or 0):>7.0%}{r['yes_no_flips']:>7}"
              f"{(r['accuracy_human_vs_key'] or 0):>11.0%}{(r['accuracy_whisper_vs_key'] or 0):>13.0%}"
              f"{(r['control_pass_whisper'] or 0):>10.0%}")
    if not any(k[1] not in CONTROLS for k in key):
        print("\nOnly control questions have a key. Run concept_rubric.py (or add comprehension_gold.csv) "
              "to get accuracy on the content questions.")
    unv = sum(r["evidence_verified"] in ("False", False) for r in rows)
    if unv:
        print(f"WARNING: {unv} evidence quotes were not found in their transcripts.")
    print(f"Saved comprehension_comparison.csv in {gpt_dir}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_gpt_args(ap)
    ap.add_argument("--report-only", action="store_true", help="recompute metrics, no API calls")
    a = ap.parse_args()
    report(a.gpt_dir) if a.report_only else run(a)


if __name__ == "__main__":
    main()
