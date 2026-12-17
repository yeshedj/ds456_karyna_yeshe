"""Comprehension questions: GPT answers 32 yes/no/maybe questions about each retelling,
once from the human transcript and once from the Whisper transcript.

  yes = the text says so, no = the text contradicts it, maybe = not stated or unclear

Columns in output/gpt/comprehension_comparison.csv (one row per recording):
  agreement_whisper_vs_human    share of questions answered the same way from both transcripts
  yes_no_flips                  questions answered yes from one transcript and no from the other
  accuracy_human_vs_key         share of answers that match the answer key (rubric_data.QUESTIONS)
  accuracy_whisper_vs_key
  accuracy_*_vs_key_covered     same, but only for questions about concepts the speaker actually
                                told (coded AC or AI in the human transcript by concept_rubric.py).
                                If the speaker never mentioned the slipper, missing that question
                                isn't GPT's fault. This is the comprehension metric in the analysis.

Also writes comprehension_answers.csv (every answer with its evidence quote) and
comprehension_by_type.csv (results pooled by question type).
"""

import argparse
import json
import sys

import prompts
import rubric_data as rd
from common import (PRIVACY_NOTE, add_gpt_args, ask_json, get_client, index_dir, numbered, read_csv,
                    read_text, run_parallel, write_csv)
from concept_rubric import final, verified

ANSWER_FIELDS = ["file", "source", "question_id", "segment", "question_type", "concept_ids", "question",
                 "answer", "evidence", "evidence_verified", "model"]
QINFO = {q[0]: {"segment": q[1], "type": q[2], "concepts": q[3], "expected": q[4], "text": q[5]}
         for q in rd.QUESTIONS}
QIDS = [q[0] for q in rd.QUESTIONS]
TYPE_ORDER = ["SMI", "SD", "IMI", "ID"]


def ask_questions(client, model, text, temperature):
    """All 32 questions in one request; returns {question id: answer dict}."""
    questions = [{"id": q[0], "question": q[5]} for q in rd.QUESTIONS]
    reply = ask_json(client, model, prompts.QA_PROMPT,
                     "QUESTIONS:\n" + json.dumps(questions, indent=1) + "\n\nTEXT:\n" + numbered(text), temperature)
    return {x.get("id"): x for x in reply.get("answers", []) if isinstance(x, dict)}


def run(a):
    refs, hyps = index_dir(a.ref), index_dir(a.hyp)
    keys = sorted(set(refs) & set(hyps))
    keys = keys[:a.limit] if a.limit else keys
    items = [(k, source, paths[k]) for k in keys for source, paths in (("human", refs), ("whisper", hyps))]
    if not items:
        sys.exit("No recordings have both a human and a Whisper transcript yet.")
    if a.dry_run:
        print(f"Dry run: {len(QIDS)} questions would be asked about each of {len(items)} transcripts.\n")
        return print(prompts.QA_PROMPT + "\n\n" + "\n".join(f"{q[0]}: {q[5]}" for q in rd.QUESTIONS))

    print(PRIVACY_NOTE)
    client = get_client()
    out = f"{a.gpt_dir}/comprehension_answers.csv"
    rows = [] if a.overwrite else read_csv(out)
    done = {(r["file"], r["source"]) for r in rows}
    todo = []
    for k, source, path in items:
        text = read_text(path)
        if (k, source) not in done and text:
            todo.append((f"{k} ({source})", k, source, text))

    def work(item):
        return ask_questions(client, a.model, item[3], a.temperature)

    def handle(item, answers):
        _, k, source, text = item
        for q in rd.QUESTIONS:
            x = answers.get(q[0], {})
            answer = str(x.get("answer", "maybe")).strip().lower()
            answer = answer if answer in rd.ANSWERS else "maybe"
            evidence = x.get("evidence", "") or ""
            rows.append({"file": k, "source": source, "question_id": q[0], "segment": q[1],
                         "question_type": q[2], "concept_ids": ";".join(str(c) for c in q[3]),
                         "question": q[5], "answer": answer, "evidence": evidence,
                         "evidence_verified": verified(evidence, text) if answer != "maybe" else "",
                         "model": a.model})

    run_parallel(todo, work, handle, lambda: write_csv(out, rows, ANSWER_FIELDS), "question", a.workers)
    report(a.gpt_dir)


# ---- scoring -------------------------------------------------------------------

def gold_answers(gpt_dir):
    """Optional per-recording answer key in comprehension_gold.csv (file, question_id, gold).
    Anything listed there replaces the default expected answer."""
    gold = {}
    for r in read_csv(f"{gpt_dir}/comprehension_gold.csv"):
        g = (r.get("gold") or "").strip().lower()
        if g in rd.ANSWERS:
            gold[(r["file"], r["question_id"])] = g
    return gold


def covered_questions(gpt_dir):
    """{file: question ids whose linked concepts were all told (AC or AI) in the human transcript}"""
    told = {}
    for r in read_csv(f"{gpt_dir}/mssg_concepts.csv"):
        if r["source"] == "human" and final(r, "code") in ("AC", "AI"):
            told.setdefault(r["file"], set()).add(r["concept_id"])
    return {f: {q for q, info in QINFO.items()
                if info["concepts"] and all(f"MC{c:02d}" in ids for c in info["concepts"])}
            for f, ids in told.items()}


def rate(num, den):
    return round(num / den, 4) if den else ""


def report(gpt_dir):
    rows = read_csv(f"{gpt_dir}/comprehension_answers.csv")
    if not rows:
        return print("No comprehension answers yet.")
    ans = {(r["file"], r["source"], r["question_id"]): r["answer"] for r in rows}
    have = {(r["file"], r["source"]) for r in rows}
    files = sorted(f for f, s in have if s == "human" and (f, "whisper") in have)
    if not files:
        return print("No recording has answers for both transcripts yet.")
    gold, covered = gold_answers(gpt_dir), covered_questions(gpt_dir)

    def key(f, q):
        return gold.get((f, q), QINFO[q]["expected"])

    def stats(f, qs):
        return {
            "agreement_whisper_vs_human": rate(sum(ans[(f, "human", q)] == ans[(f, "whisper", q)] for q in qs), len(qs)),
            "yes_no_flips": sum({ans[(f, "human", q)], ans[(f, "whisper", q)]} == {"yes", "no"} for q in qs),
            "accuracy_human_vs_key": rate(sum(ans[(f, "human", q)] == key(f, q) for q in qs), len(qs)),
            "accuracy_whisper_vs_key": rate(sum(ans[(f, "whisper", q)] == key(f, q) for q in qs), len(qs)),
        }

    per_file = []
    for f in files:
        cov = [q for q in QIDS if q in covered.get(f, set())]
        cov_stats = stats(f, cov)
        per_file.append({
            "file": f, "n_questions": len(QIDS), **stats(f, QIDS), "n_covered": len(cov),
            "accuracy_human_vs_key_covered": cov_stats["accuracy_human_vs_key"],
            "accuracy_whisper_vs_key_covered": cov_stats["accuracy_whisper_vs_key"],
            "disagreeing_questions": ";".join(q for q in QIDS if ans[(f, "human", q)] != ans[(f, "whisper", q)]),
        })
    write_csv(f"{gpt_dir}/comprehension_comparison.csv", per_file)

    by_type = []
    for t in sorted({i["type"] for i in QINFO.values()}, key=lambda t: TYPE_ORDER.index(t) if t in TYPE_ORDER else 9):
        qs = [q for q in QIDS if QINFO[q]["type"] == t]
        pairs = [(f, q) for f in files for q in qs]
        n = len(pairs)
        by_type.append({
            "type": t, "n_answers": n,
            "agreement_whisper_vs_human": rate(sum(ans[(f, "human", q)] == ans[(f, "whisper", q)] for f, q in pairs), n),
            "yes_no_flips": sum({ans[(f, "human", q)], ans[(f, "whisper", q)]} == {"yes", "no"} for f, q in pairs),
            "accuracy_human_vs_key": rate(sum(ans[(f, "human", q)] == key(f, q) for f, q in pairs), n),
            "accuracy_whisper_vs_key": rate(sum(ans[(f, "whisper", q)] == key(f, q) for f, q in pairs), n),
        })
    write_csv(f"{gpt_dir}/comprehension_by_type.csv", by_type)

    print(f"{'type':<6}{'agree':>8}{'flips':>7}{'acc human':>11}{'acc whisper':>13}")
    for r in by_type:
        print(f"{r['type']:<6}{r['agreement_whisper_vs_human']:>8.2f}{r['yes_no_flips']:>7}"
              f"{r['accuracy_human_vs_key']:>11.2f}{r['accuracy_whisper_vs_key']:>13.2f}")
    if not covered:
        print("No concept codes found, so the *_covered columns are empty. Run concept_rubric.py first.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_gpt_args(ap)
    ap.add_argument("--report-only", action="store_true", help="recompute the results without calling GPT")
    a = ap.parse_args()
    if a.report_only:
        report(a.gpt_dir)
    else:
        run(a)


if __name__ == "__main__":
    main()
