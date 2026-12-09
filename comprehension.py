#!/usr/bin/env python3
"""Stage 5: yes / no / maybe comprehension questions.

GPT reads ONE transcript at a time (the human one, then the Whisper one) and answers every question with
yes / no / maybe:  yes = the text says so, no = the text contradicts it, maybe = not stated / unclear.
Each question has a segment, a type (SMI, SD, IMI, ID), the rubric concepts it relies on, and an expected
answer (the key written in rubric_data.QUESTIONS).

Does Whisper's transcript change what the model understands?
  agreement_whisper_vs_human   share of questions answered the same from both transcripts
  yes_no_flips                 questions where one gave yes and the other no (the serious disagreement)
  accuracy_*_vs_key            share of answers equal to the key. The key is the expected answer in
                               rubric_data.QUESTIONS, unless gpt/comprehension_gold.csv (columns file,question_id,gold)
                               gives your own answer for that recording.
  accuracy_*_vs_key_covered    the same, only for questions whose linked concepts the speaker actually produced
                               (coded AC or AI in the HUMAN transcript; needs concept_rubric.py first). A wrong
                               answer on an uncovered question is the speaker's omission, not a comprehension error.

Outputs (gpt/)
  comprehension_answers.csv      every answer, with its evidence quote and evidence_verified
  comprehension_comparison.csv   one row per recording
"""

import argparse
import json
import sys

import rubric_data as rd
from common import (add_gpt_args, ask_json, get_client, index_dir, numbered, PRIVACY_NOTE, read_csv,
                    read_text, run_parallel, write_csv)
from concept_rubric import eff, verified

ANS_FIELDS = ["file", "source", "question_id", "segment", "question_type", "concept_ids", "question", "answer", "evidence", "evidence_verified", "model"]
QINFO = {q[0]: {"segment": q[1], "type": q[2], "concepts": q[3], "expected": q[4], "text": q[5]} for q in rd.QUESTIONS}
QIDS = [q[0] for q in rd.QUESTIONS]


def ask_questions(client, model, text, temperature):
    qlist = [{"id": q[0], "question": q[5]} for q in rd.QUESTIONS]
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
        return print(rd.QA_PROMPT + "\n\n" + "\n".join(f"{q[0]}: {q[5]}" for q in rd.QUESTIONS))

    print(PRIVACY_NOTE)
    client = get_client()
    out = f"{a.gpt_dir}/comprehension_answers.csv"
    rows = [] if a.overwrite else read_csv(out)
    done = {(r["file"], r["source"]) for r in rows}
    todo = []
    for k, s, p in items:
        if (k, s) in done:
            continue
        text = read_text(p)
        if text:
            todo.append((f"{k} ({s})", k, s, text))

    def work(item):
        return ask_questions(client, a.model, item[3], a.temperature)

    def handle(item, got):
        _, k, s, text = item
        for q in rd.QUESTIONS:
            x = got.get(q[0], {})
            ans = str(x.get("answer", "maybe")).strip().lower()
            ans = ans if ans in rd.ANSWERS else "maybe"
            ev = x.get("evidence", "") or ""
            rows.append({"file": k, "source": s, "question_id": q[0], "segment": q[1], "question_type": q[2],
                         "concept_ids": ";".join(str(c) for c in q[3]), "question": q[5], "answer": ans,
                         "evidence": ev, "evidence_verified": verified(ev, text) if ans != "maybe" else "",
                         "model": a.model})

    run_parallel(todo, work, handle, lambda: write_csv(out, rows, ANS_FIELDS), "questions", a.workers)
    report(a.gpt_dir)


# ---------------------------------------------------------------------------


def build_key(gpt_dir):
    """Own answers from comprehension_gold.csv override the expected answers in rubric_data.QUESTIONS."""
    gold = {}
    for r in read_csv(f"{gpt_dir}/comprehension_gold.csv"):
        g = (r.get("gold") or "").strip().lower()
        if g in rd.ANSWERS:
            gold[(r["file"], r["question_id"])] = g
    return gold


def covered_questions(gpt_dir):
    """{file: set of question ids whose linked concepts are ALL produced (AC/AI) in the human transcript}."""
    present = {}
    for r in read_csv(f"{gpt_dir}/mssg_concepts.csv"):
        if r["source"] == "human" and eff(r, "code") in ("AC", "AI"):
            present.setdefault(r["file"], set()).add(r["concept_id"])
    return {f: {q for q, i in QINFO.items() if i["concepts"] and all(f"MC{c:02d}" in ids for c in i["concepts"])}
            for f, ids in present.items()}


def rate(num, den):
    return round(num / den, 4) if den else ""


def pct(x):
    return "n/a" if x == "" else f"{x:.0%}"


def report(gpt_dir):
    rows = read_csv(f"{gpt_dir}/comprehension_answers.csv")
    if not rows:
        return print("No comprehension answers yet.")
    ans = {(r["file"], r["source"], r["question_id"]): r["answer"] for r in rows}
    have = {(r["file"], r["source"]) for r in rows}
    files = sorted(f for f, s in have if s == "human" and (f, "whisper") in have)
    gold, cov = build_key(gpt_dir), covered_questions(gpt_dir)
    key = lambda f, q: gold.get((f, q), QINFO[q]["expected"])

    def stats(f, qs):
        return {"agreement_whisper_vs_human": rate(sum(ans[(f, "human", q)] == ans[(f, "whisper", q)] for q in qs), len(qs)),
                "yes_no_flips": sum({ans[(f, "human", q)], ans[(f, "whisper", q)]} == {"yes", "no"} for q in qs),
                "accuracy_human_vs_key": rate(sum(ans[(f, "human", q)] == key(f, q) for q in qs), len(qs)),
                "accuracy_whisper_vs_key": rate(sum(ans[(f, "whisper", q)] == key(f, q) for q in qs), len(qs))}

    out, bytype = [], {}
    for f in files:
        c = [q for q in QIDS if q in cov.get(f, set())]
        row = {"file": f, "n_questions": len(QIDS), **stats(f, QIDS), "n_covered": len(c)}
        cs = stats(f, c)
        row["accuracy_human_vs_key_covered"] = cs["accuracy_human_vs_key"]
        row["accuracy_whisper_vs_key_covered"] = cs["accuracy_whisper_vs_key"]
        row["disagreeing_questions"] = ";".join(q for q in QIDS if ans[(f, "human", q)] != ans[(f, "whisper", q)])
        out.append(row)
    write_csv(f"{gpt_dir}/comprehension_comparison.csv", out)

    types = sorted({i["type"] for i in QINFO.values()}, key=lambda t: ["SMI", "SD", "IMI", "ID"].index(t) if t in ("SMI", "SD", "IMI", "ID") else 9)
    bt = []
    for t in types:
        qs = [q for q in QIDS if QINFO[q]["type"] == t]
        n = len(files) * len(qs)
        agree = sum(ans[(f, "human", q)] == ans[(f, "whisper", q)] for f in files for q in qs)
        flips = sum({ans[(f, "human", q)], ans[(f, "whisper", q)]} == {"yes", "no"} for f in files for q in qs)
        ah = sum(ans[(f, "human", q)] == key(f, q) for f in files for q in qs)
        aw = sum(ans[(f, "whisper", q)] == key(f, q) for f in files for q in qs)
        bt.append({"type": t, "n_answers": n, "agreement_whisper_vs_human": rate(agree, n), "yes_no_flips": flips,
                   "accuracy_human_vs_key": rate(ah, n), "accuracy_whisper_vs_key": rate(aw, n)})
    write_csv(f"{gpt_dir}/comprehension_by_type.csv", bt)

    print(f"\n{'file':<22}{'agree':>7}{'flips':>7}{'acc human':>11}{'acc whisper':>13}{'covered':>9}")
    for r in out:
        print(f"{r['file']:<22}{pct(r['agreement_whisper_vs_human']):>7}{r['yes_no_flips']:>7}"
              f"{pct(r['accuracy_human_vs_key']):>11}{pct(r['accuracy_whisper_vs_key']):>13}{r['n_covered']:>9}")
    print(f"\n{'type':<8}{'agree':>7}{'flips':>7}{'acc human':>11}{'acc whisper':>13}")
    for r in bt:
        print(f"{r['type']:<8}{pct(r['agreement_whisper_vs_human']):>7}{r['yes_no_flips']:>7}"
              f"{pct(r['accuracy_human_vs_key']):>11}{pct(r['accuracy_whisper_vs_key']):>13}")
    if not cov:
        print("\n'covered' is 0 because gpt/mssg_concepts.csv has no human-transcript concept codes yet (run concept_rubric.py).")
    unv = sum(r["evidence_verified"] in ("False", False) for r in rows)
    if unv:
        print(f"WARNING: {unv} evidence quotes were not found in their transcripts.")
    print(f"Saved comprehension_comparison.csv and comprehension_by_type.csv in {gpt_dir}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_gpt_args(ap)
    ap.add_argument("--report-only", action="store_true", help="recompute metrics, no API calls")
    a = ap.parse_args()
    report(a.gpt_dir) if a.report_only else run(a)


if __name__ == "__main__":
    main()
