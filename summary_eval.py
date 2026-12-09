#!/usr/bin/env python3
"""Stage 5: how good are the GPT summaries?

A summary of an aphasic retelling can fail in three different ways, so it gets three kinds of check:

  1. FAITHFULNESS  did it say things the speaker did not say?     (claim-level check, the main one)
       GPT splits each summary into atomic claims and checks each against the SOURCE transcript the
       summary was written from: supported / unsupported / contradicted, with an exact evidence quote
       that is verified against the transcript.  faithfulness = supported claims / all claims.
       This catches hallucinations the concept rubric cannot, e.g. a "pumpkin" the speaker never mentioned.
  2. COVERAGE      did it keep what the speaker did say?          (concept rubric, from concept_rubric.py)
       concept_recall   = share of the transcript's main concepts that the summary also contains
       invented_concepts = concepts in the summary that are absent from the transcript (GPT filling in the
                           well-known story)
  3. STABILITY     does transcription error change the summary?   (Whisper-based vs human-based summary)
       rouge_l_f1 (word-level overlap) and concept_jaccard (same concepts in both summaries)
  plus two cheap checks with no model involved: ungrounded_word_rate (share of the summary's content words
  with no counterpart in the transcript) and compression ratio (summary words / transcript words).

Why claim-level: it is the standard way to measure hallucination in summaries, it needs no human-written
reference summary, and every verdict comes with a quote you can check.  Its weakness is that GPT is judging
GPT, so quotes are verified in code and you can override any verdict (fill human_verdict in
gpt/summary_claims.csv, then run  python summary_eval.py --report-only).  Spot-check at least a sample.

Outputs (gpt/)
  summary_claims.csv       one row per claim (audit trail; edit human_verdict to adjudicate)
  summary_evaluation.csv   one row per recording: the metrics above for the human- and Whisper-based summary

Run order: summarize -> rubric -> summary_eval  (coverage needs the rubric codes for the summaries).
"""
import argparse
import sys

import config
import prompts
import rubric_data as rd
from common import (add_gpt_args, ask_json, get_client, index_dir, lcs_scores, normalize, PRIVACY_NOTE,
                    read_csv, read_text, run_parallel, write_csv)
from concept_rubric import group_rows, present, verified
from evaluate_transcripts import STOP

CLAIM_FIELDS = ["file", "source", "claim_id", "claim", "verdict", "evidence", "evidence_verified",
                "note", "human_verdict"]
VERDICTS = ("supported", "unsupported", "contradicted")
PER_SOURCE = ["n_claims", "faithfulness", "n_unfaithful", "concept_recall", "invented_concepts",
              "ungrounded_word_rate", "compression_ratio"]


def verdict(r):
    h = (r.get("human_verdict") or "").strip().lower()
    return h if h in VERDICTS else r["verdict"]


def stem(w):
    return w[:5]


def ungrounded_rate(summary, source):
    """Share of the summary's content words with no same-stem word in the source (rough, no model)."""
    src = {stem(w) for w in normalize(source, "lenient")}
    cw = [w for w in normalize(summary, "lenient") if w not in STOP and len(w) > 2]
    return round(sum(stem(w) not in src for w in cw) / len(cw), 4) if cw else ""


def rate(a, b):
    return round(a / b, 4) if b else ""


def check_claims(client, model, text, summary, temperature):
    data = ask_json(client, model, prompts.CLAIM_PROMPT, "SOURCE:\n" + text + "\n\nSUMMARY:\n" + summary, temperature)
    return [c for c in data.get("claims", []) if isinstance(c, dict) and c.get("claim")]


def evaluate(a, sources):
    """Recompute summary_evaluation.csv from the claims file, the concept codes and the summaries."""
    summaries = {(r["file"], r["source"]): r["summary"] for r in read_csv(f"{a.gpt_dir}/summaries.csv")}
    claims = {}
    for r in read_csv(f"{a.gpt_dir}/summary_claims.csv"):
        claims.setdefault((r["file"], r["source"]), []).append(r)
    g = group_rows(read_csv(f"{a.gpt_dir}/mssg_concepts.csv"))

    out = []
    for f in sorted({k[0] for k in summaries}):
        row = {"file": f}
        for src in ("human", "whisper"):
            s, cl = summaries.get((f, src)), claims.get((f, src))
            t = sources.get((f, src))
            vals = dict.fromkeys(PER_SOURCE, "")
            if s and cl:
                v = [verdict(c) for c in cl]
                vals["n_claims"] = len(cl)
                vals["faithfulness"] = rate(v.count("supported"), len(cl))
                vals["n_unfaithful"] = len(cl) - v.count("supported")
            if s and t:
                vals["ungrounded_word_rate"] = ungrounded_rate(s, t)
                vals["compression_ratio"] = rate(len(s.split()), len(t.split()))
            sp, tp = g.get((f, "summary_" + src)), g.get((f, src))
            if sp and tp:
                ps, pt = present(sp), present(tp)
                vals["concept_recall"] = rate(len(ps & pt), len(pt))
                vals["invented_concepts"] = len(ps - pt)
            row.update({f"{k}_{src}": v for k, v in vals.items()})
        sh, sw = summaries.get((f, "human")), summaries.get((f, "whisper"))
        row["rouge_l_f1_human_vs_whisper"] = round(lcs_scores(normalize(sh), normalize(sw))[2], 4) if sh and sw else ""
        ch, cw = g.get((f, "summary_human")), g.get((f, "summary_whisper"))
        if ch and cw:
            a_, b_ = present(ch), present(cw)
            row["concept_jaccard_human_vs_whisper"] = rate(len(a_ & b_), len(a_ | b_)) if a_ | b_ else 1.0
        else:
            row["concept_jaccard_human_vs_whisper"] = ""
        out.append(row)
    if not out:
        return print("No summaries to evaluate yet.")
    write_csv(f"{a.gpt_dir}/summary_evaluation.csv", out)

    f_ = lambda v, p=True: "  n/a" if v in ("", None) else (f"{float(v):.0%}" if p else f"{float(v):.1f}")
    print(f"\n{'file':<22}{'faith H':>8}{'faith W':>8}{'recall H':>9}{'recall W':>9}{'invent H':>9}{'invent W':>9}{'ROUGE-L':>9}")
    for r in out:
        print(f"{r['file']:<22}{f_(r['faithfulness_human']):>8}{f_(r['faithfulness_whisper']):>8}"
              f"{f_(r['concept_recall_human']):>9}{f_(r['concept_recall_whisper']):>9}"
              f"{f_(r['invented_concepts_human'], False):>9}{f_(r['invented_concepts_whisper'], False):>9}"
              f"{f_(r['rouge_l_f1_human_vs_whisper']):>9}")
    unv = sum(c["verdict"] != "unsupported" and c["evidence_verified"] in ("False", False)
              for cl in claims.values() for c in cl)
    if unv:
        print(f"\nWARNING: {unv} evidence quotes were not found in their transcripts; check "
              f"evidence_verified=False rows in summary_claims.csv.")
    print(f"Saved summary_evaluation.csv in {a.gpt_dir}/ (H = human-based summary, W = Whisper-based)")
    print("Verdicts are AI first-pass: spot-check a sample and fill human_verdict where you disagree.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_gpt_args(ap)
    ap.add_argument("--report-only", action="store_true", help="recompute metrics, no API calls")
    a = ap.parse_args()

    refs, hyps = index_dir(a.ref), index_dir(a.hyp)
    sources = {}
    for src, d in (("human", refs), ("whisper", hyps)):
        for k, p in d.items():
            sources[(k, src)] = read_text(p)
    if a.report_only:
        return evaluate(a, sources)

    summaries = read_csv(f"{a.gpt_dir}/summaries.csv")
    if a.limit:
        keep = sorted({s["file"] for s in summaries})[:a.limit]
        summaries = [s for s in summaries if s["file"] in keep]
    if not summaries:
        if a.dry_run:
            return print("DRY RUN: no summaries exist yet (run `summarize` first), nothing to evaluate.")
        sys.exit("No summaries found. Run `summarize` first.")
    if a.dry_run:
        s = summaries[0]
        print(f"--- DRY RUN: would check the claims of {len(summaries)} summaries. First ({s['file']}, {s['source']}):\n")
        return print(prompts.CLAIM_PROMPT + "\n\nSOURCE:\n" + sources.get((s["file"], s["source"]), "[missing]") +
                     "\n\nSUMMARY:\n" + s["summary"])

    print(PRIVACY_NOTE)
    client = get_client()
    out = f"{a.gpt_dir}/summary_claims.csv"
    rows = [] if a.overwrite else read_csv(out)
    if a.overwrite and any(r.get("human_verdict") for r in rows):
        sys.exit("Refusing --overwrite: summary_claims.csv contains your human verdicts. "
                 "Move or rename the file first if you really want to start over.")
    done = {(r["file"], r["source"]) for r in rows}
    todo = []
    for s in summaries:
        k, src = s["file"], s["source"]
        if (k, src) in done:
            continue
        text = sources.get((k, src))
        if text is None:
            print(f"Skipping {k} ({src}): source transcript not found.")
            continue
        todo.append((f"{k} ({src})", k, src, text, s["summary"]))

    def work(item):
        return check_claims(client, a.model, item[3], item[4], a.temperature)

    def handle(item, claims):
        _, k, src, text, _summary = item
        for i, c in enumerate(claims, 1):
            v = str(c.get("verdict", "unsupported")).strip().lower()
            ev = c.get("evidence", "") or ""
            rows.append({"file": k, "source": src, "claim_id": i, "claim": c["claim"],
                         "verdict": v if v in VERDICTS else "unsupported", "evidence": ev,
                         "evidence_verified": verified(ev, text) if ev else "",
                         "note": c.get("note", ""), "human_verdict": ""})

    run_parallel(todo, work, handle, lambda: write_csv(out, rows, CLAIM_FIELDS), "claims", a.workers)
    evaluate(a, sources)


if __name__ == "__main__":
    main()
