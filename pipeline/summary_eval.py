"""Check the GPT summaries against the transcripts they were written from.

  faithfulness       GPT splits a summary into single claims and marks each one supported,
                     unsupported or contradicted by the transcript, quoting its evidence
                     (quotes are checked in code). faithfulness = supported / all claims.
  concept_recall     share of the transcript's main concepts that the summary kept
  invented_concepts  concepts in the summary that the transcript doesn't have
                     (GPT filling in the well-known story)
  stability          how similar the human-based and Whisper-based summaries are
                     (ROUGE-L and overlap of their concepts)
  ungrounded_word_rate, compression_ratio   quick checks that don't use GPT

Run after summarize.py and concept_rubric.py (the concept metrics need the summary codes).

Outputs in output/gpt/:
  summary_claims.csv      one row per claim. To correct a verdict, fill in human_verdict
                          and run  python summary_eval.py --report-only
  summary_evaluation.csv  one row per recording, human- and Whisper-based summary side by side
"""

import argparse
import sys

import prompts
from common import (PRIVACY_NOTE, add_gpt_args, ask_json, get_client, index_dir, lcs_scores, normalize,
                    read_csv, read_text, run_parallel, write_csv)
from concept_rubric import group_rows, present, verified
from evaluate_transcripts import STOP

CLAIM_FIELDS = ["file", "source", "claim_id", "claim", "verdict", "evidence", "evidence_verified",
                "note", "human_verdict"]
VERDICTS = ("supported", "unsupported", "contradicted")
PER_SOURCE = ["n_claims", "faithfulness", "n_unfaithful", "concept_recall", "invented_concepts",
              "ungrounded_word_rate", "compression_ratio"]


def final_verdict(row):
    """Hand-entered verdict if there is one, otherwise GPT's."""
    h = (row.get("human_verdict") or "").strip().lower()
    return h if h in VERDICTS else row["verdict"]


def ungrounded_rate(summary, source):
    """Share of the summary's content words with no word starting the same way in the
    transcript (first 5 letters). Rough, but needs no model."""
    stems = {w[:5] for w in normalize(source, "lenient")}
    words = [w for w in normalize(summary, "lenient") if w not in STOP and len(w) > 2]
    return round(sum(w[:5] not in stems for w in words) / len(words), 4) if words else ""


def rate(a, b):
    return round(a / b, 4) if b else ""


def check_claims(client, model, text, summary, temperature):
    reply = ask_json(client, model, prompts.CLAIM_PROMPT, "SOURCE:\n" + text + "\n\nSUMMARY:\n" + summary, temperature)
    return [c for c in reply.get("claims", []) if isinstance(c, dict) and c.get("claim")]


def evaluate(gpt_dir, transcripts):
    """Rebuild summary_evaluation.csv from the claims, the concept codes and the summaries."""
    summaries = {(r["file"], r["source"]): r["summary"] for r in read_csv(f"{gpt_dir}/summaries.csv")}
    claims = {}
    for r in read_csv(f"{gpt_dir}/summary_claims.csv"):
        claims.setdefault((r["file"], r["source"]), []).append(r)
    concepts = group_rows(read_csv(f"{gpt_dir}/mssg_concepts.csv"))

    out = []
    for f in sorted({k[0] for k in summaries}):
        row = {"file": f}
        for source in ("human", "whisper"):
            summary, cl, text = summaries.get((f, source)), claims.get((f, source)), transcripts.get((f, source))
            vals = dict.fromkeys(PER_SOURCE, "")
            if summary and cl:
                verdicts = [final_verdict(c) for c in cl]
                vals["n_claims"] = len(cl)
                vals["faithfulness"] = rate(verdicts.count("supported"), len(cl))
                vals["n_unfaithful"] = len(cl) - verdicts.count("supported")
            if summary and text:
                vals["ungrounded_word_rate"] = ungrounded_rate(summary, text)
                vals["compression_ratio"] = rate(len(summary.split()), len(text.split()))
            in_summary, in_text = concepts.get((f, "summary_" + source)), concepts.get((f, source))
            if in_summary and in_text:
                ps, pt = present(in_summary), present(in_text)
                vals["concept_recall"] = rate(len(ps & pt), len(pt))
                vals["invented_concepts"] = len(ps - pt)
            row.update({f"{k}_{source}": v for k, v in vals.items()})

        sh, sw = summaries.get((f, "human")), summaries.get((f, "whisper"))
        row["rouge_l_f1_human_vs_whisper"] = round(lcs_scores(normalize(sh), normalize(sw))[2], 4) if sh and sw else ""
        ch, cw = concepts.get((f, "summary_human")), concepts.get((f, "summary_whisper"))
        if ch and cw:
            a, b = present(ch), present(cw)
            row["concept_jaccard_human_vs_whisper"] = rate(len(a & b), len(a | b)) if a | b else 1.0
        else:
            row["concept_jaccard_human_vs_whisper"] = ""
        out.append(row)

    if not out:
        return print("No summaries to evaluate yet.")
    write_csv(f"{gpt_dir}/summary_evaluation.csv", out)
    faith = [r["faithfulness_human"] for r in out if r["faithfulness_human"] != ""]
    if faith:
        print(f"summary_evaluation.csv: {len(out)} recordings, mean faithfulness (human-based) {sum(faith) / len(faith):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_gpt_args(ap)
    ap.add_argument("--report-only", action="store_true", help="recompute the results without calling GPT")
    a = ap.parse_args()

    transcripts = {}
    for source, paths in (("human", index_dir(a.ref)), ("whisper", index_dir(a.hyp))):
        for k, p in paths.items():
            transcripts[(k, source)] = read_text(p)
    if a.report_only:
        return evaluate(a.gpt_dir, transcripts)

    summaries = read_csv(f"{a.gpt_dir}/summaries.csv")
    if a.limit:
        keep = sorted({s["file"] for s in summaries})[:a.limit]
        summaries = [s for s in summaries if s["file"] in keep]
    if not summaries:
        sys.exit("No summaries yet. Run summarize.py first.")
    if a.dry_run:
        s = summaries[0]
        print(f"Dry run: claims in {len(summaries)} summaries would be checked. First one ({s['file']}, {s['source']}):\n")
        return print(prompts.CLAIM_PROMPT + "\n\nSOURCE:\n" + transcripts.get((s["file"], s["source"]), "[missing]")
                     + "\n\nSUMMARY:\n" + s["summary"])

    out = f"{a.gpt_dir}/summary_claims.csv"
    rows = [] if a.overwrite else read_csv(out)
    if a.overwrite and any(r.get("human_verdict") for r in rows):
        sys.exit("summary_claims.csv has hand-entered verdicts, so --overwrite would erase them. "
                 "Rename the file first if you really want to start over.")
    print(PRIVACY_NOTE)
    client = get_client()
    done = {(r["file"], r["source"]) for r in rows}
    todo = []
    for s in summaries:
        k, source = s["file"], s["source"]
        if (k, source) in done:
            continue
        text = transcripts.get((k, source))
        if text is None:
            print(f"Skipping {k} ({source}): transcript not found")
            continue
        todo.append((f"{k} ({source})", k, source, text, s["summary"]))

    def work(item):
        return check_claims(client, a.model, item[3], item[4], a.temperature)

    def handle(item, claims):
        _, k, source, text, _ = item
        for i, c in enumerate(claims, 1):
            v = str(c.get("verdict", "unsupported")).strip().lower()
            evidence = c.get("evidence", "") or ""
            rows.append({"file": k, "source": source, "claim_id": i, "claim": c["claim"],
                         "verdict": v if v in VERDICTS else "unsupported", "evidence": evidence,
                         "evidence_verified": verified(evidence, text) if evidence else "",
                         "note": c.get("note", ""), "human_verdict": ""})

    run_parallel(todo, work, handle, lambda: write_csv(out, rows, CLAIM_FIELDS), "claim check", a.workers)
    evaluate(a.gpt_dir, transcripts)


if __name__ == "__main__":
    main()
