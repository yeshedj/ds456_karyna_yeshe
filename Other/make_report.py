#!/usr/bin/env python3
"""Stage 6: collect the results into one readable report (evaluation/REPORT.md).

Reads whatever exists, so it is safe to run after any subset of stages.  If groups.csv
(columns: file,group) exists, group means are shown next to the overall mean.
"""
import argparse
import os
import statistics
from datetime import date

import Other.config as config
from Other.common import load_groups, read_csv


def mean(rows, col):
    v = []
    for r in rows:
        try:
            v.append(float(r[col]))
        except (KeyError, ValueError, TypeError):
            pass
    return statistics.mean(v) if v else None


def fmt(v, pct):
    return "n/a" if v is None else (f"{v:.1%}" if pct else f"{v:.2f}")


def table(title, note, rows, specs, groups):
    """specs = [(label, column, is_percent)]; one column per group, plus overall."""
    if not rows:
        return ""
    labels = ["all"] + sorted(set(groups.values()))
    def subset(l):
        return rows if l == "all" else [r for r in rows if groups.get(r["file"]) == l]
    out = [f"## {title}", "", note, "",
           "| Metric | " + " | ".join(f"{l} (n={len(subset(l))})" for l in labels) + " |",
           "|---|" + "---|" * len(labels)]
    for label, col, p in specs:
        out.append(f"| {label} | " + " | ".join(fmt(mean(subset(l), col), p) for l in labels) + " |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpt-dir", default=str(config.GPT_DIR))
    ap.add_argument("--eval-dir", default=str(config.EVAL_DIR))
    a = ap.parse_args()
    groups = load_groups()
    tm = read_csv(f"{a.eval_dir}/transcript_metrics.csv")
    mc = read_csv(f"{a.gpt_dir}/mssg_comparison.csv")
    sf = read_csv(f"{a.gpt_dir}/summary_fidelity.csv")
    cc = read_csv(f"{a.gpt_dir}/comprehension_comparison.csv")

    parts = [f"# Whisper on aphasic Cinderella retellings: results ({date.today()})", "",
             "Pilot results, descriptive only. With samples this small, look at individual recordings (the "
             "per-file CSVs) before drawing conclusions. GPT-derived scores are first-pass annotations and "
             "need human adjudication.", "",
             table("1. Transcript accuracy (Whisper vs human transcript)",
                   "Lenient WER ignores filler words, repeats, punctuation and hyphen/compound variants; "
                   "strict WER does not.", tm,
                   [("WER, strict", "wer_strict", True), ("WER, lenient", "wer_lenient", True),
                    ("Substitutions per recording", "subs", False), ("Deletions per recording", "dels", False),
                    ("Insertions per recording", "ins", False)], groups),
             table("2. Concept preservation (main concept rubric)",
                   "Does the Whisper transcript still contain the story concepts the human transcript contains?", mc,
                   [("Concept recall (human concepts kept by Whisper)", "concept_recall", True),
                    ("Main concept composite, human (max 102)", "mc_composite_human", False),
                    ("Main concept composite, Whisper", "mc_composite_whisper", False),
                    ("Composite difference (Whisper - human)", "mc_composite_diff", False)], groups)]
    for src, label in (("summary_human", "3a. Summaries written from the human transcript"),
                       ("summary_whisper", "3b. Summaries written from the Whisper transcript")):
        parts.append(table(label, "Concepts the summary kept from its transcript, and concepts it invented "
                           "(in the summary but not in the transcript).",
                           [r for r in sf if r["summary_source"] == src],
                           [("Concept recall", "concept_recall", True),
                            ("Invented concepts per summary", "invented_concepts", False)], groups))
    parts.append(table("4. Yes/no/maybe comprehension",
                       "Does the model answer the same way from the Whisper transcript as from the human one?", cc,
                       [("Agreement, Whisper vs human answers", "agreement_whisper_vs_human", True),
                        ("Yes/no flips per recording", "yes_no_flips", False),
                        ("Accuracy vs key, human transcript", "accuracy_human_vs_key", True),
                        ("Accuracy vs key, Whisper transcript", "accuracy_whisper_vs_key", True),
                        ("Control questions answered 'maybe', Whisper", "control_pass_whisper", True)], groups))
    if not any([tm, mc, sf, cc]):
        parts.append("_No result files found yet. Run pipeline_runner.py first._")
    os.makedirs(a.eval_dir, exist_ok=True)
    path = f"{a.eval_dir}/REPORT.md"
    open(path, "w", encoding="utf-8").write("\n".join(p for p in parts if p))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
