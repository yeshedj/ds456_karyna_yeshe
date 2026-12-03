#!/usr/bin/env python3
"""Stage 7: collect the results into one readable report (evaluation/REPORT.md).

Reads whatever exists, so it is safe to run after any subset of stages.  If groups.csv
(columns: file,group) exists, group means are shown next to the overall mean.  Metrics that a file does not
contain are shown as n/a, so the report works with slightly different versions of the stage outputs.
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


def by_type_table(rows):
    if not rows:
        return ""
    names = {"SMI": "Stated main idea", "SD": "Stated detail", "IMI": "Implied main idea", "ID": "Implied detail"}
    out = ["### Comprehension by question type (pooled over recordings)", "",
           "| Type | Agreement, Whisper vs human | Yes/no flips | Accuracy vs key, human | Accuracy vs key, Whisper |",
           "|---|---|---|---|---|"]
    for r in rows:
        g = lambda c, p=True: fmt(mean([r], c), p)
        out.append(f"| {names.get(r['type'], r['type'])} | {g('agreement_whisper_vs_human')} | "
                   f"{r.get('yes_no_flips', 'n/a')} | {g('accuracy_human_vs_key')} | {g('accuracy_whisper_vs_key')} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpt-dir", default=str(config.GPT_DIR))
    ap.add_argument("--eval-dir", default=str(config.EVAL_DIR))
    a = ap.parse_args()
    groups = load_groups()
    tm = read_csv(f"{a.eval_dir}/transcript_metrics.csv")
    cc = read_csv(f"{a.gpt_dir}/concept_coverage.csv")
    se = read_csv(f"{a.gpt_dir}/summary_evaluation.csv")
    co = read_csv(f"{a.gpt_dir}/comprehension_comparison.csv")
    bt = read_csv(f"{a.gpt_dir}/comprehension_by_type.csv")

    parts = [f"# Whisper on aphasic Cinderella retellings: results ({date.today()})", "",
             "Pilot results, descriptive only. With samples this small, look at individual recordings (the "
             "per-file CSVs) before drawing conclusions. GPT-derived scores are first-pass annotations and "
             "need human adjudication.", "",
             table("1. Transcript accuracy (Whisper vs human transcript)",
                   "Lenient WER ignores filler words, repeats, punctuation and hyphen/compound variants; strict "
                   "WER does not. LCS F1, Jaccard and content-word recall show how much content survives even "
                   "where WER is high.", tm,
                   [("WER, strict", "wer_strict", True), ("WER, lenient", "wer_lenient", True),
                    ("Character error rate", "cer_lenient", True),
                    ("LCS F1 (order-aware overlap)", "lcs_f1", True), ("LCS recall", "lcs_recall", True),
                    ("Jaccard, word types", "jaccard_words", True), ("Jaccard, word pairs", "jaccard_bigrams", True),
                    ("Content-word recall", "content_recall", True), ("Noun recall (needs NLTK)", "noun_recall", True),
                    ("Verb recall (needs NLTK)", "verb_recall", True),
                    ("Length ratio (Whisper / human)", "length_ratio", False)], groups),
             table("2. Concept coverage (main concept analysis)",
                   "Main concept score = 3 x AC + 2 x AI + 2 x IC + 1 x II (max 102). Concept recall = share of "
                   "the human transcript's concepts that the Whisper transcript also contains.", cc,
                   [("Main concept score, human", "mc_score_human", False),
                    ("Main concept score, Whisper", "mc_score_whisper", False),
                    ("Score difference (Whisper - human)", "mc_score_diff", False),
                    ("Percent of maximum, human", "mc_percent_human", True),
                    ("Percent of maximum, Whisper", "mc_percent_whisper", True),
                    ("Accurate and complete concepts, human", "n_ac_human", False),
                    ("Accurate and complete concepts, Whisper", "n_ac_whisper", False),
                    ("Concept recall (human concepts kept by Whisper)", "concept_recall", True)], groups),
             table("3. Summary quality",
                   "Faithfulness = share of the summary's claims the transcript supports. Concept recall = "
                   "share of the transcript's concepts the summary keeps. Invented = concepts in the summary "
                   "that the transcript lacks. Stability compares the Whisper-based and human-based summaries.", se,
                   [("Faithfulness, human-based summary", "faithfulness_human", True),
                    ("Faithfulness, Whisper-based summary", "faithfulness_whisper", True),
                    ("Unfaithful claims per summary, human-based", "n_unfaithful_human", False),
                    ("Unfaithful claims per summary, Whisper-based", "n_unfaithful_whisper", False),
                    ("Concept recall, human-based", "concept_recall_human", True),
                    ("Concept recall, Whisper-based", "concept_recall_whisper", True),
                    ("Invented concepts per summary, human-based", "invented_concepts_human", False),
                    ("Invented concepts per summary, Whisper-based", "invented_concepts_whisper", False),
                    ("Ungrounded word rate, human-based", "ungrounded_word_rate_human", True),
                    ("Ungrounded word rate, Whisper-based", "ungrounded_word_rate_whisper", True),
                    ("Stability: ROUGE-L, human vs Whisper summary", "rouge_l_f1_human_vs_whisper", True),
                    ("Stability: concept Jaccard, human vs Whisper summary", "concept_jaccard_human_vs_whisper", True)],
                   groups),
             table("4. Yes/no/maybe comprehension",
                   "Does the model answer the same way from the Whisper transcript as from the human one? "
                   "'Covered' = only questions whose concepts the speaker actually produced.", co,
                   [("Agreement, Whisper vs human answers", "agreement_whisper_vs_human", True),
                    ("Yes/no flips per recording", "yes_no_flips", False),
                    ("Accuracy vs key, human transcript", "accuracy_human_vs_key", True),
                    ("Accuracy vs key, Whisper transcript", "accuracy_whisper_vs_key", True),
                    ("Accuracy vs key (covered questions), human", "accuracy_human_vs_key_covered", True),
                    ("Accuracy vs key (covered questions), Whisper", "accuracy_whisper_vs_key_covered", True)], groups),
             by_type_table(bt)]
    if not any([tm, cc, se, co]):
        parts.append("_No result files found yet. Run pipeline_runner.py first._")
    os.makedirs(a.eval_dir, exist_ok=True)
    path = f"{a.eval_dir}/REPORT.md"
    open(path, "w", encoding="utf-8").write("\n".join(p for p in parts if p))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
