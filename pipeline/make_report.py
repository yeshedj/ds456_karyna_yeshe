"""Collect the mean of every metric into one Markdown file: output/evaluation/REPORT.md.

Reads whatever result files exist, so it can be run after any part of the pipeline.
This is a quick overview; the real analysis is in Analysis.qmd.
"""

import argparse
import statistics
from datetime import date
from pathlib import Path

import config
from common import read_csv

QUESTION_TYPES = {"SMI": "Stated main idea", "SD": "Stated detail", "IMI": "Implied main idea", "ID": "Implied detail"}


def mean(rows, col):
    values = []
    for r in rows:
        try:
            values.append(float(r[col]))
        except (KeyError, ValueError, TypeError):
            pass
    return statistics.mean(values) if values else None


def fmt(v, percent):
    if v is None:
        return "n/a"
    return f"{v:.1%}" if percent else f"{v:.2f}"


def table(title, rows, metrics):
    """Markdown table of means. metrics = [(label, column, show as percent)]"""
    if not rows:
        return ""
    lines = [f"## {title}", "", f"n = {len(rows)} recordings", "", "| Metric | Mean |", "|---|---|"]
    lines += [f"| {label} | {fmt(mean(rows, col), pct)} |" for label, col, pct in metrics]
    return "\n".join(lines) + "\n"


def by_type_table(rows):
    if not rows:
        return ""
    lines = ["### Comprehension by question type", "",
             "| Type | Agreement | Yes/no flips | Accuracy, human | Accuracy, Whisper |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {QUESTION_TYPES.get(r['type'], r['type'])} | {fmt(mean([r], 'agreement_whisper_vs_human'), True)} | "
                     f"{r['yes_no_flips']} | {fmt(mean([r], 'accuracy_human_vs_key'), True)} | "
                     f"{fmt(mean([r], 'accuracy_whisper_vs_key'), True)} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpt-dir", default=str(config.GPT_DIR))
    ap.add_argument("--eval-dir", default=str(config.EVAL_DIR))
    a = ap.parse_args()

    transcripts = read_csv(f"{a.eval_dir}/transcript_metrics.csv")
    concepts = read_csv(f"{a.gpt_dir}/concept_coverage.csv")
    summaries = read_csv(f"{a.gpt_dir}/summary_evaluation.csv")
    comprehension = read_csv(f"{a.gpt_dir}/comprehension_comparison.csv")
    by_type = read_csv(f"{a.gpt_dir}/comprehension_by_type.csv")

    parts = [
        f"# Whisper and GPT on Cinderella retellings ({date.today()})",
        table("1. Transcription (Whisper vs. human transcript)", transcripts, [
            ("WER, strict", "wer_strict", True), ("WER, lenient", "wer_lenient", True),
            ("Character error rate", "cer_lenient", True), ("LCS F1", "lcs_f1", True),
            ("LCS recall", "lcs_recall", True), ("Jaccard, words", "jaccard_words", True),
            ("Jaccard, word pairs", "jaccard_bigrams", True), ("Content-word recall", "content_recall", True),
            ("Noun recall", "noun_recall", True), ("Verb recall", "verb_recall", True),
            ("Length ratio (Whisper / human)", "length_ratio", False)]),
        table("2. Main concepts", concepts, [
            ("Main concept score, human", "mc_score_human", False),
            ("Main concept score, Whisper", "mc_score_whisper", False),
            ("Score difference (Whisper - human)", "mc_score_diff", False),
            ("Concept recall", "concept_recall", True)]),
        table("3. Summaries", summaries, [
            ("Faithfulness, human-based", "faithfulness_human", True),
            ("Faithfulness, Whisper-based", "faithfulness_whisper", True),
            ("Concept recall, human-based", "concept_recall_human", True),
            ("Concept recall, Whisper-based", "concept_recall_whisper", True),
            ("Invented concepts, human-based", "invented_concepts_human", False),
            ("Invented concepts, Whisper-based", "invented_concepts_whisper", False),
            ("ROUGE-L, human vs. Whisper summary", "rouge_l_f1_human_vs_whisper", True)]),
        table("4. Comprehension", comprehension, [
            ("Agreement, Whisper vs. human answers", "agreement_whisper_vs_human", True),
            ("Yes/no flips", "yes_no_flips", False),
            ("Accuracy, human transcript", "accuracy_human_vs_key", True),
            ("Accuracy, Whisper transcript", "accuracy_whisper_vs_key", True),
            ("Accuracy on covered questions, human", "accuracy_human_vs_key_covered", True),
            ("Accuracy on covered questions, Whisper", "accuracy_whisper_vs_key_covered", True)]),
        by_type_table(by_type),
    ]
    if not any([transcripts, concepts, summaries, comprehension]):
        parts.append("No results yet. Run run_pipeline.py first.")

    path = Path(a.eval_dir) / "REPORT.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(p.strip() for p in parts if p) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
