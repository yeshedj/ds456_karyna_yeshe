"""Compare each Whisper transcript with the cleaned human transcript.

Most metrics use the "lenient" text from common.normalize (no fillers, repeats or
hyphen differences). WER is also given on "strict" text to show how much of the
error is only formatting.

Columns in output/evaluation/transcript_metrics.csv (one row per recording):
  wer_strict, wer_lenient   word error rate = (substitutions + deletions + insertions) / human words
  subs, dels, ins           the edit counts behind wer_lenient
  cer_lenient               character error rate
  lcs_precision/recall/f1   longest common subsequence: words matched in the same order
                            (lcs_f1 is the transcription metric we used in the analysis)
  jaccard_words             overlap of the two vocabularies, ignoring order
  jaccard_bigrams           overlap of word pairs
  content_recall            share of the human transcript's content words that Whisper got
  noun_recall, verb_recall  same, by part of speech (uses NLTK)
  length_ratio              Whisper words / human words

Also writes transcript_edits.csv (every individual edit, for checking by hand) and
transcript_metrics_summary.csv (mean, median, min, max of each metric).
"""

import argparse
import statistics
from collections import Counter

from rapidfuzz.distance import Levenshtein

import config
from common import align, jaccard, lcs_scores, load_pairs, normalize, read_text, write_csv

# function words, used for content-word recall when NLTK isn't available
STOP = set("""a an the and or but if so then than that this these those of in on at to for from by with
as is are was were be been being am do does did have has had i you he she it we they me him her us them
my your his its our their not no yes oh well just very too also there here what who whom which when where
why how all any each some can could would should will shall may might must up out about into over again""".split())

METRICS = ["wer_strict", "wer_lenient", "cer_lenient", "lcs_precision", "lcs_recall", "lcs_f1",
           "jaccard_words", "jaccard_bigrams", "content_recall", "noun_recall", "verb_recall", "length_ratio"]


def merge_compounds(ref, hyp):
    """Count 'step sister' and 'stepsister' as the same word. Two words are only joined
    when the joined form appears in the other transcript."""
    def merge(words, other):
        vocab, out, i = set(other), [], 0
        while i < len(words):
            if i + 1 < len(words) and words[i] + words[i + 1] in vocab and words[i] not in vocab:
                out.append(words[i] + words[i + 1])
                i += 2
            else:
                out.append(words[i])
                i += 1
        return out
    return merge(ref, hyp), merge(hyp, ref)


def get_tagger():
    """NLTK's part-of-speech tagger, or None if it isn't installed/downloaded."""
    try:
        import nltk
        nltk.pos_tag(["test"])
        return nltk.pos_tag
    except Exception:
        return None


def word_class(tag):
    return {"N": "noun", "V": "verb", "J": "adj", "R": "adv"}.get(tag[:1])


def recall(ref_words, hyp_words):
    """Share of ref_words that also appear in hyp_words (counting repeats)."""
    if not ref_words:
        return ""
    return round(sum((Counter(ref_words) & Counter(hyp_words)).values()) / len(ref_words), 4)


def bigrams(words):
    return list(zip(words, words[1:]))


def evaluate_pair(key, ref_text, hyp_text, tagger):
    """Metrics row and list of edits for one recording."""
    ref_s, hyp_s = normalize(ref_text, "strict"), normalize(hyp_text, "strict")
    ref, hyp = merge_compounds(normalize(ref_text, "lenient"), normalize(hyp_text, "lenient"))
    dist_strict, _ = align(ref_s, hyp_s)
    dist, ops = align(ref, hyp)
    p, r, f = lcs_scores(ref, hyp)
    ref_chars, hyp_chars = " ".join(ref), " ".join(hyp)

    row = {
        "file": key, "ref_words": len(ref), "hyp_words": len(hyp),
        "length_ratio": round(len(hyp) / len(ref), 3) if ref else "",
        "wer_strict": round(dist_strict / len(ref_s), 4) if ref_s else "",
        "wer_lenient": round(dist / len(ref), 4) if ref else "",
        "subs": sum(o == "S" for o, _, _ in ops),
        "dels": sum(o == "D" for o, _, _ in ops),
        "ins": sum(o == "I" for o, _, _ in ops),
        "cer_lenient": round(Levenshtein.distance(ref_chars, hyp_chars) / len(ref_chars), 4) if ref_chars else "",
        "lcs_precision": round(p, 4), "lcs_recall": round(r, 4), "lcs_f1": round(f, 4),
        "jaccard_words": round(jaccard(ref, hyp), 4),
        "jaccard_bigrams": round(jaccard(bigrams(ref), bigrams(hyp)), 4),
        "content_recall": recall([w for w in ref if w not in STOP], hyp),
        "noun_recall": "", "verb_recall": "",
        "pos_method": "nltk" if tagger else "stopwords",
    }
    if tagger and ref:
        tagged = [(w, word_class(t)) for w, t in tagger(ref)]
        row["content_recall"] = recall([w for w, c in tagged if c], hyp)
        row["noun_recall"] = recall([w for w, c in tagged if c == "noun"], hyp)
        row["verb_recall"] = recall([w for w, c in tagged if c == "verb"], hyp)

    names = {"S": "substitution", "D": "deletion", "I": "insertion"}
    edits, position = [], 0
    for op, ref_word, hyp_word in ops:
        if op != "I":
            position += 1
        if op != "=":
            edits.append({"file": key, "ref_position": position, "op": names[op],
                          "ref_word": ref_word, "whisper_word": hyp_word})
    return row, edits


def summarize(rows):
    out = []
    for m in METRICS:
        v = [r[m] for r in rows if r[m] != ""]
        if v:
            out.append({"metric": m, "n": len(v), "mean": round(statistics.mean(v), 4),
                        "median": round(statistics.median(v), 4), "min": round(min(v), 4), "max": round(max(v), 4)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default=str(config.REF_DIR))
    ap.add_argument("--hyp", default=str(config.HYP_DIR))
    ap.add_argument("--out-dir", default=str(config.EVAL_DIR))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    pairs = load_pairs(a.ref, a.hyp, a.limit)
    if not pairs:
        raise SystemExit("No recordings have both a human and a Whisper transcript yet.")
    tagger = get_tagger()
    if not tagger:
        print("NLTK tagger not found: content words use a stop-word list and noun/verb recall is left blank.")

    rows, edits = [], []
    for k, (ref_path, hyp_path) in pairs.items():
        row, e = evaluate_pair(k, read_text(ref_path), read_text(hyp_path), tagger)
        rows.append(row)
        edits += e

    write_csv(f"{a.out_dir}/transcript_metrics.csv", rows)
    write_csv(f"{a.out_dir}/transcript_edits.csv", edits, ["file", "ref_position", "op", "ref_word", "whisper_word"])
    summary = summarize(rows)
    write_csv(f"{a.out_dir}/transcript_metrics_summary.csv", summary)

    print(f"Compared {len(rows)} recordings. Means:")
    for s in summary:
        print(f"  {s['metric']:<16}{s['mean']:.3f}")


if __name__ == "__main__":
    main()
