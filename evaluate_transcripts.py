#!/usr/bin/env python3
"""Stage 2: compare Whisper transcripts with the human reference transcripts.

Every metric is computed on LENIENT-normalized text (see common.normalize), and WER is also reported on
STRICT text so you can see how much of the "error" is only formatting (hyphens and compound spellings,
fillers, repeats, punctuation).  Pick the metrics that suit each question; they measure different things.

  wer_strict / wer_lenient   word error rate = (S + D + I) / reference words
  subs, dels, ins            edit counts behind wer_lenient (many dels = Whisper drops words)
  cer_lenient                character error rate (forgives near-misses like "stepsister"/"step sister")
  lcs_precision/recall/f1    longest common subsequence (= ROUGE-L): order-aware overlap
  jaccard_words              overlap of vocabularies, ignoring order and frequency
  jaccard_bigrams            overlap of word pairs (a rough local-order check)
  content_recall             share of the reference's content words that Whisper also produced
  noun_recall, verb_recall   same, by part of speech (needs NLTK; blank otherwise)
  length_ratio               Whisper words / reference words (<1 = Whisper dropped words)

Outputs (evaluation/)
  transcript_metrics.csv           one row per recording
  transcript_metrics_summary.csv   mean / median / min / max (and per group if groups.csv exists)
  transcript_edits.csv             every substitution / deletion / insertion, for manual review

POS tagging is optional:  pip install nltk  then, once,
  python -c "import nltk; [nltk.download(x) for x in ('averaged_perceptron_tagger_eng','averaged_perceptron_tagger')]"
Without it, content words are defined by a stop-word list and noun/verb recall is left blank.
"""
import argparse
import statistics
from collections import Counter

import config
from common import (align, jaccard, lcs_scores, load_groups, load_pairs, normalize, read_text, write_csv)

STOP = set("""a an the and or but if so then than that this these those of in on at to for from by with
as is are was were be been being am do does did have has had i you he she it we they me him her us them
my your his its our their not no yes oh well just very too also there here what who whom which when where
why how all any each some can could would should will shall may might must up out about into over again""".split())


def harmonize(ref, hyp):
    """Treat compound spelling variants as one word: ref 'step sister' vs hyp 'stepsister' (and the
    reverse). Only merges when the joined form actually occurs in the other text."""
    def merge(a, other):
        vocab, out, i = set(other), [], 0
        while i < len(a):
            if i + 1 < len(a) and a[i] + a[i + 1] in vocab and a[i] not in vocab:
                out.append(a[i] + a[i + 1])
                i += 2
            else:
                out.append(a[i])
                i += 1
        return out
    return merge(ref, hyp), merge(hyp, ref)


def lev(a, b):
    """Edit distance. RapidFuzz (C) when installed, else the two-row Python version below."""
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:
        pass
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def get_tagger():
    try:
        import nltk
        nltk.pos_tag(["test"])           # raises LookupError if the tagger data is missing
        return nltk.pos_tag
    except Exception:
        return None


def class_of(penn):
    return {"N": "noun", "V": "verb", "J": "adj", "R": "adv"}.get(penn[:1])


def multiset_recall(ref_tokens, hyp_tokens):
    if not ref_tokens:
        return ""
    return round(sum((Counter(ref_tokens) & Counter(hyp_tokens)).values()) / len(ref_tokens), 4)


def bigrams(t):
    return list(zip(t, t[1:]))


def evaluate_pair(key, ref_text, hyp_text, tagger):
    rs, hs = normalize(ref_text, "strict"), normalize(hyp_text, "strict")
    rl, hl = harmonize(normalize(ref_text, "lenient"), normalize(hyp_text, "lenient"))
    d_s, _ = align(rs, hs)
    d_l, ops = align(rl, hl)
    p, r, f = lcs_scores(rl, hl)
    cr, ch = " ".join(rl), " ".join(hl)
    row = {
        "file": key, "ref_words": len(rl), "hyp_words": len(hl),
        "length_ratio": round(len(hl) / len(rl), 3) if rl else "",
        "wer_strict": round(d_s / len(rs), 4) if rs else "",
        "wer_lenient": round(d_l / len(rl), 4) if rl else "",
        "subs": sum(o == "S" for o, _, _ in ops), "dels": sum(o == "D" for o, _, _ in ops),
        "ins": sum(o == "I" for o, _, _ in ops),
        "cer_lenient": round(lev(cr, ch) / len(cr), 4) if cr else "",
        "lcs_precision": round(p, 4), "lcs_recall": round(r, 4), "lcs_f1": round(f, 4),
        "jaccard_words": round(jaccard(rl, hl), 4),
        "jaccard_bigrams": round(jaccard(bigrams(rl), bigrams(hl)), 4),
        "content_recall": multiset_recall([w for w in rl if w not in STOP], hl),
        "noun_recall": "", "verb_recall": "",
        "pos_method": "nltk" if tagger else "stopwords",
    }
    if tagger and rl:
        tagged = [(w, class_of(t)) for w, t in tagger(rl)]
        row["content_recall"] = multiset_recall([w for w, c in tagged if c], hl)
        row["noun_recall"] = multiset_recall([w for w, c in tagged if c == "noun"], hl)
        row["verb_recall"] = multiset_recall([w for w, c in tagged if c == "verb"], hl)
    edits, pos = [], 0
    for op, rw, hw in ops:
        if op != "I":
            pos += 1
        if op != "=":
            edits.append({"file": key, "ref_position": pos,
                          "op": {"S": "substitution", "D": "deletion", "I": "insertion"}[op],
                          "ref_word": rw, "whisper_word": hw})
    return row, edits


METRICS = ["wer_strict", "wer_lenient", "cer_lenient", "lcs_precision", "lcs_recall", "lcs_f1",
           "jaccard_words", "jaccard_bigrams", "content_recall", "noun_recall", "verb_recall", "length_ratio"]


def summarize(rows, groups):
    def stats(label, subset):
        out = []
        for m in METRICS:
            v = [r[m] for r in subset if r[m] != ""]
            if v:
                out.append({"group": label, "metric": m, "n": len(v), "mean": round(statistics.mean(v), 4),
                            "median": round(statistics.median(v), 4), "min": round(min(v), 4),
                            "max": round(max(v), 4)})
        return out
    res = stats("all", rows)
    for g in sorted(set(groups.values())):
        res += stats(g, [r for r in rows if groups.get(r["file"]) == g])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default=str(config.REF_DIR))
    ap.add_argument("--hyp", default=str(config.HYP_DIR))
    ap.add_argument("--out-dir", default=str(config.EVAL_DIR))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    pairs = load_pairs(a.ref, a.hyp, a.limit)
    if not pairs:
        raise SystemExit("No matching human/Whisper transcript pairs found.")
    tagger = get_tagger()
    if not tagger:
        print("NLTK POS tagger not available: content words use a stop-word list; noun/verb recall left blank.")
    try:
        import rapidfuzz  # noqa: F401
    except ImportError:
        print("Note: RapidFuzz is not installed, so this is slow. Speed it up with:  python -m pip install rapidfuzz")
    print(f"Comparing {len(pairs)} transcript pairs...", flush=True)
    rows, edits = [], []
    for n, (k, (rp, hp)) in enumerate(pairs.items(), 1):
        r, e = evaluate_pair(k, read_text(rp), read_text(hp), tagger)
        rows.append(r)
        edits += e
        if n % 50 == 0 or n == len(pairs):
            print(f"  {n}/{len(pairs)} done", flush=True)
    out = a.out_dir
    write_csv(f"{out}/transcript_metrics.csv", rows)
    write_csv(f"{out}/transcript_edits.csv", edits, ["file", "ref_position", "op", "ref_word", "whisper_word"])
    write_csv(f"{out}/transcript_metrics_summary.csv", summarize(rows, load_groups()))

    print(f"\n{'file':<24}{'WER strict':>11}{'WER lenient':>12}{'LCS F1':>8}{'Jaccard':>9}{'content':>9}")
    for r in rows:
        print(f"{r['file']:<24}{r['wer_strict']:>11.1%}{r['wer_lenient']:>12.1%}{r['lcs_f1']:>8.1%}"
              f"{r['jaccard_words']:>9.1%}{(r['content_recall'] or 0):>9.1%}")
    print(f"\nSaved transcript_metrics.csv, transcript_metrics_summary.csv, transcript_edits.csv in {out}/")


if __name__ == "__main__":
    main()
