#!/usr/bin/env python3
"""Stage 2: word error rate, Whisper transcript vs human transcript.

  wer_strict    lowercase + punctuation removed only
  wer_lenient   also ignores differences that are usually NOT real errors: filler words (um, uh),
                immediate repeats ("the the"), hyphen / compound spellings ("step-sister",
                "step sister", "stepsister"), and CHAT markup
  subs, dels, ins   the edit counts behind wer_lenient (lots of dels = Whisper is dropping words)

WER = (substitutions + deletions + insertions) / words in the human transcript.
The gap between strict and lenient shows how much "error" is only formatting.

Outputs (evaluation/)
  transcript_metrics.csv   one row per recording
  transcript_edits.csv     every substitution / deletion / insertion, to judge by eye which are real
"""
import argparse

import Other.config as config
from Other.common import align, load_pairs, normalize, read_text, write_csv


def harmonize(ref, hyp):
    """Treat compound variants as one word: ref 'step sister' vs hyp 'stepsister' (and the reverse).
    Only merges when the joined form actually occurs in the other text."""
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


def evaluate_pair(key, ref_text, hyp_text):
    rs, hs = normalize(ref_text, "strict"), normalize(hyp_text, "strict")
    rl, hl = harmonize(normalize(ref_text, "lenient"), normalize(hyp_text, "lenient"))
    d_s, _ = align(rs, hs)
    d_l, ops = align(rl, hl)
    row = {"file": key, "ref_words": len(rl), "hyp_words": len(hl),
           "wer_strict": round(d_s / len(rs), 4) if rs else "",
           "wer_lenient": round(d_l / len(rl), 4) if rl else "",
           "subs": sum(o == "S" for o, _, _ in ops), "dels": sum(o == "D" for o, _, _ in ops),
           "ins": sum(o == "I" for o, _, _ in ops)}
    edits, pos = [], 0
    for op, rw, hw in ops:
        if op != "I":
            pos += 1
        if op != "=":
            edits.append({"file": key, "ref_position": pos,
                          "op": {"S": "substitution", "D": "deletion", "I": "insertion"}[op],
                          "ref_word": rw, "whisper_word": hw})
    return row, edits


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
    rows, edits = [], []
    for k, (rp, hp) in pairs.items():
        r, e = evaluate_pair(k, read_text(rp), read_text(hp))
        rows.append(r)
        edits += e
    write_csv(f"{a.out_dir}/transcript_metrics.csv", rows)
    write_csv(f"{a.out_dir}/transcript_edits.csv", edits,
              ["file", "ref_position", "op", "ref_word", "whisper_word"])
    print(f"\n{'file':<24}{'WER strict':>11}{'WER lenient':>12}{'subs':>6}{'dels':>6}{'ins':>6}")
    for r in rows:
        print(f"{r['file']:<24}{r['wer_strict']:>11.1%}{r['wer_lenient']:>12.1%}"
              f"{r['subs']:>6}{r['dels']:>6}{r['ins']:>6}")
    print(f"\nSaved transcript_metrics.csv and transcript_edits.csv in {a.out_dir}/")


if __name__ == "__main__":
    main()
