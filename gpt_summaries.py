#!/usr/bin/env python3
"""Stage 3: GPT summaries of the retellings (one from the human transcript, one from the Whisper transcript).

    python gpt_summaries.py --limit 2 --dry-run     # show the prompt, send nothing
    python gpt_summaries.py                         # -> gpt/summaries.csv

How the summaries are evaluated: concept_rubric.py codes each summary with the same 34-concept rubric
and compares it with its own transcript (summary_fidelity.csv): which concepts the summary kept, and which
it INVENTED (present in the summary, absent from the transcript). Whisper-based vs human-based summaries
are then compared through that same rubric.
"""
import argparse
import sys

import rubric_data as rd
from common import (add_gpt_args, ask, get_client, index_dir, PRIVACY_NOTE, read_csv, read_text,
                    run_parallel, write_csv)

FIELDS = ["file", "source", "transcript_words", "model", "summary"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_gpt_args(ap)
    a = ap.parse_args()

    refs, hyps = index_dir(a.ref), index_dir(a.hyp)
    keys = sorted(set(refs) & set(hyps))
    keys = keys[:a.limit] if a.limit else keys
    if not keys:
        sys.exit("No matching human/Whisper transcript pairs found.")
    items = [(k, src, d[k]) for k in keys for src, d in (("human", refs), ("whisper", hyps))]
    if a.dry_run:
        k, src, p = items[0]
        print(f"--- DRY RUN: would summarize {len(items)} transcripts. First ({k}, {src}):\n")
        return print(rd.SUMMARY_PROMPT + "\n\n[transcript]\n" + read_text(p))

    print(PRIVACY_NOTE)
    client = get_client()
    out = f"{a.gpt_dir}/summaries.csv"
    rows = [] if a.overwrite else read_csv(out)
    done = {(r["file"], r["source"]) for r in rows}
    todo = []
    for k, src, p in items:
        text = read_text(p)
        if (k, src) not in done and text:
            todo.append((f"{k} ({src})", k, src, text))

    def work(item):
        return ask(client, a.model, rd.SUMMARY_PROMPT, item[3], a.temperature)

    def handle(item, summary):
        _, k, src, text = item
        rows.append({"file": k, "source": src, "transcript_words": len(text.split()), "model": a.model,
                     "summary": summary})

    run_parallel(todo, work, handle, lambda: write_csv(out, rows, FIELDS), "summarize", a.workers)
    print(f"Saved {out} ({len(rows)} summaries)")


if __name__ == "__main__":
    main()
