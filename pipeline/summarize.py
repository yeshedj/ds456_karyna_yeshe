"""Have GPT write a short summary of every retelling, once from the human transcript
and once from the Whisper transcript.

    python summarize.py --dry-run --limit 1     # print the prompt, send nothing
    python summarize.py                         # -> output/gpt/summaries.csv

The summaries are checked afterwards by concept_rubric.py and summary_eval.py.
"""

import argparse
import sys

import prompts
from common import (PRIVACY_NOTE, add_gpt_args, ask, get_client, index_dir, read_csv, read_text,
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
        sys.exit("No recordings have both a human and a Whisper transcript yet.")
    # one item per (recording, transcript source)
    items = [(k, source, paths[k]) for k in keys for source, paths in (("human", refs), ("whisper", hyps))]

    if a.dry_run:
        k, source, path = items[0]
        print(f"Dry run: {len(items)} transcripts would be summarized. First one ({k}, {source}):\n")
        print(prompts.SUMMARY_PROMPT + "\n\n" + read_text(path))
        return

    print(PRIVACY_NOTE)
    client = get_client()
    out = f"{a.gpt_dir}/summaries.csv"
    rows = [] if a.overwrite else read_csv(out)
    done = {(r["file"], r["source"]) for r in rows}
    todo = []
    for k, source, path in items:
        text = read_text(path)
        if (k, source) not in done and text:
            todo.append((f"{k} ({source})", k, source, text))

    def work(item):
        return ask(client, a.model, prompts.SUMMARY_PROMPT, item[3], a.temperature)

    def handle(item, summary):
        _, k, source, text = item
        rows.append({"file": k, "source": source, "transcript_words": len(text.split()),
                     "model": a.model, "summary": summary})

    run_parallel(todo, work, handle, lambda: write_csv(out, rows, FIELDS), "summary", a.workers)
    print(f"{len(rows)} summaries in {out}")


if __name__ == "__main__":
    main()
