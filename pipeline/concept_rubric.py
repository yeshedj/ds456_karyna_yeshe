"""Main concept analysis: GPT codes each text against the 34 Cinderella main concepts.

Each concept gets a code (AC, AI, IC, II or AB; see rubric_data.py) with a quote as
evidence, and the quote is checked against the text in code (evidence_verified).
Four kinds of text are coded for every recording:
    human, whisper                    the two transcripts
    summary_human, summary_whisper    the GPT summaries of each (from summarize.py)

Outputs in output/gpt/:
  mssg_concepts.csv     one row per text and concept. To correct GPT, fill in
                        human_code and run  python concept_rubric.py --report-only
  concept_coverage.csv  one row per recording comparing the human and Whisper
                        transcripts: composite scores, concept recall (share of the
                        human transcript's concepts still in Whisper's), lost/gained concepts
"""

import argparse
import sys

import prompts
import rubric_data as rd
from common import (PRIVACY_NOTE, add_gpt_args, ask_json, get_client, index_dir, normalize, numbered,
                    read_csv, read_text, run_parallel, write_csv)

DETAIL_FIELDS = ["file", "source", "concept_id", "concept", "code", "mc_points", "evidence",
                 "evidence_verified", "line", "confidence", "note", "human_code"]
SOURCES = ["human", "whisper", "summary_human", "summary_whisper"]
MAX_SCORE = 3 * len(rd.MSSG_CONCEPTS)


def instructions():
    concepts = "\n".join(f"MC{i:02d}: {c}" for i, c in enumerate(rd.MSSG_CONCEPTS, 1))
    return prompts.MSSG_PROMPT + "\n\nThe 34 main concepts:\n" + concepts


def with_line_numbers(text):
    """Number the lines; Whisper output and summaries are one paragraph, so number sentences."""
    one_block = len([l for l in text.splitlines() if l.strip()]) <= 2
    return numbered(text, sentences=one_block)


def to_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def verified(quote, text):
    """Whether a quoted piece of evidence really appears in the text ('' if no quote)."""
    if not quote:
        return ""
    q = " ".join(normalize(quote, "strict"))
    return q in " ".join(normalize(text, "strict")) if q else ""


def build_rows(file, source, reply, text):
    """Turn GPT's JSON reply into 34 rows, one per concept. Missing or invalid codes count as AB."""
    got = {to_int(x.get("id")): x for x in reply.get("concepts", []) if isinstance(x, dict)}
    rows = []
    for i, concept in enumerate(rd.MSSG_CONCEPTS, 1):
        x = got.get(i, {})
        code = str(x.get("code", "AB")).strip().upper()
        code = code if code in rd.MSSG_CODES else "AB"
        evidence = x.get("evidence", "") or ""
        rows.append({"file": file, "source": source, "concept_id": f"MC{i:02d}", "concept": concept,
                     "code": code, "mc_points": rd.MSSG_CODES[code], "evidence": evidence,
                     "evidence_verified": verified(evidence, text) if code != "AB" else "",
                     "line": x.get("line") or "", "confidence": x.get("confidence", "LOW"),
                     "note": x.get("note", ""), "human_code": ""})
    return rows


# ---- scoring (always recomputed from the CSV so hand corrections are used) ----

def final(row, field):
    """The hand-entered value if there is one, otherwise GPT's."""
    h = row.get("human_" + field, "")
    return h if h not in ("", None) else row.get(field, "")


def composite(rows):
    return sum(rd.MSSG_CODES.get(final(r, "code"), 0) for r in rows)


def group_rows(rows):
    """{(file, source): [its 34 concept rows]}"""
    groups = {}
    for r in rows:
        groups.setdefault((r["file"], r["source"]), []).append(r)
    return groups


def present(rows):
    """Concept ids that were produced at all (anything but AB)."""
    return {r["concept_id"] for r in rows if final(r, "code") != "AB"}


def count_code(rows, code):
    return sum(final(r, "code") == code for r in rows)


def rate(a, b):
    return round(a / b, 4) if b else ""


def concept_coverage(groups):
    out = []
    for f in sorted({k[0] for k in groups}):
        h, w = groups.get((f, "human")), groups.get((f, "whisper"))
        if not (h and w):
            continue
        hp, wp, sh, sw = present(h), present(w), composite(h), composite(w)
        out.append({"file": f,
                    "mc_score_human": sh, "mc_score_whisper": sw, "mc_score_diff": sw - sh,
                    "mc_percent_human": round(sh / MAX_SCORE, 4), "mc_percent_whisper": round(sw / MAX_SCORE, 4),
                    "n_ac_human": count_code(h, "AC"), "n_ac_whisper": count_code(w, "AC"),
                    "concepts_present_human": len(hp), "concepts_present_whisper": len(wp),
                    "concept_recall": rate(len(hp & wp), len(hp)),
                    "lost_in_whisper": ";".join(sorted(hp - wp)),
                    "gained_in_whisper": ";".join(sorted(wp - hp))})
    return out


def report(gpt_dir):
    rows = read_csv(f"{gpt_dir}/mssg_concepts.csv")
    if not rows:
        return print("No concept codes yet.")
    coverage = concept_coverage(group_rows(rows))
    if coverage:
        write_csv(f"{gpt_dir}/concept_coverage.csv", coverage)
        recalls = [r["concept_recall"] for r in coverage if r["concept_recall"] != ""]
        print(f"concept_coverage.csv: {len(coverage)} recordings, mean concept recall "
              f"{sum(recalls) / len(recalls):.2f}" if recalls else "")
    unverified = sum(r.get("evidence_verified") in (False, "False") for r in rows)
    if unverified:
        print(f"{unverified} evidence quotes weren't found in their text (evidence_verified = False).")


def collect_texts(a, wanted):
    """{(file, source): text} for every text that should be coded."""
    texts = {}
    refs, hyps = index_dir(a.ref), index_dir(a.hyp)
    keys = sorted(set(refs) | set(hyps))
    keys = keys[:a.limit] if a.limit else keys
    for k in keys:
        if "human" in wanted and k in refs:
            texts[(k, "human")] = read_text(refs[k])
        if "whisper" in wanted and k in hyps:
            texts[(k, "whisper")] = read_text(hyps[k])
    for s in read_csv(f"{a.gpt_dir}/summaries.csv"):
        source = "summary_" + s["source"]
        if source in wanted and s["file"] in keys:
            texts[(s["file"], source)] = s["summary"]
    return texts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_gpt_args(ap)
    ap.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    ap.add_argument("--report-only", action="store_true", help="recompute the scores without calling GPT")
    a = ap.parse_args()
    detail_path = f"{a.gpt_dir}/mssg_concepts.csv"

    if a.report_only:
        return report(a.gpt_dir)
    texts = collect_texts(a, set(a.sources))
    if not texts:
        sys.exit("Nothing to code yet. Run the earlier stages first.")
    if a.dry_run:
        (f, s), t = next(iter(texts.items()))
        print(f"Dry run: {len(texts)} texts would be coded. First one ({f}, {s}):\n")
        return print(instructions() + "\n\nTEXT:\n" + with_line_numbers(t))

    old = read_csv(detail_path)
    if a.overwrite and any(r.get("human_code") for r in old):
        sys.exit("mssg_concepts.csv has hand-entered codes, so --overwrite would erase them. "
                 "Rename the file first if you really want to start over.")
    print(PRIVACY_NOTE)
    client = get_client()
    rows = [] if a.overwrite else old
    done = {(r["file"], r["source"]) for r in rows}
    todo = [(f"{f} ({s})", f, s, t) for (f, s), t in texts.items() if (f, s) not in done]
    prompt = instructions()

    def work(item):
        return ask_json(client, a.model, prompt, "TEXT WITH LINE NUMBERS:\n" + with_line_numbers(item[3]), a.temperature)

    def handle(item, reply):
        _, f, s, t = item
        rows.extend(build_rows(f, s, reply, t))

    run_parallel(todo, work, handle, lambda: write_csv(detail_path, rows, DETAIL_FIELDS), "concept", a.workers)
    report(a.gpt_dir)


if __name__ == "__main__":
    main()
