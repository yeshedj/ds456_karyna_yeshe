#!/usr/bin/env python3
"""Stage 4: main concept analysis (MSSG rubric) of transcripts and summaries.

GPT codes each text against the 34 Cinderella main concepts (AC / AI / IC / II / AB, Dutta et al. 2025,
Table 4).  The main concept composite is (3 x AC) + (2 x AI) + (2 x IC) + (1 x II), maximum 102.
Texts coded ("sources"):
    human            human reference transcript
    whisper          Whisper transcript
    summary_human    GPT summary written from the human transcript
    summary_whisper  GPT summary written from the Whisper transcript
Every evidence quote is checked against the source text (evidence_verified).

The transcript results go to concept_coverage.csv (below).  The summary rows are used by summary_eval.py.

Human adjudication: fill human_code in gpt/mssg_concepts.csv.  A filled cell overrides GPT everywhere;
then run  python concept_rubric.py --report-only

Outputs (gpt/)
  mssg_concepts.csv     one row per text x concept (the audit trail; edit this file to adjudicate)
  concept_coverage.csv  per recording, human vs Whisper transcript: composite scores, concept recall, lost/gained
"""
import argparse
import sys

import config
import prompts
import rubric_data as rd
from common import (add_gpt_args, ask_json, get_client, index_dir, normalize, numbered, PRIVACY_NOTE,
                    read_csv, read_text, run_parallel, write_csv)

DETAIL_FIELDS = ["file", "source", "concept_id", "concept", "code", "mc_points", "evidence",
                 "evidence_verified", "line", "confidence", "note", "human_code"]
SOURCES = ["human", "whisper", "summary_human", "summary_whisper"]
MAX_SCORE = 3 * len(rd.MSSG_CONCEPTS)


def prompt():
    concepts = "\n".join(f"MC{i:02d}: {c}" for i, c in enumerate(rd.MSSG_CONCEPTS, 1))
    return prompts.MSSG_PROMPT + "\n\nThe 34 main concepts:\n" + concepts


def prep(text):
    """Number lines; if the text is one blob (Whisper, summaries) number sentences instead."""
    return numbered(text, sentences=len([l for l in text.splitlines() if l.strip()]) <= 2)


def to_int(v, allowed=None):
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return v if allowed is None or v in allowed else None


def verified(evidence, text):
    """True/False: does this quotation really occur in the text? '' if there is no quotation."""
    if not evidence:
        return ""
    ev = " ".join(normalize(evidence, "strict"))
    return ev in " ".join(normalize(text, "strict")) if ev else ""


def build_rows(file, source, data, text):
    got = {to_int(x.get("id")): x for x in data.get("concepts", []) if isinstance(x, dict)}
    rows = []
    for i, concept in enumerate(rd.MSSG_CONCEPTS, 1):
        x = got.get(i, {})
        code = str(x.get("code", "AB")).strip().upper()
        code = code if code in rd.MSSG_CODES else "AB"
        ev = x.get("evidence", "") or ""
        rows.append({"file": file, "source": source, "concept_id": f"MC{i:02d}", "concept": concept,
                     "code": code, "mc_points": rd.MSSG_CODES[code], "evidence": ev,
                     "evidence_verified": verified(ev, text) if code != "AB" else "",
                     "line": x.get("line") or "", "confidence": x.get("confidence", "LOW"),
                     "note": x.get("note", ""), "human_code": ""})
    return rows


# ---------------------------------------------------------------------------
# Scores (always computed from the CSV, so human adjudication is picked up)
# ---------------------------------------------------------------------------


def eff(r, field):
    """The human's value if they filled it in, otherwise GPT's."""
    h = r.get("human_" + field, "")
    return h if h not in ("", None) else r.get(field, "")


def composite(items):
    return sum(rd.MSSG_CODES.get(eff(x, "code"), 0) for x in items)


def group_rows(rows):
    g = {}
    for r in rows:
        g.setdefault((r["file"], r["source"]), []).append(r)
    return g


def present(items):
    return {x["concept_id"] for x in items if eff(x, "code") != "AB"}


def n_code(items, code):
    return sum(eff(x, "code") == code for x in items)


def pct(a, b):
    return round(a / b, 4) if b else ""


def concept_coverage(g):
    out = []
    for f in sorted({k[0] for k in g}):
        h, w = g.get((f, "human")), g.get((f, "whisper"))
        if not (h and w):
            continue
        hp, wp, ch, cw = present(h), present(w), composite(h), composite(w)
        out.append({"file": f,
                    "mc_score_human": ch, "mc_score_whisper": cw, "mc_score_diff": cw - ch,
                    "mc_percent_human": round(ch / MAX_SCORE, 4), "mc_percent_whisper": round(cw / MAX_SCORE, 4),
                    "n_ac_human": n_code(h, "AC"), "n_ac_whisper": n_code(w, "AC"),
                    "concepts_present_human": len(hp), "concepts_present_whisper": len(wp),
                    "concept_recall": pct(len(hp & wp), len(hp)),     # human concepts that Whisper kept
                    "lost_in_whisper": ";".join(sorted(hp - wp)),
                    "gained_in_whisper": ";".join(sorted(wp - hp))})
    return out


def report(gpt_dir):
    rows = read_csv(f"{gpt_dir}/mssg_concepts.csv")
    if not rows:
        return print("No concept annotations yet.")
    cov = concept_coverage(group_rows(rows))
    if cov:
        write_csv(f"{gpt_dir}/concept_coverage.csv", cov)
        print(f"\n{'file':<22}{'MC human':>9}{'MC whisper':>11}{'diff':>6}{'recall':>8}   (max {MAX_SCORE})")
        for r in cov:
            print(f"{r['file']:<22}{r['mc_score_human']:>9}{r['mc_score_whisper']:>11}"
                  f"{r['mc_score_diff']:>6}{(r['concept_recall'] or 0):>8.0%}")
        print(f"\nSaved concept_coverage.csv in {gpt_dir}/")
    bad = sum(x.get("evidence_verified") in (False, "False") for x in rows)
    if bad:
        print(f"WARNING: {bad} evidence quotes were not found in their source text; see "
              f"evidence_verified=False rows in mssg_concepts.csv.")
    print("These scores are AI first-pass annotations: adjudicate before using them in analysis.")


# ---------------------------------------------------------------------------


def collect_texts(a, wanted):
    texts = {}                                  # (file, source) -> text
    refs, hyps = index_dir(a.ref), index_dir(a.hyp)
    keys = sorted(set(refs) | set(hyps))
    if a.limit:
        keys = keys[:a.limit]
    for k in keys:
        if "human" in wanted and k in refs:
            texts[(k, "human")] = read_text(refs[k])
        if "whisper" in wanted and k in hyps:
            texts[(k, "whisper")] = read_text(hyps[k])
    for s in read_csv(f"{a.gpt_dir}/summaries.csv"):
        src = "summary_" + s["source"]
        if src in wanted and (not a.limit or s["file"] in keys):
            texts[(s["file"], src)] = s["summary"]
    return texts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_gpt_args(ap)
    ap.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    ap.add_argument("--report-only", action="store_true", help="recompute scores, no API calls")
    a = ap.parse_args()
    detail_path = f"{a.gpt_dir}/mssg_concepts.csv"

    if a.report_only:
        return report(a.gpt_dir)
    texts = collect_texts(a, set(a.sources))
    if not texts:
        sys.exit("No texts found to code (run the cleaning / transcription / summarize stages first).")
    if a.dry_run:
        (f, s), t = next(iter(texts.items()))
        print(f"--- DRY RUN: would code {len(texts)} texts. First ({f}, {s}):\n")
        return print(prompt() + "\n\nTEXT:\n" + prep(t))

    print(PRIVACY_NOTE)
    old = read_csv(detail_path)
    if a.overwrite and any(r.get("human_code") for r in old):
        sys.exit("Refusing --overwrite: mssg_concepts.csv contains your human adjudication. "
                 "Move or rename the file first if you really want to start over.")
    client = get_client()
    rows = [] if a.overwrite else old
    done = {(r["file"], r["source"]) for r in rows}
    todo = [(f"{f} ({s})", f, s, t) for (f, s), t in texts.items() if (f, s) not in done]
    instructions = prompt()

    def work(item):
        return ask_json(client, a.model, instructions, "TEXT WITH LINE NUMBERS:\n" + prep(item[3]), a.temperature)

    def handle(item, data):
        _, f, s, t = item
        rows.extend(build_rows(f, s, data, t))

    run_parallel(todo, work, handle, lambda: write_csv(detail_path, rows, DETAIL_FIELDS), "concepts", a.workers)
    report(a.gpt_dir)


if __name__ == "__main__":
    main()
