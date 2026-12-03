#!/usr/bin/env python3
"""Stage 4: main-concept coding (MSSG rubric) of transcripts and summaries, and the comparisons built on it.

GPT codes each text against the 34 Cinderella main concepts (AC / AI / IC / II / AB, Dutta et al. 2025,
Table 4) and gives a 0-3 sequencing score per concept.  Texts coded ("sources"):
    human            human reference transcript
    whisper          Whisper transcript
    summary_human    GPT summary written from the human transcript
    summary_whisper  GPT summary written from the Whisper transcript
Every evidence quote is checked against the source text (evidence_verified).

Human adjudication: fill human_code / human_sequence_score in gpt/mssg_concepts.csv. A filled cell
overrides GPT in every total and comparison; then run  python concept_rubric.py --report-only

Outputs (gpt/)
  mssg_concepts.csv      one row per text x concept (audit trail; edit this file to adjudicate)
  mssg_totals.csv        main concept composite, AC / AB counts, sequencing, per text
  mssg_comparison.csv    Whisper vs human transcript: does Whisper keep the story concepts?
  summary_fidelity.csv   summary vs its own transcript: concepts kept, concepts invented
"""
import argparse
import sys

import Other.config as config
import rubric_data as rd
from Other.common import (add_gpt_args, ask_json, get_client, index_dir, normalize, numbered, PRIVACY_NOTE,
                    read_csv, read_text, write_csv)

DETAIL_FIELDS = ["file", "source", "concept_id", "concept", "code", "mc_points", "evidence",
                 "evidence_verified", "line", "sequence_score", "confidence", "note",
                 "human_code", "human_sequence_score"]
TOTAL_FIELDS = ["file", "source", "mc_composite", "mc_percent_of_max", "n_accurate_complete",
                "n_absent", "sequencing", "n_unverified_evidence", "annotation_status"]
SOURCES = ["human", "whisper", "summary_human", "summary_whisper"]


def prompt():
    concepts = "\n".join(f"MC{i:02d}: {c}" for i, c in enumerate(rd.MSSG_CONCEPTS, 1))
    return rd.MSSG_PROMPT + "\n\nThe 34 main concepts:\n" + concepts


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
        seq = 0 if code == "AB" else (to_int(x.get("sequence_score"), {0, 1, 2, 3}) or 0)
        ev = x.get("evidence", "") or ""
        rows.append({"file": file, "source": source, "concept_id": f"MC{i:02d}", "concept": concept,
                     "code": code, "mc_points": rd.MSSG_CODES[code], "evidence": ev,
                     "evidence_verified": verified(ev, text) if code != "AB" else "",
                     "line": x.get("line") or "", "sequence_score": seq,
                     "confidence": x.get("confidence", "LOW"), "note": x.get("note", ""),
                     "human_code": "", "human_sequence_score": ""})
    return rows


# ---------------------------------------------------------------------------
# Totals and comparisons (always computed from the CSV, so adjudication is picked up)
# ---------------------------------------------------------------------------


def eff(r, field):
    h = r.get("human_" + field, "")
    return h if h not in ("", None) else r.get(field, "")


def totals(items):
    codes = [eff(x, "code") for x in items]
    mc = sum(rd.MSSG_CODES.get(c, 0) for c in codes)
    return {"mc_composite": mc, "mc_percent_of_max": round(mc / (3 * len(rd.MSSG_CONCEPTS)), 4),
            "n_accurate_complete": codes.count("AC"), "n_absent": codes.count("AB"),
            "sequencing": sum(to_int(eff(x, "sequence_score")) or 0 for x in items),
            "n_unverified_evidence": sum(x.get("evidence_verified") in (False, "False") for x in items)}


def group_rows(rows):
    g = {}
    for r in rows:
        g.setdefault((r["file"], r["source"]), []).append(r)
    return g


def present(items):
    return {x["concept_id"] for x in items if eff(x, "code") != "AB"}


def pct(a, b):
    return round(a / b, 4) if b else ""


def compare_transcripts(g):
    out = []
    for f in sorted({k[0] for k in g}):
        h, w = g.get((f, "human")), g.get((f, "whisper"))
        if not (h and w):
            continue
        hp, wp, th, tw = present(h), present(w), totals(h), totals(w)
        out.append({"file": f,
                    "mc_composite_human": th["mc_composite"], "mc_composite_whisper": tw["mc_composite"],
                    "mc_composite_diff": tw["mc_composite"] - th["mc_composite"],
                    "sequencing_human": th["sequencing"], "sequencing_whisper": tw["sequencing"],
                    "concepts_present_human": len(hp), "concepts_present_whisper": len(wp),
                    "concept_recall": pct(len(hp & wp), len(hp)),     # human concepts that Whisper kept
                    "lost_in_whisper": ";".join(sorted(hp - wp)),
                    "gained_in_whisper": ";".join(sorted(wp - hp))})
    return out


def summary_fidelity(g):
    out = []
    for f, src in sorted(g):
        if not src.startswith("summary_"):
            continue
        s, t = g[(f, src)], g.get((f, src.replace("summary_", "")))
        if not t:
            continue
        sp, tp = present(s), present(t)
        out.append({"file": f, "summary_source": src,
                    "concepts_in_transcript": len(tp), "concepts_in_summary": len(sp),
                    "concept_recall": pct(len(sp & tp), len(tp)),     # kept from the transcript
                    "invented_concepts": len(sp - tp),                # in summary, absent from transcript
                    "invented_ids": ";".join(sorted(sp - tp))})
    return out


def report(gpt_dir):
    rows = read_csv(f"{gpt_dir}/mssg_concepts.csv")
    if not rows:
        return print("No concept annotations yet.")
    g = group_rows(rows)
    tot = [{"file": f, "source": s, **totals(items),
            "annotation_status": "ADJUDICATED" if any(x.get("human_code") for x in items)
            else "AI_FIRST_PASS_REQUIRES_HUMAN_REVIEW"} for (f, s), items in sorted(g.items())]
    write_csv(f"{gpt_dir}/mssg_totals.csv", tot, TOTAL_FIELDS)
    comp, fid = compare_transcripts(g), summary_fidelity(g)
    if comp:
        write_csv(f"{gpt_dir}/mssg_comparison.csv", comp)
        print(f"\n{'file':<22}{'MC human':>9}{'MC whisper':>11}{'recall':>8}")
        for r in comp:
            print(f"{r['file']:<22}{r['mc_composite_human']:>9}{r['mc_composite_whisper']:>11}"
                  f"{(r['concept_recall'] or 0):>8.0%}")
    if fid:
        write_csv(f"{gpt_dir}/summary_fidelity.csv", fid)
    bad = sum(t["n_unverified_evidence"] for t in tot)
    print(f"\nSaved mssg_totals.csv" + (", mssg_comparison.csv" if comp else "") +
          (", summary_fidelity.csv" if fid else "") + f" in {gpt_dir}/")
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
    ap.add_argument("--report-only", action="store_true", help="recompute totals/comparisons, no API calls")
    a = ap.parse_args()
    detail_path = f"{a.gpt_dir}/mssg_concepts.csv"

    if a.report_only:
        return report(a.gpt_dir)
    texts = collect_texts(a, set(a.sources))
    if not texts:
        sys.exit("No texts found to code (run the transcription / summarize stages first).")
    if a.dry_run:
        (f, s), t = next(iter(texts.items()))
        print(f"--- DRY RUN: would code {len(texts)} texts. First ({f}, {s}):\n")
        return print(prompt() + "\n\nTEXT:\n" + prep(t))

    old = read_csv(detail_path)
    if a.overwrite and any(r.get("human_code") or r.get("human_sequence_score") for r in old):
        sys.exit("Refusing --overwrite: mssg_concepts.csv contains your human adjudication. "
                 "Move or rename the file first if you really want to start over.")
    print(PRIVACY_NOTE)
    client = get_client()
    rows = [] if a.overwrite else old
    done = {(r["file"], r["source"]) for r in rows}
    todo = [(k, t) for k, t in texts.items() if k not in done]
    for n, ((f, s), t) in enumerate(todo, 1):
        print(f"[{n}/{len(todo)}] concepts {f} ({s})")
        data = ask_json(client, a.model, prompt(), "TEXT WITH LINE NUMBERS:\n" + prep(t), a.temperature)
        rows += build_rows(f, s, data, t)
        write_csv(detail_path, rows, DETAIL_FIELDS)          # save after every call
    report(a.gpt_dir)


if __name__ == "__main__":
    main()
