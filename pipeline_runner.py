#!/usr/bin/env python3
"""Run the whole pipeline, or any part of it, with one command.

  stage        what it does                                          needs
  clean        raw AphasiaBank transcripts -> cleaned/ human transcripts   transcripts/, transcription_script.py
  trim         whole-session audio -> Cinderella retelling only        audio/, transcripts/, ffmpeg
  transcribe   trimmed audio -> Whisper transcripts                          audio/, openai-whisper (or --backend api)
  transcripts  WER, LCS, Jaccard, POS recall vs human transcripts    cleaned/, whisper_out/
  summarize    GPT summaries of human + Whisper transcripts          OPENAI_API_KEY
  rubric       main concept analysis of transcripts AND summaries    OPENAI_API_KEY (run after summarize)
  summary_eval claim-level faithfulness + coverage + stability of summaries   OPENAI_API_KEY (after rubric)
  questions    yes/no/maybe comprehension questions                  OPENAI_API_KEY (after rubric, for the key)
  report       evaluation/REPORT.md                                  anything above

Examples
  python pipeline_runner.py --dry-run --limit 2          # show what each GPT stage would send
  python pipeline_runner.py --stages transcripts         # no API key needed
  python pipeline_runner.py                              # everything, resumable (done items are skipped)
  python pipeline_runner.py --stages questions report --overwrite
"""
import argparse
import subprocess
import sys
from pathlib import Path

import Other.config as config

PY = sys.executable
STAGES = ["clean", "trim", "transcribe", "transcripts", "summarize", "rubric", "summary_eval", "questions", "report"]


def commands(a):
    gpt = ["--model", a.model, "--gpt-dir", a.gpt_dir, "--ref", a.ref, "--hyp", a.hyp]
    if a.limit:
        gpt += ["--limit", str(a.limit)]
    if a.dry_run:
        gpt += ["--dry-run"]
    if a.overwrite:
        gpt += ["--overwrite"]
    lim = ["--limit", str(a.limit)] if a.limit else []
    return {
        "clean": [PY, "transcription_script.py", a.transcripts, "-o", a.ref],
        "trim": [PY, "trim_audio.py", "--transcripts", a.transcripts],
        "transcribe": [PY, "run_whisper.py", "--out", a.hyp, "--backend", a.backend] + lim,
        "transcripts": [PY, "evaluate_transcripts.py", "--ref", a.ref, "--hyp", a.hyp] + lim,
        "summarize": [PY, "gpt_summaries.py"] + gpt,
        "rubric": [PY, "concept_rubric.py"] + gpt,
        "summary_eval": [PY, "summary_eval.py"] + gpt,
        "questions": [PY, "comprehension.py"] + gpt,
        "report": [PY, "make_report.py", "--gpt-dir", a.gpt_dir],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=None,
                    help="default: every stage except transcribe if whisper_out/ already has files")
    ap.add_argument("--model", default=config.GPT_MODEL)
    ap.add_argument("--backend", choices=["local", "api"], default="local")
    ap.add_argument("--transcripts", default=str(config.TRANSCRIPTS_DIR), help="raw transcripts for the clean stage")
    ap.add_argument("--ref", default=str(config.REF_DIR))
    ap.add_argument("--hyp", default=str(config.HYP_DIR))
    ap.add_argument("--gpt-dir", default=str(config.GPT_DIR))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true", help="GPT stages print their prompt and send nothing")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    stages = a.stages
    if stages is None:
        # Skip clean / trim / transcribe when their output already exists (re-cleaning would overwrite any
        # hand edits to cleaned/). To redo one: python pipeline_runner.py --stages clean
        has = lambda d: Path(d).exists() and any(Path(d).glob("*.txt"))
        skip = set()
        if has(a.ref):
            skip.add("clean")
        cut = getattr(config, "AUDIO_CUT_DIR", config.ROOT / "audio_cinderella")
        if cut.exists() and any(cut.iterdir()):
            skip.add("trim")
        if has(a.hyp):
            skip.add("transcribe")
        stages = [s for s in STAGES if s not in skip]
        if skip:
            print("Skipping (output already exists): " + ", ".join(sorted(skip)))
    if a.dry_run:
        stages = [s for s in stages if s not in ("clean", "trim", "transcribe", "transcripts", "report")] or stages
    cmds = commands(a)
    for s in stages:
        print(f"\n=== {s} " + "=" * (60 - len(s)))
        r = subprocess.run(cmds[s], cwd=config.ROOT)
        if r.returncode:
            sys.exit(f"Stage '{s}' failed (exit {r.returncode}). Fix it and re-run: finished items are skipped.")
    print("\nPipeline finished. Results: evaluation/REPORT.md and the CSVs in evaluation/ and gpt/.")


if __name__ == "__main__":
    main()
