"""Run the whole pipeline, or just some stages, in order.

  stage         script                    what it does                                     needs
  clean         clean_transcripts.py      CHAT transcripts -> plain human transcripts
  trim          trim_audio.py             full recordings -> Cinderella retelling only     ffmpeg
  transcribe    transcribe.py             Whisper transcripts                              openai-whisper
  transcripts   evaluate_transcripts.py   LCS F1, WER, etc. vs. the human transcripts
  summarize     summarize.py              GPT summaries                                    API key
  rubric        concept_rubric.py         main concept codes for transcripts + summaries   API key
  summary_eval  summary_eval.py           faithfulness of the summaries                    API key
  questions     comprehension.py          yes/no/maybe comprehension questions             API key
  report        make_report.py            output/evaluation/REPORT.md

Every stage skips recordings it has already finished, so you can stop and rerun.

  python run_pipeline.py                              # everything
  python run_pipeline.py --stages clean trim          # just these stages
  python run_pipeline.py --dry-run --limit 1          # show the GPT prompts, send nothing
"""

import argparse
import subprocess
import sys

import config

STAGES = ["clean", "trim", "transcribe", "transcripts", "summarize", "rubric", "summary_eval", "questions", "report"]
GPT_STAGES = {"summarize", "rubric", "summary_eval", "questions"}


def commands(a):
    """The command line for each stage, with the shared options passed through."""
    py = sys.executable
    limit = ["--limit", str(a.limit)] if a.limit else []
    overwrite = ["--overwrite"] if a.overwrite else []
    gpt = (["--model", a.model, "--workers", str(a.workers)] + limit + overwrite
           + (["--dry-run"] if a.dry_run else []))
    return {
        "clean": [py, "clean_transcripts.py", str(config.TRANSCRIPTS_DIR), "-o", str(config.REF_DIR)]
                 + ([] if a.overwrite else ["--skip-existing"]),
        "trim": [py, "trim_audio.py"] + limit + overwrite,
        "transcribe": [py, "transcribe.py"] + limit + overwrite,
        "transcripts": [py, "evaluate_transcripts.py"] + limit,
        "summarize": [py, "summarize.py"] + gpt,
        "rubric": [py, "concept_rubric.py"] + gpt,
        "summary_eval": [py, "summary_eval.py"] + gpt,
        "questions": [py, "comprehension.py"] + gpt,
        "report": [py, "make_report.py"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", choices=STAGES, help="default: all of them")
    ap.add_argument("--model", default=config.GPT_MODEL)
    ap.add_argument("--limit", type=int, help="only use the first N recordings")
    ap.add_argument("--workers", type=int, default=8, help="GPT requests at the same time (lower it if you hit rate limits)")
    ap.add_argument("--dry-run", action="store_true", help="GPT stages print their prompt and send nothing")
    ap.add_argument("--overwrite", action="store_true",
                    help="redo finished recordings too (re-cleaning overwrites any hand edits in data/cleaned)")
    a = ap.parse_args()

    stages = a.stages or STAGES
    if a.dry_run:
        stages = [s for s in stages if s in GPT_STAGES]
    cmds = commands(a)
    for s in stages:
        print(f"\n== {s} ==")
        if subprocess.run(cmds[s], cwd=config.ROOT).returncode:
            sys.exit(f"Stage '{s}' failed. Fix the error above and rerun; finished work is kept.")
    print("\nDone. Results are in output/.")


if __name__ == "__main__":
    main()
