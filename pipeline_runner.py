#!/usr/bin/env python3
"""Run the Cinderella/AphasiaBank capstone pipeline with resume support.

By default, existing cleaned and Whisper transcript files are kept and only
missing outputs are generated. WER/CER evaluation is run only for recording
pairs that do not already appear in the evaluation CSV (or all pairs if the
CSV does not exist). GPT summaries and scores resume from their existing CSVs.

Use --force to rerun cleaning, Whisper, and evaluation for all available files.
Use --gpt-overwrite separately to regenerate GPT summaries and scores.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CHA_EXTENSIONS = {".cha", ".txt", ".pdf"}
MEDIA_EXTENSIONS = {
    ".wav", ".mp3", ".mp4", ".m4a", ".aac", ".flac", ".ogg", ".wma",
    ".mov", ".avi", ".webm", ".mpeg", ".mpg", ".mkv",
}


def run_step(label: str, command: list[str], cwd: Path, dry_run: bool = False) -> None:
    print(f"\n{'=' * 72}\n{label}\n{'=' * 72}")
    print("$ " + subprocess.list2cmdline(command))
    if not dry_run:
        subprocess.run(command, cwd=cwd, check=True)


def require_file(path: Path, description: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"Missing {description}: {path}")
    return path


def input_files(path: Path, extensions: set[str]) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in extensions else []
    return sorted(p for p in path.iterdir()
                  if p.is_file() and p.suffix.lower() in extensions and not p.name.startswith("."))


def expected_output(source: Path, suffix: str) -> str:
    return f"{source.stem}_{suffix}.txt"


def stage_symlinks(files: list[Path], folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for source in files:
        target = folder / source.name
        try:
            target.symlink_to(source.resolve())
        except OSError:
            shutil.copy2(source, target)
    return folder


def csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists():
        return [], []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_dict_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_rows_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Cinderella pipeline; skip completed work by default.")
    parser.add_argument("--cha", required=True, help="A CHAT transcript file or directory of transcripts.")
    parser.add_argument("--media", required=True, help="Directory containing matching audio/video recordings.")
    parser.add_argument("--workdir", default="cinderella_pipeline", help="Pipeline output folder.")
    parser.add_argument("--clean-script", default="transcription_script.py")
    parser.add_argument("--whisper-script", default="whisper_transcribe.py")
    parser.add_argument("--evaluation-script", default="evaluate_wer.py")
    parser.add_argument("--gpt-script", default="gpt_summaries.py")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--speaker", default="PAR")
    parser.add_argument("--gem-pattern", default="cinder")
    parser.add_argument("--exclude-pattern", default="intro")
    parser.add_argument("--whisper-model", default="base")
    parser.add_argument("--per-utterance", action="store_true")
    parser.add_argument("--whole-file", action="store_true")
    parser.add_argument("--one-per-line", action="store_true")
    parser.add_argument("--drop-retracing", action="store_true")
    parser.add_argument("--no-pos", action="store_true")
    parser.add_argument("--with-gpt", action="store_true")
    parser.add_argument("--gpt-model", default=os.environ.get("OPENAI_MODEL"))
    parser.add_argument("--gpt-limit", type=int)
    parser.add_argument("--gpt-overwrite", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="Rerun cleaning, Whisper, and evaluation even when outputs exist.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-clean", action="store_true")
    parser.add_argument("--skip-whisper", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent

    def script_path(value: str, label: str) -> Path:
        p = Path(value).expanduser()
        if not p.is_absolute():
            p = root / p
        return require_file(p, label)

    clean_script = None if args.skip_clean else script_path(args.clean_script, "CHAT-cleaning script")
    whisper_script = None if args.skip_whisper else script_path(args.whisper_script, "Whisper script")
    evaluation_script = None if args.skip_evaluation else script_path(args.evaluation_script, "evaluation script")
    gpt_script = script_path(args.gpt_script, "GPT script") if args.with_gpt else None

    cha_path = Path(args.cha).expanduser().resolve()
    media_path = Path(args.media).expanduser().resolve()
    if not cha_path.exists():
        raise SystemExit(f"Transcript input does not exist: {cha_path}")
    if not media_path.is_dir():
        raise SystemExit(f"Media path must be a directory: {media_path}")

    workdir = Path(args.workdir).expanduser()
    if not workdir.is_absolute():
        workdir = Path.cwd() / workdir
    reference_dir, whisper_dir = workdir / "cleaned", workdir / "whisper_out"
    evaluation_dir, gpt_dir = workdir / "evaluation", workdir / "gpt"
    for folder in (reference_dir, whisper_dir, evaluation_dir):
        folder.mkdir(parents=True, exist_ok=True)
    if args.with_gpt:
        gpt_dir.mkdir(parents=True, exist_ok=True)

    filters = ["--gem-pattern", args.gem_pattern, "--exclude-pattern", args.exclude_pattern]
    cha_files = input_files(cha_path, CHA_EXTENSIONS)
    media_files = input_files(media_path, MEDIA_EXTENSIONS)
    if not cha_files:
        raise SystemExit(f"No .cha, .txt, or .pdf transcript inputs found in {cha_path}")
    if not media_files:
        raise SystemExit(f"No supported audio/video files found in {media_path}")

    # STEP 1: only clean source transcripts whose expected output is missing.
    if not args.skip_clean:
        todo = cha_files if args.force else [p for p in cha_files
                  if not (reference_dir / expected_output(p, "cinderella")).exists()]
        if todo:
            with tempfile.TemporaryDirectory(prefix="capstone_clean_") as td:
                staged = stage_symlinks(todo, Path(td) / "inputs")
                cmd = [args.python, str(clean_script), str(staged), "--outdir", str(reference_dir),
                       "--speaker", args.speaker, *filters]
                if args.one_per_line:
                    cmd.append("--one-per-line")
                if args.drop_retracing:
                    cmd.append("--drop-retracing")
                run_step(f"STEP 1 — Clean CHAT transcripts ({len(todo)} of {len(cha_files)} pending)",
                         cmd, root, args.dry_run)
        else:
            print("\nSTEP 1 — Skipped: all cleaned reference transcripts already exist.")

    # STEP 2: stage only media files whose Whisper transcript is missing.
    if not args.skip_whisper:
        todo_media = media_files if args.force else [p for p in media_files
                      if not (whisper_dir / expected_output(p, "whisper")).exists()]
        if todo_media:
            with tempfile.TemporaryDirectory(prefix="capstone_whisper_") as td:
                staged_media = stage_symlinks(todo_media, Path(td) / "media")
                cmd = [args.python, str(whisper_script), "--cha", str(cha_path),
                       "--media", str(staged_media), "--outdir", str(whisper_dir),
                       "--model", args.whisper_model, *filters]
                if args.per_utterance:
                    cmd.append("--per-utterance")
                if args.whole_file:
                    cmd.append("--whole-file")
                run_step(f"STEP 2 — Whisper transcription ({len(todo_media)} of {len(media_files)} pending)",
                         cmd, root, args.dry_run)
        else:
            print("\nSTEP 2 — Skipped: all Whisper transcripts already exist.")

    # STEP 3: evaluate only pairs not already recorded in transcript_metrics.csv.
    metrics_csv = evaluation_dir / "transcript_metrics.csv"
    errors_csv = evaluation_dir / "word_alignment_errors.csv"
    refs = {p.stem.removesuffix("_cinderella"): p for p in reference_dir.glob("*_cinderella.txt")}
    hyps = {p.stem.removesuffix("_whisper"): p for p in whisper_dir.glob("*_whisper.txt")}
    paired = sorted(set(refs) & set(hyps))
    if not args.skip_evaluation:
        if args.force or not metrics_csv.exists() or not errors_csv.exists():
            pending_keys = paired
        else:
            old_fields, old_metrics = csv_rows(metrics_csv)
            evaluated = {r.get("file", "") for r in old_metrics}
            pending_keys = [k for k in paired if k not in evaluated]
        if pending_keys:
            with tempfile.TemporaryDirectory(prefix="capstone_eval_") as td:
                temp_root = Path(td)
                ref_stage = stage_symlinks([refs[k] for k in pending_keys], temp_root / "ref")
                hyp_stage = stage_symlinks([hyps[k] for k in pending_keys], temp_root / "hyp")
                temp_metrics, temp_errors = temp_root / "metrics.csv", temp_root / "errors.csv"
                cmd = [args.python, str(evaluation_script), "--ref", str(ref_stage),
                       "--hyp", str(hyp_stage), "--csv", str(temp_metrics),
                       "--errors-csv", str(temp_errors), "--show-alignment"]
                if args.no_pos:
                    cmd.append("--no-pos")
                run_step(f"STEP 3 — Evaluate {len(pending_keys)} new recording pair(s)",
                         cmd, root, args.dry_run)
                if not args.dry_run:
                    new_fields, new_metrics = csv_rows(temp_metrics)
                    if args.force:
                        merged_metrics = new_metrics
                        existing_errors = []
                    else:
                        old_fields, old_metrics = csv_rows(metrics_csv)
                        fields = old_fields or new_fields
                        replaced = set(pending_keys)
                        merged_metrics = [r for r in old_metrics if r.get("file") not in replaced] + new_metrics
                        new_fields = fields
                        if errors_csv.exists():
                            with errors_csv.open(newline="", encoding="utf-8") as f:
                                existing_errors = list(csv.reader(f))
                            if existing_errors:
                                existing_errors = [existing_errors[0]] + [r for r in existing_errors[1:]
                                                    if not r or r[0] not in replaced]
                        else:
                            existing_errors = []
                    write_dict_csv(metrics_csv, new_fields, merged_metrics)
                    with temp_errors.open(newline="", encoding="utf-8") as f:
                        new_error_rows = list(csv.reader(f))
                    if new_error_rows:
                        header = new_error_rows[0]
                        if not existing_errors:
                            existing_errors = [header]
                        write_rows_csv(errors_csv, header,
                                       existing_errors[1:] + new_error_rows[1:])
        else:
            print("\nSTEP 3 — Skipped: all available reference/Whisper pairs are already evaluated.")

    # STEP 4: gpt_summaries.py already resumes by reading existing CSV rows.
    if args.with_gpt:
        if not args.gpt_model:
            raise SystemExit("The GPT stage needs a model. Set OPENAI_MODEL or pass --gpt-model MODEL.")
        if not os.environ.get("OPENAI_API_KEY") and not args.dry_run:
            raise SystemExit("OPENAI_API_KEY is not set; GPT stage cannot run.")
        summaries_csv, rubric_json = gpt_dir / "summaries.csv", gpt_dir / "rubric.json"
        scores_csv, comparison_csv = gpt_dir / "concept_scores.csv", gpt_dir / "concept_comparison.csv"
        if not rubric_json.exists():
            cmd = [args.python, str(gpt_script), "rubric", "--out", str(rubric_json), "--model", args.gpt_model]
            run_step("STEP 4a — Create the default Cinderella concept rubric", cmd, root, args.dry_run)
        summarize_cmd = [args.python, str(gpt_script), "summarize", "--ref", str(reference_dir),
                         "--hyp", str(whisper_dir), "--out", str(summaries_csv), "--model", args.gpt_model]
        score_cmd = [args.python, str(gpt_script), "score", "--summaries", str(summaries_csv),
                     "--rubric", str(rubric_json), "--out", str(scores_csv),
                     "--compare-out", str(comparison_csv), "--model", args.gpt_model]
        if args.gpt_limit:
            summarize_cmd += ["--limit", str(args.gpt_limit)]
            score_cmd += ["--limit", str(args.gpt_limit * 2)]
        if args.gpt_overwrite:
            summarize_cmd.append("--overwrite")
            score_cmd.append("--overwrite")
        run_step("STEP 4b — Summarize only transcripts not already in summaries.csv",
                 summarize_cmd, root, args.dry_run)
        run_step("STEP 4c — Score only summaries not already in concept_scores.csv",
                 score_cmd, root, args.dry_run)

    print(f"\nPipeline {'commands checked' if args.dry_run else 'finished'}.")
    print(f"Output folder: {workdir}")
    print(f"  Human references: {reference_dir}")
    print(f"  Whisper transcripts: {whisper_dir}")
    print(f"  Evaluation results: {evaluation_dir}")
    if args.with_gpt:
        print(f"  GPT results: {gpt_dir}")
        print("Reminder: review rubric.json and confirm your project's data-use/ethics requirements before API use.")
    print("Resume mode is ON. Use --force to rerun cleaning, Whisper, and evaluation; use --gpt-overwrite to rerun GPT.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"\nPipeline stopped: command exited with status {exc.returncode}.", file=sys.stderr)
        raise SystemExit(exc.returncode)
