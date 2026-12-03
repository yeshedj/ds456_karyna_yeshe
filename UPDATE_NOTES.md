# Update notes

## 1. Copy these files into your project folder (replace the old ones)
transcription_script.py   (FIXED: wrapped %mor/%gra lines no longer leak into the transcript text)
trim_audio.py             (NEW: cuts each recording to the participant's Cinderella retelling)
run_whisper.py, config.py, pipeline_runner.py, common.py, evaluate_transcripts.py,
concept_rubric.py, make_report.py, summary_eval.py (NEW), prompts.py (NEW), requirements.txt, README.md

KEEP YOUR OWN: comprehension.py, rubric_data.py, gpt_summaries.py (tested: they work with the files above).
Move pipeline_script.py to Other/ (it is the original to-do stub, nothing uses it).

## 2. Move the old results out of the way (they were built on bad inputs)
    mkdir -p Other/old_run && mv cleaned whisper_out gpt evaluation Other/old_run/
The pipeline skips a stage when its output folder already has files, so these must move. They are
recreated automatically.

## 3. Run
    python trim_audio.py --check                      # no audio written; every row should look sane
    python pipeline_runner.py --stages clean trim     # cleaned/ (fixed) and audio_cinderella/ (trimmed)
    # LISTEN to one short trimmed file first (audio_cinderella/Baycrest10668a.wav): is it the retelling?
    python pipeline_runner.py --stages transcribe     # add --backend api if you prefer; files are now small
    python pipeline_runner.py --dry-run --limit 2     # prompts only, nothing sent
    python pipeline_runner.py --limit 1               # one recording, all stages
    python pipeline_runner.py                         # everything (finished items are skipped)

trim_audio.py needs ffmpeg (brew install ffmpeg). Default --mode concat keeps only the participant's
utterances (matches the participant-only human transcript); --mode span keeps one continuous cut but
examiner speech inside it will show up as insertions.
