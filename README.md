# Whisper on aphasic Cinderella retellings

Question: **is Whisper good enough at transcribing aphasic speech, and does what GPT "understands" change
when it reads Whisper's transcript instead of the human one?**

```
audio/ ──Whisper──▶ whisper_out/ ──┐
cleaned/ (human transcripts) ──────┤
                                   ├─▶ 1. word error rate                        (evaluation/)
                                   ├─▶ 2. main concepts kept?    34-concept rubric
                                   ├─▶ 3. GPT summaries ─▶ concepts kept / invented
                                   └─▶ 4. yes/no/maybe comprehension questions    (gpt/)
                                                      everything ─▶ evaluation/REPORT.md
```

## Run it

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."          # never put the key in code
export OPENAI_MODEL="gpt-6-luna"        # default in config.py

python tests/smoke_test.py                       # offline self-test, no key needed
python pipeline_runner.py --stages transcripts   # WER only, no key needed
python pipeline_runner.py --dry-run --limit 2    # show what GPT would receive, send nothing
python pipeline_runner.py --limit 1              # real run on one recording: check the outputs
python pipeline_runner.py                        # everything; re-runs skip finished items
```
Stages: `transcribe transcripts summarize rubric questions report` (`--stages` picks a subset).

## Files

| File | Job |
|---|---|
| `config.py` | folders and model names (edit paths here) |
| `common.py` | file pairing, text normalization, word alignment, OpenAI calls |
| `run_whisper.py` | audio → Whisper transcripts (local by default, so audio stays on your machine) |
| `evaluate_transcripts.py` | WER and a list of every edit |
| `gpt_summaries.py` | GPT summary of each transcript |
| `concept_rubric.py` | main-concept coding of transcripts and summaries, and the comparisons |
| `comprehension.py` | yes/no/maybe questions |
| `rubric_data.py` | the 34 concepts, scoring weights, question bank, prompts |
| `make_report.py`, `pipeline_runner.py` | report and one-command runner |

## Output files (6 that matter, 3 for checking)

| File | What it answers |
|---|---|
| `evaluation/transcript_metrics.csv` | How different is Whisper from the human transcript? (`wer_strict`, `wer_lenient`, subs/dels/ins) |
| `gpt/mssg_comparison.csv` | Does Whisper keep the story's concepts? (`concept_recall`, `lost_in_whisper`, composite difference) |
| `gpt/summary_fidelity.csv` | Do summaries keep concepts, and do they invent any? (`concept_recall`, `invented_concepts`) |
| `gpt/comprehension_comparison.csv` | Does the model answer the same from either transcript? (agreement, yes/no flips, accuracy, controls) |
| `gpt/mssg_totals.csv` | Main concept composite, AC and AB counts, sequencing, per text |
| `evaluation/REPORT.md` | All of the above as means, overall and per group |

For checking and adjudication: `evaluation/transcript_edits.csv` (every WER edit), `gpt/mssg_concepts.csv`
(per-concept codes and evidence; you edit this), `gpt/comprehension_answers.csv` (every answer), and
`gpt/summaries.csv` (the summaries themselves).

## What comes from the paper (Dutta et al., 2025) and what does not

From the paper: main concept codes AC / AI / IC / II / AB and the composite (3·AC + 2·AI + 2·IC + 1·II),
the sequencing score for the Cinderella retell, and the practice of human adjudication of automated coding
(the paper notes most discourse measures have only interrater reliability evidence).
Not from the paper: WER (your project question); the 34 concept wordings and 0-3 sequencing rules (carried over
from your earlier script, originally Greenslade et al., 2020: verify them there); the yes/no/maybe questions.
Story-grammar and episode scoring were removed: their assignments could not be checked against the paper.

## Before you trust the numbers

1. GPT's concept coding is first-pass. In `gpt/mssg_concepts.csv`, fill `human_code` (and
   `human_sequence_score`) where you disagree; filled cells override GPT. Then
   `python concept_rubric.py --report-only`. Check `confidence = LOW` and `evidence_verified = False` rows first.
   (`--overwrite` refuses to run if it would wipe your edits.)
2. Until you add `gpt/comprehension_gold.csv` (columns `file,question_id,gold`), the answer key for content
   questions is derived from GPT's own coding of the human transcript. Then `python comprehension.py --report-only`.
3. Whisper transcribes everything on a recording. The pipeline assumes each audio file is the participant's
   retelling only; trim the examiner out first or WER will be inflated.
4. Participant groups: put them in `groups.csv` (see `groups.csv.example`) for per-group columns in the report.

## Privacy

The GPT stages send transcripts to OpenAI (`store=False`, but abuse-monitoring logs can persist). Check your
AphasiaBank/TalkBank terms and ethics approval first. Add to `.gitignore`:
`audio/  cleaned/  whisper_out/  gpt/  evaluation/  transcripts/  groups.csv  .env`
