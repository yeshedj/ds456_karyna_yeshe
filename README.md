# Whisper on aphasic Cinderella retellings

Question: **is Whisper good enough at transcribing aphasic speech, and does what GPT "understands" change
when it reads Whisper's transcript instead of the human one?**

```
transcripts/ (raw AphasiaBank) ──clean──▶ cleaned/  (human transcripts) ──┐
audio/ (whole sessions) ──trim──▶ audio_cinderella/ ──Whisper──▶ whisper_out/ ──┤
                                                                          ├─▶ 1. transcript accuracy
                                                                          ├─▶ 2. concept coverage (main concept analysis)
                                                                          ├─▶ 3. GPT summaries ─▶ summary quality
                                                                          └─▶ 4. yes/no/maybe comprehension
                                                        everything ─▶ evaluation/REPORT.md
```

## Run it

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."          # never put the key in code
export OPENAI_MODEL="gpt-6-luna"        # default in config.py

python tests/smoke_test.py                       # offline self-test, no key needed
python pipeline_runner.py --stages transcripts   # transcript metrics only, no key needed
python pipeline_runner.py --dry-run --limit 2    # show what GPT would receive, send nothing
python pipeline_runner.py --limit 1              # real run on one recording: check the outputs
python pipeline_runner.py                        # everything; re-runs skip finished items
```
Stages, in order: `clean trim transcribe transcripts summarize rubric summary_eval questions report`
(`--stages` picks a subset). `transcribe` takes `--backend api` if local Whisper is too slow
(the hosted API has a 25 MB upload limit, and it sends the audio to OpenAI: check your data-use terms).

## What each stage measures

**1. Transcript accuracy** (`evaluation/transcript_metrics.csv`, `transcript_metrics_summary.csv`).
Strict and lenient WER (lenient ignores fillers, repeats, punctuation and hyphen/compound variants), character
error rate, LCS precision/recall/F1 (order-aware overlap), Jaccard on words and word pairs, content-word / noun /
verb recall (POS needs NLTK), length ratio. `transcript_edits.csv` lists every edit so you can judge by eye which
are real. Choose the metrics that fit the question; they measure different things.

**2. Concept coverage** (`gpt/concept_coverage.csv`). GPT codes each transcript against the 34 main concepts
(AC / AI / IC / II / AB). Main concept score = 3·AC + 2·AI + 2·IC + 1·II, maximum 102 (Dutta et al., 2025,
Table 4). Reported for the human and Whisper transcripts, plus the difference, percent of maximum, AC counts,
concept recall (human concepts that Whisper kept) and which concepts were lost or gained.

**3. Summary quality** (`gpt/summary_evaluation.csv`, audit trail `gpt/summary_claims.csv`). Three checks:
- *Faithfulness*: GPT splits each summary into atomic claims and checks each against the transcript it was
  written from (supported / unsupported / contradicted, with a verified quote). Catches anything the speaker did
  not say, including details GPT supplied from the well-known story.
- *Coverage*: concept recall (share of the transcript's concepts the summary keeps) and invented concepts
  (in the summary, absent from the transcript), from the concept rubric applied to the summaries.
- *Stability*: ROUGE-L and concept Jaccard between the Whisper-based and the human-based summary.
Plus two no-model checks: ungrounded word rate and compression ratio.

**4. Comprehension** (`gpt/comprehension_comparison.csv`, `comprehension_by_type.csv`). 32 yes/no/maybe questions
(stated/implied main ideas and details). Whisper-vs-human agreement, yes/no flips, accuracy against the key.

## Files that matter, and the ones you edit

| File | Use |
|---|---|
| `evaluation/transcript_metrics.csv` | per-recording transcript metrics |
| `gpt/concept_coverage.csv` | per-recording concept coverage |
| `gpt/summary_evaluation.csv` | per-recording summary metrics, human- and Whisper-based side by side |
| `gpt/comprehension_comparison.csv` | per-recording comprehension results |
| `evaluation/REPORT.md` | all of the above as means, overall and per group |
| `gpt/mssg_concepts.csv`, `gpt/summary_claims.csv` | audit trails: fill `human_code` / `human_verdict` where you disagree, then re-run with `--report-only` |

## Before you trust the numbers

1. GPT's concept coding, claim verdicts and answers are first-pass. Adjudicate at least a sample:
   `python concept_rubric.py --report-only`, `python summary_eval.py --report-only`. Check `confidence = LOW`
   and `evidence_verified = False` rows first. (`--overwrite` refuses to run if it would wipe your edits.)
2. The 34 concept wordings are carried over from your earlier script (Greenslade et al., 2020); verify them.
3. Whisper transcribes everything it hears, so recordings are first cut to the participant's Cinderella retelling
   (`trim_audio.py`, using the timestamps in the CHAT transcripts). Run `python trim_audio.py --check` first.
4. Put participant groups in `groups.csv` (see `groups.csv.example`) for per-group report columns.

## Privacy

The GPT stages send transcripts to OpenAI (`store=False`, but abuse-monitoring logs can persist). Check your
AphasiaBank/TalkBank terms and ethics approval first. Add to `.gitignore`:
`audio/  cleaned/  whisper_out/  gpt/  evaluation/  transcripts/  groups.csv  .env`
