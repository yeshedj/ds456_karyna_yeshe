# Retelling Cinderella: Whisper and GPT on aphasic speech

DS456 capstone, Karyna Steele and Yeshe Jangchup.

We tested whether two common AI tools work as well for people with aphasia as for people
without it. Whisper (OpenAI's speech-to-text model) transcribes AphasiaBank recordings of
people retelling Cinderella, and GPT answers questions about each retelling. We compare
Whisper's transcripts with the human transcripts, and GPT's answers from each transcript
with an answer key.

## Folder layout

```
ds456_karyna_yeshe/
├── README.md
├── requirements.txt          Python packages for the pipeline
├── Analysis.qmd              statistical analysis in R (models, plots)
├── report.qmd / report.html  written report
├── data/                     AphasiaBank demographic and test-score spreadsheets (used by Analysis.qmd)
└── pipeline/
    ├── run_pipeline.py       runs every stage in order
    ├── config.py             folder paths and model names
    ├── clean_transcripts.py  1. CHAT transcripts -> plain text
    ├── trim_audio.py         2. cut recordings to the Cinderella retelling
    ├── transcribe.py         3. Whisper transcription (runs locally)
    ├── evaluate_transcripts.py 4. LCS F1, WER, etc.
    ├── summarize.py          5. GPT summaries
    ├── concept_rubric.py     6. main concept coding
    ├── summary_eval.py       7. summary faithfulness
    ├── comprehension.py      8. yes/no/maybe questions
    ├── make_report.py        9. output/evaluation/REPORT.md
    ├── common.py, prompts.py, rubric_data.py   shared code, GPT prompts, concepts and questions
    ├── data/                 inputs and intermediate files (not in git)
    │   ├── transcripts/      raw AphasiaBank .cha files
    │   ├── audio/            raw AphasiaBank recordings
    │   ├── audio_cinderella/ trimmed audio (made by trim_audio.py)
    │   ├── cleaned/          cleaned human transcripts
    │   └── whisper_out/      Whisper transcripts
    └── output/
        ├── evaluation/       transcript metrics
        └── gpt/              concept, comprehension and summary results
```

## Setup

You need Python 3.10 or newer, ffmpeg, and (for the analysis) R with RStudio.

```bash
# from the project folder
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# ffmpeg is used to cut the audio and by Whisper (Mac, with Homebrew)
brew install ffmpeg

# part-of-speech tagger used for noun/verb recall (one time)
python -c "import nltk; nltk.download('averaged_perceptron_tagger_eng')"
```

### Getting an OpenAI API key

The GPT stages (summarize, rubric, summary_eval, questions) need an API key.
Everything else runs without one.

1. Sign in at https://platform.openai.com and add a payment method or credits under
   Settings > Billing. The API is billed separately from a ChatGPT subscription.
2. Go to the API keys page (https://platform.openai.com/api-keys) and click
   "Create new secret key". Copy it right away; you can't see it again later.
3. Set it in your terminal before running the pipeline:

   ```bash
   export OPENAI_API_KEY="sk-..."
   ```

   This only lasts for that terminal window. To keep it, add the same line to `~/.zshrc`.

Never put the key in a script, a notebook, or anything that goes into git.

The model defaults to `gpt-6-luna`. To use a different one: `export OPENAI_MODEL="model-name"`.

### Getting the data

The recordings and transcripts come from AphasiaBank (https://aphasia.talkbank.org), which
needs a membership. Download the English Protocol `.cha` transcripts and the matching audio
for the aphasia and control groups and put them in:

```
pipeline/data/transcripts/   e.g. adler01a.cha
pipeline/data/audio/         e.g. adler01a.mp3   (same name as the transcript)
```

The demographic and test-score spreadsheets used in the analysis go in `data/`.

The data is covered by the AphasiaBank data-use agreement, so don't share it or push it to
GitHub. Audio stays on your computer: Whisper runs locally. Only transcript text is sent to
OpenAI, with `store=False`.

## Running the pipeline

Run everything from the `pipeline/` folder:

```bash
cd pipeline

python trim_audio.py --check            # check transcripts and audio line up (writes nothing)
python run_pipeline.py --stages clean trim transcribe transcripts   # no API key needed
python run_pipeline.py --dry-run --limit 1                          # see the GPT prompts, sends nothing
python run_pipeline.py --limit 1                                    # all stages on one recording
python run_pipeline.py                                              # everything
```

Stages run in this order: `clean trim transcribe transcripts summarize rubric summary_eval questions report`.
Use `--stages` to run only some of them. Each stage skips recordings it already finished,
so you can stop at any point and pick up where you left off. `--overwrite` redoes everything.

Transcription is the slow part: the full set (~1,400 retellings) took over a day on a
laptop with `base.en`. The GPT stages send 8 requests at a time; if you get a lot of
rate-limit errors, lower it with `--workers 2`.

Every script also runs on its own, e.g. `python comprehension.py --help`.

### Main outputs

| File | What's in it |
|---|---|
| `output/evaluation/transcript_metrics.csv` | one row per recording: LCS F1, WER, Jaccard, content-word recall, ... |
| `output/gpt/concept_coverage.csv` | main concept scores for each transcript and concept recall |
| `output/gpt/comprehension_comparison.csv` | GPT's answer accuracy from the human vs. Whisper transcript |
| `output/gpt/summary_evaluation.csv` | faithfulness and concept coverage of the GPT summaries |
| `output/evaluation/REPORT.md` | means of everything, for a quick look |

GPT's concept codes and claim verdicts can be corrected by hand: fill in `human_code` in
`output/gpt/mssg_concepts.csv` (or `human_verdict` in `summary_claims.csv`) and rerun that
script with `--report-only`.

## Running the analysis

Open `ds456_karyna_yeshe.Rproj` in RStudio so the working directory is the project folder,
install the packages once:

```r
install.packages(c("tidyverse", "tidymodels", "glmnet", "reshape2"))
```

then render `Analysis.qmd`. It reads the pipeline results from `pipeline/output/` and the
participant data from `data/`.
