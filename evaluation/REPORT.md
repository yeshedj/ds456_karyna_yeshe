# Whisper on aphasic Cinderella retellings: results (2026-12-02)
Pilot results, descriptive only. With samples this small, look at individual recordings (the per-file CSVs) before drawing conclusions. GPT-derived scores are first-pass annotations and need human adjudication.
## 1. Transcript accuracy (Whisper vs human transcript)

Lenient WER ignores filler words, repeats, punctuation and hyphen/compound variants; strict WER does not.

| Metric | all (n=2) |
|---|---|
| WER, strict | 121.0% |
| WER, lenient | 105.7% |
| Substitutions per recording | 1162.50 |
| Deletions per recording | 125.00 |
| Insertions per recording | 158.50 |

## 2. Concept preservation (main concept rubric)

Does the Whisper transcript still contain the story concepts the human transcript contains?

| Metric | all (n=2) |
|---|---|
| Concept recall (human concepts kept by Whisper) | 98.2% |
| Main concept composite, human (max 102) | 64.50 |
| Main concept composite, Whisper | 71.00 |
| Composite difference (Whisper - human) | 6.50 |

## 3a. Summaries written from the human transcript

Concepts the summary kept from its transcript, and concepts it invented (in the summary but not in the transcript).

| Metric | all (n=2) |
|---|---|
| Concept recall | 81.2% |
| Invented concepts per summary | 1.50 |

## 3b. Summaries written from the Whisper transcript

Concepts the summary kept from its transcript, and concepts it invented (in the summary but not in the transcript).

| Metric | all (n=2) |
|---|---|
| Concept recall | 70.0% |
| Invented concepts per summary | 0.50 |

## 4. Yes/no/maybe comprehension

Does the model answer the same way from the Whisper transcript as from the human one?

| Metric | all (n=2) |
|---|---|
| Agreement, Whisper vs human answers | 100.0% |
| Yes/no flips per recording | 0.00 |
| Accuracy vs key, human transcript | 0.0% |
| Accuracy vs key, Whisper transcript | 0.0% |
| Control questions answered 'maybe', Whisper | 100.0% |
