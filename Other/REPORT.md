# Whisper on aphasic Cinderella retellings: results (2026-12-01)

Pilot results. Descriptive only: with samples this small, report ranges and look at individual recordings (the per-file CSVs) before drawing conclusions. GPT-derived scores are first-pass annotations and need human adjudication.

## 1. Transcript accuracy (Whisper vs human transcript)

Lenient WER ignores hyphen/space variants, filler words, repeated words and punctuation; strict WER does not. LCS F1 and Jaccard show how much content and order survive even where WER is high.

| Metric | all (n=10) |
|---|---|
| WER, strict | 70.7% |
| WER, lenient | 75.2% |
| Character error rate | 68.3% |
| LCS F1 (order-aware overlap) | 39.1% |
| Jaccard, word types | 49.4% |
| Content-word recall | 22.0% |
| Noun recall (needs NLTK) | 16.3% |
| Verb recall (needs NLTK) | 41.4% |
| Length ratio (Whisper/human) | 0.29 |

## 2. Concept preservation (MSSG rubric)

Does the Whisper transcript still contain the story concepts the human transcript contains?

| Metric | all (n=10) |
|---|---|
| Concept recall (human concepts kept by Whisper) | 86.6% |
| Concept Jaccard | 75.2% |
| Same code on a concept | 77.9% |
| Main concept composite, human | 43.80 |
| Main concept composite, Whisper | 45.70 |
| Composite difference (Whisper - human) | 1.90 |

## 3. Summary quality

### 3a. Summaries written from the human transcript

LLM-judge scores (coverage and faithfulness 0-4) plus deterministic checks.

| Metric | all (n=10) |
|---|---|
| Coverage (0-4) | 3.40 |
| Faithfulness (0-4) | 3.50 |
| Hallucinated claims per summary | 0.70 |
| Coherence (1-4) | 4.00 |
| Concision (1-4) | 4.00 |
| Ungrounded content-word rate | 11.9% |
| Compression ratio | 0.22 |

### 3b. Summaries written from the whisper transcript

LLM-judge scores (coverage and faithfulness 0-4) plus deterministic checks.

| Metric | all (n=10) |
|---|---|
| Coverage (0-4) | 3.50 |
| Faithfulness (0-4) | 3.80 |
| Hallucinated claims per summary | 0.20 |
| Coherence (1-4) | 4.00 |
| Concision (1-4) | 4.00 |
| Ungrounded content-word rate | 18.3% |
| Compression ratio | 0.32 |

### 3c. Concept fidelity: summary_human

Concepts the summary kept from its transcript, and concepts it invented.

| Metric | all (n=10) |
|---|---|
| Concept recall | 76.4% |
| Invented concepts per summary | 1.30 |
| Invented rate | 10.5% |

### 3c. Concept fidelity: summary_whisper

Concepts the summary kept from its transcript, and concepts it invented.

| Metric | all (n=10) |
|---|---|
| Concept recall | 70.4% |
| Invented concepts per summary | 1.20 |
| Invented rate | 9.3% |

### 3d. Whisper-based vs human-based summaries

How similar are the two summaries of the same recording?

| Metric | all (n=10) |
|---|---|
| ROUGE-L F1 | 58.4% |
| Content-word Jaccard | 51.3% |

## 4. Yes/no/maybe comprehension

Does the model answer the same way from the Whisper transcript as from the human one?

| Metric | all (n=10) |
|---|---|
| Agreement, Whisper vs human answers | 92.2% |
| Yes/no flips per recording | 0.00 |
| Accuracy vs key, human transcript | 79.4% |
| Accuracy vs key, Whisper transcript | 81.2% |
| Control items answered 'maybe', Whisper | 100.0% |

Pooled agreement 92.2%, Cohen's kappa 0.8448, 0 yes/no flips over 180 answers.
