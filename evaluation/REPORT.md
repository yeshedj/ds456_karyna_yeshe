# Whisper on aphasic Cinderella retellings: results (2026-12-07)
Pilot results, descriptive only. With samples this small, look at individual recordings (the per-file CSVs) before drawing conclusions. GPT-derived scores are first-pass annotations and need human adjudication.
## 1. Transcript accuracy (Whisper vs human transcript)

Lenient WER ignores filler words, repeats, punctuation and hyphen/compound variants; strict WER does not. LCS F1, Jaccard and content-word recall show how much content survives even where WER is high.

| Metric | all (n=102) |
|---|---|
| WER, strict | 88.6% |
| WER, lenient | 75.5% |
| Character error rate | 97.7% |
| LCS F1 (order-aware overlap) | 72.3% |
| LCS recall | 70.4% |
| Jaccard, word types | 63.5% |
| Jaccard, word pairs | 45.9% |
| Content-word recall | 68.7% |
| Noun recall (needs NLTK) | n/a |
| Verb recall (needs NLTK) | n/a |
| Length ratio (Whisper / human) | 1.30 |

## 2. Concept coverage (main concept analysis)

Main concept score = 3 x AC + 2 x AI + 2 x IC + 1 x II (max 102). Concept recall = share of the human transcript's concepts that the Whisper transcript also contains.

| Metric | all (n=102) |
|---|---|
| Main concept score, human | 27.12 |
| Main concept score, Whisper | 20.87 |
| Score difference (Whisper - human) | -6.25 |
| Percent of maximum, human | 26.6% |
| Percent of maximum, Whisper | 20.5% |
| Accurate and complete concepts, human | 3.13 |
| Accurate and complete concepts, Whisper | 2.34 |
| Concept recall (human concepts kept by Whisper) | 57.9% |

## 3. Summary quality

Faithfulness = share of the summary's claims the transcript supports. Concept recall = share of the transcript's concepts the summary keeps. Invented = concepts in the summary that the transcript lacks. Stability compares the Whisper-based and human-based summaries.

| Metric | all (n=102) |
|---|---|
| Faithfulness, human-based summary | 94.9% |
| Faithfulness, Whisper-based summary | 94.5% |
| Unfaithful claims per summary, human-based | 0.63 |
| Unfaithful claims per summary, Whisper-based | 0.66 |
| Concept recall, human-based | 64.9% |
| Concept recall, Whisper-based | 62.0% |
| Invented concepts per summary, human-based | 1.11 |
| Invented concepts per summary, Whisper-based | 1.02 |
| Ungrounded word rate, human-based | 31.0% |
| Ungrounded word rate, Whisper-based | 37.6% |
| Stability: ROUGE-L, human vs Whisper summary | 49.3% |
| Stability: concept Jaccard, human vs Whisper summary | 51.9% |

## 4. Yes/no/maybe comprehension

Does the model answer the same way from the Whisper transcript as from the human one? 'Covered' = only questions whose concepts the speaker actually produced.

| Metric | all (n=102) |
|---|---|
| Agreement, Whisper vs human answers | 89.8% |
| Yes/no flips per recording | 0.21 |
| Accuracy vs key, human transcript | 39.9% |
| Accuracy vs key, Whisper transcript | 36.8% |
| Accuracy vs key (covered questions), human | 54.1% |
| Accuracy vs key (covered questions), Whisper | 47.5% |

### Comprehension by question type (pooled over recordings)

| Type | Agreement, Whisper vs human | Yes/no flips | Accuracy vs key, human | Accuracy vs key, Whisper |
|---|---|---|---|---|
| Stated main idea | 87.4% | 6 | 31.9% | 27.2% |
| Stated detail | 88.2% | 13 | 18.4% | 15.4% |
| Implied main idea | 92.4% | 0 | 50.7% | 47.4% |
| Implied detail | 91.3% | 2 | 58.5% | 57.0% |
