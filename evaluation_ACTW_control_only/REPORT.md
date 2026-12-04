# Whisper on aphasic Cinderella retellings: results (2026-12-03)
Pilot results, descriptive only. With samples this small, look at individual recordings (the per-file CSVs) before drawing conclusions. GPT-derived scores are first-pass annotations and need human adjudication.
## 1. Transcript accuracy (Whisper vs human transcript)

Lenient WER ignores filler words, repeats, punctuation and hyphen/compound variants; strict WER does not. LCS F1, Jaccard and content-word recall show how much content survives even where WER is high.

| Metric | all (n=18) |
|---|---|
| WER, strict | 44.7% |
| WER, lenient | 32.3% |
| Character error rate | 24.2% |
| LCS F1 (order-aware overlap) | 73.6% |
| LCS recall | 72.1% |
| Jaccard, word types | 64.5% |
| Jaccard, word pairs | 48.9% |
| Content-word recall | 70.5% |
| Noun recall (needs NLTK) | n/a |
| Verb recall (needs NLTK) | n/a |
| Length ratio (Whisper / human) | 0.89 |

## 2. Concept coverage (main concept analysis)

Main concept score = 3 x AC + 2 x AI + 2 x IC + 1 x II (max 102). Concept recall = share of the human transcript's concepts that the Whisper transcript also contains.

| Metric | all (n=18) |
|---|---|
| Main concept score, human | 39.61 |
| Main concept score, Whisper | 31.33 |
| Score difference (Whisper - human) | -8.28 |
| Percent of maximum, human | 38.8% |
| Percent of maximum, Whisper | 30.7% |
| Accurate and complete concepts, human | 5.72 |
| Accurate and complete concepts, Whisper | 4.83 |
| Concept recall (human concepts kept by Whisper) | 65.7% |

## 3. Summary quality

Faithfulness = share of the summary's claims the transcript supports. Concept recall = share of the transcript's concepts the summary keeps. Invented = concepts in the summary that the transcript lacks. Stability compares the Whisper-based and human-based summaries.

| Metric | all (n=18) |
|---|---|
| Faithfulness, human-based summary | 96.2% |
| Faithfulness, Whisper-based summary | 94.1% |
| Unfaithful claims per summary, human-based | 0.44 |
| Unfaithful claims per summary, Whisper-based | 0.67 |
| Concept recall, human-based | 69.8% |
| Concept recall, Whisper-based | 76.8% |
| Invented concepts per summary, human-based | 1.11 |
| Invented concepts per summary, Whisper-based | 1.44 |
| Ungrounded word rate, human-based | 20.8% |
| Ungrounded word rate, Whisper-based | 28.3% |
| Stability: ROUGE-L, human vs Whisper summary | 57.7% |
| Stability: concept Jaccard, human vs Whisper summary | 59.6% |

## 4. Yes/no/maybe comprehension

Does the model answer the same way from the Whisper transcript as from the human one? 'Covered' = only questions whose concepts the speaker actually produced.

| Metric | all (n=18) |
|---|---|
| Agreement, Whisper vs human answers | 88.5% |
| Yes/no flips per recording | 0.44 |
| Accuracy vs key, human transcript | 47.9% |
| Accuracy vs key, Whisper transcript | 45.1% |
| Accuracy vs key (covered questions), human | 53.9% |
| Accuracy vs key (covered questions), Whisper | 50.7% |

### Comprehension by question type (pooled over recordings)

| Type | Agreement, Whisper vs human | Yes/no flips | Accuracy vs key, human | Accuracy vs key, Whisper |
|---|---|---|---|---|
| Stated main idea | 84.7% | 4 | 43.8% | 41.0% |
| Stated detail | 89.6% | 3 | 25.7% | 27.8% |
| Implied main idea | 92.4% | 0 | 59.7% | 53.5% |
| Implied detail | 87.5% | 1 | 62.5% | 58.3% |
