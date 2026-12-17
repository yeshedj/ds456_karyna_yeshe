# Whisper on aphasic Cinderella retellings: results (2026-12-10)
Pilot results, descriptive only. With samples this small, look at individual recordings (the per-file CSVs) before drawing conclusions. GPT-derived scores are first-pass annotations and need human adjudication.
## 1. Transcript accuracy (Whisper vs human transcript)

Lenient WER ignores filler words, repeats, punctuation and hyphen/compound variants; strict WER does not. LCS F1, Jaccard and content-word recall show how much content survives even where WER is high.

| Metric | all (n=1499) |
|---|---|
| WER, strict | 48.4% |
| WER, lenient | 41.7% |
| Character error rate | 35.8% |
| LCS F1 (order-aware overlap) | 75.4% |
| LCS recall | 74.8% |
| Jaccard, word types | 68.1% |
| Jaccard, word pairs | 53.3% |
| Content-word recall | 75.5% |
| Noun recall (needs NLTK) | 73.8% |
| Verb recall (needs NLTK) | 79.4% |
| Length ratio (Whisper / human) | 1.05 |

## 2. Concept coverage (main concept analysis)

Main concept score = 3 x AC + 2 x AI + 2 x IC + 1 x II (max 102). Concept recall = share of the human transcript's concepts that the Whisper transcript also contains.

| Metric | all (n=1499) |
|---|---|
| Main concept score, human | 39.11 |
| Main concept score, Whisper | 33.68 |
| Score difference (Whisper - human) | -5.43 |
| Percent of maximum, human | 38.3% |
| Percent of maximum, Whisper | 33.0% |
| Accurate and complete concepts, human | 6.82 |
| Accurate and complete concepts, Whisper | 5.70 |
| Concept recall (human concepts kept by Whisper) | 71.8% |

## 3. Summary quality

Faithfulness = share of the summary's claims the transcript supports. Concept recall = share of the transcript's concepts the summary keeps. Invented = concepts in the summary that the transcript lacks. Stability compares the Whisper-based and human-based summaries.

| Metric | all (n=1499) |
|---|---|
| Faithfulness, human-based summary | 95.2% |
| Faithfulness, Whisper-based summary | 94.6% |
| Unfaithful claims per summary, human-based | 0.66 |
| Unfaithful claims per summary, Whisper-based | 0.63 |
| Concept recall, human-based | 65.8% |
| Concept recall, Whisper-based | 63.8% |
| Invented concepts per summary, human-based | 0.83 |
| Invented concepts per summary, Whisper-based | 0.85 |
| Ungrounded word rate, human-based | 29.8% |
| Ungrounded word rate, Whisper-based | 34.9% |
| Stability: ROUGE-L, human vs Whisper summary | 50.9% |
| Stability: concept Jaccard, human vs Whisper summary | 61.5% |

## 4. Yes/no/maybe comprehension

Does the model answer the same way from the Whisper transcript as from the human one? 'Covered' = only questions whose concepts the speaker actually produced.

| Metric | all (n=1498) |
|---|---|
| Agreement, Whisper vs human answers | 89.0% |
| Yes/no flips per recording | 0.34 |
| Accuracy vs key, human transcript | 48.4% |
| Accuracy vs key, Whisper transcript | 45.3% |
| Accuracy vs key (covered questions), human | 61.1% |
| Accuracy vs key (covered questions), Whisper | 54.3% |

### Comprehension by question type (pooled over recordings)

| Type | Agreement, Whisper vs human | Yes/no flips | Accuracy vs key, human | Accuracy vs key, Whisper |
|---|---|---|---|---|
| Stated main idea | 88.3% | 124 | 46.5% | 41.3% |
| Stated detail | 87.8% | 250 | 30.8% | 27.4% |
| Implied main idea | 90.1% | 22 | 54.3% | 51.9% |
| Implied detail | 89.8% | 112 | 62.1% | 60.5% |
