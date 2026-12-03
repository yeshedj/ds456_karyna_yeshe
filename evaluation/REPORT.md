# Whisper on aphasic Cinderella retellings: results (2026-12-03)
Pilot results, descriptive only. With samples this small, look at individual recordings (the per-file CSVs) before drawing conclusions. GPT-derived scores are first-pass annotations and need human adjudication.
## 1. Transcript accuracy (Whisper vs human transcript)

Lenient WER ignores filler words, repeats, punctuation and hyphen/compound variants; strict WER does not. LCS F1, Jaccard and content-word recall show how much content survives even where WER is high.

| Metric | all (n=10) |
|---|---|
| WER, strict | 19.3% |
| WER, lenient | 17.5% |
| Character error rate | 11.1% |
| LCS F1 (order-aware overlap) | 86.1% |
| LCS recall | 85.1% |
| Jaccard, word types | 78.0% |
| Jaccard, word pairs | 64.1% |
| Content-word recall | 85.7% |
| Noun recall (needs NLTK) | 85.7% |
| Verb recall (needs NLTK) | 88.1% |
| Length ratio (Whisper / human) | 0.98 |

## 2. Concept coverage (main concept analysis)

Main concept score = 3 x AC + 2 x AI + 2 x IC + 1 x II (max 102). Concept recall = share of the human transcript's concepts that the Whisper transcript also contains.

| Metric | all (n=10) |
|---|---|
| Main concept score, human | 50.70 |
| Main concept score, Whisper | 44.90 |
| Score difference (Whisper - human) | -5.80 |
| Percent of maximum, human | 49.7% |
| Percent of maximum, Whisper | 44.0% |
| Accurate and complete concepts, human | 8.90 |
| Accurate and complete concepts, Whisper | 8.10 |
| Concept recall (human concepts kept by Whisper) | 81.3% |

## 3. Summary quality

Faithfulness = share of the summary's claims the transcript supports. Concept recall = share of the transcript's concepts the summary keeps. Invented = concepts in the summary that the transcript lacks. Stability compares the Whisper-based and human-based summaries.

| Metric | all (n=10) |
|---|---|
| Faithfulness, human-based summary | 95.9% |
| Faithfulness, Whisper-based summary | 97.1% |
| Unfaithful claims per summary, human-based | 0.50 |
| Unfaithful claims per summary, Whisper-based | 0.20 |
| Concept recall, human-based | 69.3% |
| Concept recall, Whisper-based | 79.1% |
| Invented concepts per summary, human-based | 1.20 |
| Invented concepts per summary, Whisper-based | 1.40 |
| Ungrounded word rate, human-based | 15.5% |
| Ungrounded word rate, Whisper-based | 15.3% |
| Stability: ROUGE-L, human vs Whisper summary | 66.9% |
| Stability: concept Jaccard, human vs Whisper summary | 71.2% |

## 4. Yes/no/maybe comprehension

Does the model answer the same way from the Whisper transcript as from the human one? 'Covered' = only questions whose concepts the speaker actually produced.

| Metric | all (n=10) |
|---|---|
| Agreement, Whisper vs human answers | 88.4% |
| Yes/no flips per recording | 0.50 |
| Accuracy vs key, human transcript | 55.3% |
| Accuracy vs key, Whisper transcript | 55.3% |
| Accuracy vs key (covered questions), human | 58.4% |
| Accuracy vs key (covered questions), Whisper | 59.0% |

### Comprehension by question type (pooled over recordings)

| Type | Agreement, Whisper vs human | Yes/no flips | Accuracy vs key, human | Accuracy vs key, Whisper |
|---|---|---|---|---|
| Stated main idea | 85.0% | 2 | 56.2% | 58.8% |
| Stated detail | 86.2% | 3 | 37.5% | 38.8% |
| Implied main idea | 96.2% | 0 | 63.7% | 62.5% |
| Implied detail | 86.2% | 0 | 63.7% | 61.3% |
