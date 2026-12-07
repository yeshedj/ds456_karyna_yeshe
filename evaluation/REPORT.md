# Whisper on aphasic Cinderella retellings: results (2026-12-06)
Pilot results, descriptive only. With samples this small, look at individual recordings (the per-file CSVs) before drawing conclusions. GPT-derived scores are first-pass annotations and need human adjudication.
## 1. Transcript accuracy (Whisper vs human transcript)

Lenient WER ignores filler words, repeats, punctuation and hyphen/compound variants; strict WER does not. LCS F1, Jaccard and content-word recall show how much content survives even where WER is high.

| Metric | all (n=63) |
|---|---|
| WER, strict | 116.3% |
| WER, lenient | 100.3% |
| Character error rate | 141.2% |
| LCS F1 (order-aware overlap) | 70.8% |
| LCS recall | 69.9% |
| Jaccard, word types | 63.1% |
| Jaccard, word pairs | 45.9% |
| Content-word recall | 68.5% |
| Noun recall (needs NLTK) | n/a |
| Verb recall (needs NLTK) | n/a |
| Length ratio (Whisper / human) | 1.54 |

## 2. Concept coverage (main concept analysis)

Main concept score = 3 x AC + 2 x AI + 2 x IC + 1 x II (max 102). Concept recall = share of the human transcript's concepts that the Whisper transcript also contains.

| Metric | all (n=63) |
|---|---|
| Main concept score, human | 27.76 |
| Main concept score, Whisper | 22.11 |
| Score difference (Whisper - human) | -5.65 |
| Percent of maximum, human | 27.2% |
| Percent of maximum, Whisper | 21.7% |
| Accurate and complete concepts, human | 3.63 |
| Accurate and complete concepts, Whisper | 2.84 |
| Concept recall (human concepts kept by Whisper) | 58.2% |

## 3. Summary quality

Faithfulness = share of the summary's claims the transcript supports. Concept recall = share of the transcript's concepts the summary keeps. Invented = concepts in the summary that the transcript lacks. Stability compares the Whisper-based and human-based summaries.

| Metric | all (n=63) |
|---|---|
| Faithfulness, human-based summary | 95.8% |
| Faithfulness, Whisper-based summary | 95.5% |
| Unfaithful claims per summary, human-based | 0.49 |
| Unfaithful claims per summary, Whisper-based | 0.57 |
| Concept recall, human-based | 63.3% |
| Concept recall, Whisper-based | 62.2% |
| Invented concepts per summary, human-based | 0.94 |
| Invented concepts per summary, Whisper-based | 1.02 |
| Ungrounded word rate, human-based | 30.4% |
| Ungrounded word rate, Whisper-based | 37.8% |
| Stability: ROUGE-L, human vs Whisper summary | 50.7% |
| Stability: concept Jaccard, human vs Whisper summary | 57.1% |

## 4. Yes/no/maybe comprehension

Does the model answer the same way from the Whisper transcript as from the human one? 'Covered' = only questions whose concepts the speaker actually produced.

| Metric | all (n=63) |
|---|---|
| Agreement, Whisper vs human answers | 89.9% |
| Yes/no flips per recording | 0.19 |
| Accuracy vs key, human transcript | 40.0% |
| Accuracy vs key, Whisper transcript | 37.2% |
| Accuracy vs key (covered questions), human | 55.0% |
| Accuracy vs key (covered questions), Whisper | 47.9% |

### Comprehension by question type (pooled over recordings)

| Type | Agreement, Whisper vs human | Yes/no flips | Accuracy vs key, human | Accuracy vs key, Whisper |
|---|---|---|---|---|
| Stated main idea | 87.5% | 5 | 32.9% | 28.4% |
| Stated detail | 88.5% | 6 | 19.1% | 16.7% |
| Implied main idea | 92.7% | 0 | 50.2% | 47.4% |
| Implied detail | 91.1% | 1 | 57.9% | 56.4% |
