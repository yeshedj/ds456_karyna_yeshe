# Whisper on aphasic Cinderella retellings: results (2026-12-09)
Pilot results, descriptive only. With samples this small, look at individual recordings (the per-file CSVs) before drawing conclusions. GPT-derived scores are first-pass annotations and need human adjudication.
## 1. Transcript accuracy (Whisper vs human transcript)

Lenient WER ignores filler words, repeats, punctuation and hyphen/compound variants; strict WER does not. LCS F1, Jaccard and content-word recall show how much content survives even where WER is high.

| Metric | all (n=540) |
|---|---|
| WER, strict | 59.0% |
| WER, lenient | 49.6% |
| Character error rate | 47.9% |
| LCS F1 (order-aware overlap) | 74.3% |
| LCS recall | 74.0% |
| Jaccard, word types | 66.9% |
| Jaccard, word pairs | 52.0% |
| Content-word recall | 74.6% |
| Noun recall (needs NLTK) | 72.4% |
| Verb recall (needs NLTK) | 78.7% |
| Length ratio (Whisper / human) | 1.12 |

## 2. Concept coverage (main concept analysis)

Main concept score = 3 x AC + 2 x AI + 2 x IC + 1 x II (max 102). Concept recall = share of the human transcript's concepts that the Whisper transcript also contains.

| Metric | all (n=618) |
|---|---|
| Main concept score, human | 37.19 |
| Main concept score, Whisper | 31.81 |
| Score difference (Whisper - human) | -5.37 |
| Percent of maximum, human | 36.5% |
| Percent of maximum, Whisper | 31.2% |
| Accurate and complete concepts, human | 6.39 |
| Accurate and complete concepts, Whisper | 5.23 |
| Concept recall (human concepts kept by Whisper) | 70.6% |

## 3. Summary quality

Faithfulness = share of the summary's claims the transcript supports. Concept recall = share of the transcript's concepts the summary keeps. Invented = concepts in the summary that the transcript lacks. Stability compares the Whisper-based and human-based summaries.

| Metric | all (n=618) |
|---|---|
| Faithfulness, human-based summary | 95.6% |
| Faithfulness, Whisper-based summary | 94.9% |
| Unfaithful claims per summary, human-based | 0.59 |
| Unfaithful claims per summary, Whisper-based | 0.61 |
| Concept recall, human-based | 66.1% |
| Concept recall, Whisper-based | 64.2% |
| Invented concepts per summary, human-based | 0.86 |
| Invented concepts per summary, Whisper-based | 0.88 |
| Ungrounded word rate, human-based | 29.7% |
| Ungrounded word rate, Whisper-based | 35.5% |
| Stability: ROUGE-L, human vs Whisper summary | 51.1% |
| Stability: concept Jaccard, human vs Whisper summary | 61.1% |

## 4. Yes/no/maybe comprehension

Does the model answer the same way from the Whisper transcript as from the human one? 'Covered' = only questions whose concepts the speaker actually produced.

| Metric | all (n=660) |
|---|---|
| Agreement, Whisper vs human answers | 89.5% |
| Yes/no flips per recording | 0.32 |
| Accuracy vs key, human transcript | 47.5% |
| Accuracy vs key, Whisper transcript | 44.5% |
| Accuracy vs key (covered questions), human | 61.0% |
| Accuracy vs key (covered questions), Whisper | 53.8% |

### Comprehension by question type (pooled over recordings)

| Type | Agreement, Whisper vs human | Yes/no flips | Accuracy vs key, human | Accuracy vs key, Whisper |
|---|---|---|---|---|
| Stated main idea | 88.7% | 45 | 45.0% | 40.3% |
| Stated detail | 88.4% | 111 | 29.3% | 26.6% |
| Implied main idea | 90.2% | 15 | 54.0% | 51.0% |
| Implied detail | 90.5% | 43 | 61.6% | 59.9% |
