# Whisper on aphasic Cinderella retellings: results (2026-12-03)
Pilot results, descriptive only. With samples this small, look at individual recordings (the per-file CSVs) before drawing conclusions. GPT-derived scores are first-pass annotations and need human adjudication.
## 1. Transcript accuracy (Whisper vs human transcript)

Lenient WER ignores filler words, repeats, punctuation and hyphen/compound variants; strict WER does not. LCS F1, Jaccard and content-word recall show how much content survives even where WER is high.

| Metric | all (n=1) |
|---|---|
| WER, strict | 423.2% |
| WER, lenient | 436.6% |
| Character error rate | 420.1% |
| LCS F1 (order-aware overlap) | 29.3% |
| LCS recall | 90.7% |
| Jaccard, word types | 25.4% |
| Jaccard, word pairs | 19.5% |
| Content-word recall | 95.6% |
| Noun recall (needs NLTK) | 96.4% |
| Verb recall (needs NLTK) | 94.4% |
| Length ratio (Whisper / human) | 5.19 |

## 2. Concept coverage (main concept analysis)

Main concept score = 3 x AC + 2 x AI + 2 x IC + 1 x II (max 102). Concept recall = share of the human transcript's concepts that the Whisper transcript also contains.

| Metric | all (n=2) |
|---|---|
| Main concept score, human | 64.50 |
| Main concept score, Whisper | 71.00 |
| Score difference (Whisper - human) | 6.50 |
| Percent of maximum, human | 63.2% |
| Percent of maximum, Whisper | 69.6% |
| Accurate and complete concepts, human | 13.00 |
| Accurate and complete concepts, Whisper | 15.00 |
| Concept recall (human concepts kept by Whisper) | 98.2% |

## 3. Summary quality

Faithfulness = share of the summary's claims the transcript supports. Concept recall = share of the transcript's concepts the summary keeps. Invented = concepts in the summary that the transcript lacks. Stability compares the Whisper-based and human-based summaries.

| Metric | all (n=2) |
|---|---|
| Faithfulness, human-based summary | 100.0% |
| Faithfulness, Whisper-based summary | 100.0% |
| Unfaithful claims per summary, human-based | 0.00 |
| Unfaithful claims per summary, Whisper-based | 0.00 |
| Concept recall, human-based | 81.2% |
| Concept recall, Whisper-based | 70.0% |
| Invented concepts per summary, human-based | 1.50 |
| Invented concepts per summary, Whisper-based | 0.50 |
| Ungrounded word rate, human-based | 10.5% |
| Ungrounded word rate, Whisper-based | 16.4% |
| Stability: ROUGE-L, human vs Whisper summary | 55.4% |
| Stability: concept Jaccard, human vs Whisper summary | 66.6% |

## 4. Yes/no/maybe comprehension

Does the model answer the same way from the Whisper transcript as from the human one? 'Covered' = only questions whose concepts the speaker actually produced.

| Metric | all (n=2) |
|---|---|
| Agreement, Whisper vs human answers | 100.0% |
| Yes/no flips per recording | 0.00 |
| Accuracy vs key, human transcript | 0.0% |
| Accuracy vs key, Whisper transcript | 0.0% |
| Accuracy vs key (covered questions), human | n/a |
| Accuracy vs key (covered questions), Whisper | n/a |
