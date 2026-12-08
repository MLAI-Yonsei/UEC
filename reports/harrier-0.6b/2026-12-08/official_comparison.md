# Completed 23-subset Harrier 0.6B: official result comparison

All 23 configured task/subset/split records were found in the official Harrier revision directory, including the full Belebele JSON. All 47 primary metric cells and 14 supplementary retrieval cells are available. Official source snapshots match their GitHub blob SHA and byte size.

**These are descriptive comparisons, not verified equivalent-protocol reproductions.** Local MTEB is 1.38.9; official selected files use 2.3.0 (20 tasks), 2.26.11 (MedicalQA and NFCorpus), or 2.26.20 (BIOSSES). Seventeen tasks share their dataset revision; six differ. Equal dataset revision does not establish identical loaded rows, encoder settings, support draws, evaluator code, or numeric precision.

All table entries are **official ×100 → local ×100 (local − official, percentage points)**. Tables use four decimals; CSV/JSON retain raw precision. `V` = same dataset revision, version/protocol still unverified. `D` = different dataset revision, descriptive delta only. No overall 23-task mean is computed.

## Selected metrics

### Retrieval

| Task | Subset / split | nDCG@10 | Recall@100 | max nAUC nDCG@10 | Revision |
|---|---|---|---|---|---|
| SCIDOCS | default / test | 23.3650 → 23.6510 (+0.2860) | 53.5980 → 54.1030 (+0.5050) | 34.1509 → 34.3509 (+0.2000) | V |
| LegalBenchCorporateLobbying | default / test | 94.2470 → 94.4560 (+0.2090) | 100.0000 → 100.0000 (+0.0000) | 47.5355 → 44.3470 (-3.1885) | V |
| BelebeleRetrieval | eng_Latn-eng_Latn / test | 96.2680 → 96.3090 (+0.0410) | 99.6670 → 99.6670 (+0.0000) | 81.8937 → 82.2546 (+0.3609) | V |
| WikipediaRetrievalMultilingual | en / test | 92.5750 → 92.6080 (+0.0330) | 99.8670 → 99.8670 (+0.0000) | 54.0077 → 53.3433 (-0.6644) | **D** |
| StackOverflowQA | default / test | 93.6940 → 93.7710 (+0.0770) | 99.2480 → 99.2480 (+0.0000) | 87.0931 → 87.1822 (+0.0891) | V |
| MedicalQARetrieval | default / test | 73.7440 → 73.9270 (+0.1830) | 97.0700 → 97.0700 (+0.0000) | 27.4190 → 27.3889 (-0.0301) | V |
| NFCorpus | default / test | 37.2310 → 37.3920 (+0.1610) | 34.0030 → 33.9910 (-0.0120) | 50.8715 → 50.3371 (-0.5344) | V |

### Classification

| Task | Subset / split | Accuracy | macro F1 | weighted F1 | Revision |
|---|---|---|---|---|---|
| FinancialPhrasebankClassification | default / train | 95.1899 → 95.2076 (+0.0177) | 94.3312 → 94.3469 (+0.0157) | 95.1742 → 95.1944 (+0.0202) | **D** |
| SwissJudgementClassification | fr / test | 73.1299 → 77.0654 (+3.9355) | 65.5391 → 69.7802 (+4.2411) | 75.2829 → 78.8615 (+3.5786) | **D** |
| PoemSentimentClassification | default / test | 83.7500 → 83.6538 (-0.0962) | 79.5085 → 79.4205 (-0.0880) | 84.1856 → 84.0941 (-0.0915) | **D** |
| MassiveIntentClassification | en / validation | 79.9311 → 79.9410 (+0.0099) | 75.0723 → 75.1007 (+0.0284) | 78.1227 → 78.1357 (+0.0130) | V |
| TweetTopicSingleClassification | default / test_2021 | 78.6119 → 78.6178 (+0.0059) | 62.4754 → 62.5580 (+0.0826) | 79.8165 → 79.8558 (+0.0393) | **D** |

### STS

| Task | Subset / split | Cosine Spearman | Revision |
|---|---|---|---|
| STSBenchmark | default / test | 89.3199 → 89.3352 (+0.0153) | V |
| FinParaSTS | default / test | 22.9772 → 22.9478 (-0.0294) | **D** |
| SICK-R | default / test | 83.8217 → 83.8302 (+0.0085) | V |
| STS22.v2 | en / test | 69.5788 → 69.5700 (-0.0088) | V |
| SemRel24STS | eng / test | 83.1812 → 83.1794 (-0.0018) | V |
| STS12 | default / test | 80.9755 → 80.9450 (-0.0305) | V |
| STS13 | default / test | 87.9525 → 87.9449 (-0.0076) | V |
| STS14 | default / test | 84.5685 → 84.5694 (+0.0009) | V |
| STS15 | default / test | 90.1548 → 90.1577 (+0.0029) | V |
| STS17 | en-en / test | 91.3980 → 91.3977 (-0.0003) | V |
| BIOSSES | default / test | 88.2032 → 88.0135 (-0.1897) | V |

## Runtime and batching evidence

All 23 local authoritative requests record actual loaded parameter dtype `torch.bfloat16`, MTEB 1.38.9, Torch 2.5.1, Sentence Transformers 3.3.1, Transformers 4.51.3, Datasets 2.19.0, and NumPy 2.3.1. Their shared dynamic policy caps batches at 512 sentences, 16,384 padded tokens, and 64,000,000 attention-cost units, with padding to a multiple of 8. It sorts stably by token length and restores original output order; the policy preserves native MTEB calls and repeated examples. These caps are policy maxima, not fixed actual batch sizes.

Official `run_settings.jsonl` provides records matching task, subset, split, and recorded MTEB version for only **3/23** selected units:

| Official selected unit | MTEB | Torch | Sentence Transformers | Transformers | Encode batch size |
|---|---|---|---|---|---:|
| MedicalQARetrieval / default / test | 2.26.11 | 2.14.1 | 6.1.0 | 5.20.1 | 16 |
| NFCorpus / default / test | 2.26.11 | 2.14.1 | 6.1.0 | 5.20.1 | 16 |
| BIOSSES / default / test | 2.26.20 | 2.14.1 | 6.1.0 | 5.19.0 | 32 |

No matching run-settings records were found for the other 20 selected units. The MassiveIntent record in that file is `ja` with MTEB 2.18.0 and cannot establish the selected `en/validation` 2.3.0 settings. No matching official record specifies actual weight dtype or this local dynamic policy. Official `model_meta.json` lists `output_dtypes: float32`, but its non-prompt loader kwargs contain no dtype and `experiment_kwargs` is null. That generic model metadata is not evidence that the evaluated model weights or arithmetic used FP32. Official selected-run precision remains unknown. The three matching run-settings records list Flash Attention as null and do not record Datasets/NumPy versions.

## Aggregate coverage and largest differences

Averages below compare the selected rows for one named metric. The two means include the complete selected category; they still mix dataset revisions and versions as indicated. Same-revision metric aggregates are provided separately in `aggregate_summary.json` and remain protocol-unverified.

| Category / main metric | Selected rows | Same revision | Official mean ×100 | Local mean ×100 | Mean delta | Largest absolute primary metric delta |
|---|---:|---:|---:|---:|---:|---|
| Retrieval / nDCG@10 | 7/7 | 6/7 | 73.0177 | 73.1591 | +0.1414 | LegalBenchCorporateLobbying / max nAUC nDCG@10: -3.1885 (same revision; V) |
| Classification / Accuracy | 5/5 | 1/5 | 82.1226 | 82.8971 | +0.7746 | SwissJudgementClassification / macro F1: +4.2411 (different revision; D) |
| STS / Cosine Spearman | 11/11 | 10/11 | 79.2847 | 79.2628 | -0.0219 | BIOSSES / Cosine Spearman: -0.1897 (same revision; V) |

## Revision and protocol caveats

| Task with different revision | Official revision | Local revision |
|---|---|---|
| WikipediaRetrievalMultilingual | `5f6c91d21f2f5b9afb663858d19848fbd223c775` | `3b6ea595c94bac3448a2ad167ca2e06abd340d6e` |
| FinancialPhrasebankClassification | `44023d2ee430a3be2d2ee573801616d9e1392fbd` | `1484d06fe7af23030c7c977b12556108d1f67039` |
| SwissJudgementClassification | `2541705ce837c495e85aa3c44b41a92fa4bd12a8` | `29806f87bba4f23d0707d3b6d9ea5432afefbe2f` |
| PoemSentimentClassification | `84af4753ebb04ca836fb54ce89a339839b03b748` | `329d529d875a00c47ec71954a1a96ae167584770` |
| TweetTopicSingleClassification | `b4280e921a2760ce34d2dd80a9e5dc8bcbf61785` | `87b7a0d1c402dbb481db649569c556d9aa27ac05` |
| FinParaSTS | `16d3834e2eb7f9faedbae0cf25df4b0962c97e71` | `e4428e399de70a21b8857464e76f0fe859cabe05` |

Classification uses native `accuracy`, macro `f1`, and `f1_weighted`. Paper AUROC remains unconfirmed, and neither weighted F1 nor AP is labeled AUROC. Local requests audit seed 42, logistic regression, 10 experiments, and 8 support examples per class. Official selected records also store 10 experiments, but their complete run settings and support identities are absent. MTEB 2.3.0 source has the same default classifier and 10×8 counts, while its support sampling recreates `RandomState(seed)` per draw; local 1.38.9 calls global `np.random.shuffle` instead. This is a concrete version-level protocol difference, not evidence of identical support draws. Four classification revisions also differ. Official `run_settings.jsonl` has no matching records for these selected classification units (the Massive record there is Japanese).

Local coverage is retained for every task in `summary.json` (including evaluation row counts, retrieval corpus/query counts, and hashes). Official result JSONs do not supply matching input-coverage hashes. Retrieval max nAUC remains its native metric; the std and diff1 variants are separate supplementary CSV/JSON rows.

Exact legacy STS task files (`STSBenchmark`, `SICK-R`, `STS12`–`STS15`) contain `scores.test/default/cosine_spearman` and matching dataset revisions. They were read directly without substitution. `STSB.json` is Chinese (`cmn-Hans`) with a different dataset revision and was excluded. `STS22.v2/en/test` was used directly; the separately published `STS22` task was excluded. FinParaSTS has the requested test/default record but a different dataset revision.

## Published evidence

- [All 61 metric comparisons](official_comparison.csv)
- [Local native aggregate scores and coverage](summary.json)
- [Category and per-metric aggregates](aggregate_summary.json)
- [Evaluated source hashes and runtime](provenance.json)
- [Official URLs and verified Git blob hashes](official_sources.json)

Raw native artifacts, official snapshots, batch logs, training supports and predictions remain in local runs/results and are excluded from Git.
