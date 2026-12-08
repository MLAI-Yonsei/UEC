# Harrier-0.6B: MTEB 1.38.9 → 2.28.0 전체 비교표

23개 선택 subset/split을 모두 MTEB 2.28.0으로 새로 평가했습니다. 모든 점수는 ×100이며 Δ는 새 값 − 이전 값입니다. 데이터 참조가 바뀐 9개를 먼저, 나머지 14개를 이어서 실행했습니다.

모델 revision·prompt 문자열·dtype=auto(실제 BF16)·동적 배치 예산·선택 언어/split은 유지했습니다. 실제 패키지 83개 중 MTEB만 변경했습니다. 이전 열은 이미 업그레이드한 encoder 환경의 1.38.9 결과입니다.

분류 AUROC는 같은 native 분류기의 predict_proba에서 계산한 이진 또는 macro OvR AUROC를 10회 평균했습니다. Poem은 4개 중 3개, Intent validation은 60개 중 59개 클래스만 관측되어 전체 클래스 AUROC는 N/A입니다. 별도 관측 클래스 AUROC는 원 확률을 재정규화하지 않고 유효한 클래스만 평균합니다. 원 UEC 논문 구현과의 정확한 일치는 미확정입니다.

Retrieval AUC@10은 ROC AUC가 아니라 nDCG@10 abstention의 normalized AUC이며 여기서는 max 변형입니다. std/diff1도 CSV에 보존합니다. 2.28.0의 confidence 동점 처리는 1.38.9와 다릅니다.

공개 Harrier 열은 [이전에 확보한 공식 결과 스냅샷](../2026-12-08/official_sources.json)의 참고값입니다. 공개 평가는 MTEB 2.3.0/2.26.11/2.26.20이며 현재 실행과 완전한 프로토콜 일치는 확인되지 않았습니다. 같은 AUROC가 공개되어 있지 않아 해당 값은 만들지 않았습니다.

## Retrieval

| Dataset | subset / split | 지표 | 1.38.9 | 2.28.0 | Δ | 공개 Harrier |
|---|---|---|---:|---:|---:|---:|
| SCIDOCS | default / test | nDCG@10 | 23.6510 | 23.6530 | +0.0020 | 23.3650 |
| SCIDOCS | default / test | Recall@100 | 54.1030 | 54.0830 | -0.0200 | 53.5980 |
| SCIDOCS | default / test | AUC@10 (max nAUC) | 34.3509 | 34.3639 | +0.0130 | 34.1509 |
| LegalBenchCorporateLobbying | default / test | nDCG@10 | 94.4560 | 94.4560 | +0.0000 | 94.2470 |
| LegalBenchCorporateLobbying | default / test | Recall@100 | 100.0000 | 100.0000 | +0.0000 | 100.0000 |
| LegalBenchCorporateLobbying | default / test | AUC@10 (max nAUC) | 44.3470 | 44.3470 | +0.0000 | 47.5355 |
| BelebeleRetrieval | eng_Latn-eng_Latn / test | nDCG@10 | 96.3090 | 96.3090 | +0.0000 | 96.2680 |
| BelebeleRetrieval | eng_Latn-eng_Latn / test | Recall@100 | 99.6670 | 99.6670 | +0.0000 | 99.6670 |
| BelebeleRetrieval | eng_Latn-eng_Latn / test | AUC@10 (max nAUC) | 82.2546 | 82.2546 | +0.0000 | 81.8937 |
| WikipediaRetrievalMultilingual | en / test | nDCG@10 | 92.6080 | 92.6080 | +0.0000 | 92.5750 |
| WikipediaRetrievalMultilingual | en / test | Recall@100 | 99.8670 | 99.8670 | +0.0000 | 99.8670 |
| WikipediaRetrievalMultilingual | en / test | AUC@10 (max nAUC) | 53.3433 | 53.3433 | +0.0000 | 54.0077 |
| StackOverflowQA | default / test | nDCG@10 | 93.7710 | 93.7710 | +0.0000 | 93.6940 |
| StackOverflowQA | default / test | Recall@100 | 99.2480 | 99.2480 | +0.0000 | 99.2480 |
| StackOverflowQA | default / test | AUC@10 (max nAUC) | 87.1822 | 87.1822 | +0.0000 | 87.0931 |
| MedicalQARetrieval | default / test | nDCG@10 | 73.9270 | 73.9270 | +0.0000 | 73.7440 |
| MedicalQARetrieval | default / test | Recall@100 | 97.0700 | 97.0700 | +0.0000 | 97.0700 |
| MedicalQARetrieval | default / test | AUC@10 (max nAUC) | 27.3889 | 27.3889 | +0.0000 | 27.4190 |
| NFCorpus | default / test | nDCG@10 | 37.3920 | 37.3940 | +0.0020 | 37.2310 |
| NFCorpus | default / test | Recall@100 | 33.9910 | 33.9910 | +0.0000 | 34.0030 |
| NFCorpus | default / test | AUC@10 (max nAUC) | 50.3371 | 50.3344 | -0.0027 | 50.8715 |

## Classification

| Dataset | subset / split | 지표 | 1.38.9 | 2.28.0 | Δ | 공개 Harrier |
|---|---|---|---:|---:|---:|---:|
| FinancialPhrasebankClassification | default / train | Accuracy | 95.2076 | 95.2120 | +0.0044 | 95.1899 |
| FinancialPhrasebankClassification | default / train | macro F1 | 94.3469 | 94.3516 | +0.0047 | 94.3312 |
| FinancialPhrasebankClassification | default / train | AUROC (전체 클래스) | 99.1050 | 99.1053 | +0.0003 | — |
| FinancialPhrasebankClassification | default / train | AUROC (관측 클래스) | 99.1050 | 99.1053 | +0.0003 | — |
| SwissJudgementClassification | fr / test | Accuracy | 77.0654 | 77.1387 | +0.0733 | 73.1299 |
| SwissJudgementClassification | fr / test | macro F1 | 69.7802 | 69.8398 | +0.0596 | 65.5391 |
| SwissJudgementClassification | fr / test | AUROC (전체 클래스) | 86.1178 | 86.1164 | -0.0014 | — |
| SwissJudgementClassification | fr / test | AUROC (관측 클래스) | 86.1178 | 86.1164 | -0.0014 | — |
| PoemSentimentClassification | default / test | Accuracy | 83.6538 | 83.6538 | +0.0000 | 83.7500 |
| PoemSentimentClassification | default / test | macro F1 | 79.4205 | 79.4205 | +0.0000 | 79.5085 |
| PoemSentimentClassification | default / test | AUROC (전체 클래스) | N/A (class absent) | N/A (class absent) | — | — |
| PoemSentimentClassification | default / test | AUROC (관측 클래스) | 95.6568 | 95.6591 | +0.0024 | — |
| MassiveIntentClassification | en / validation | Accuracy | 79.9410 | 79.9557 | +0.0147 | 79.9311 |
| MassiveIntentClassification | en / validation | macro F1 | 75.1007 | 75.0547 | -0.0460 | 75.0723 |
| MassiveIntentClassification | en / validation | AUROC (전체 클래스) | N/A (class absent) | N/A (class absent) | — | — |
| MassiveIntentClassification | en / validation | AUROC (관측 클래스) | 98.8888 | 98.8889 | +0.0000 | — |
| TweetTopicSingleClassification | default / test_2021 | Accuracy | 78.6178 | 78.5765 | -0.0413 | 78.6119 |
| TweetTopicSingleClassification | default / test_2021 | macro F1 | 62.5580 | 62.4998 | -0.0582 | 62.4754 |
| TweetTopicSingleClassification | default / test_2021 | AUROC (전체 클래스) | 93.4599 | 93.4617 | +0.0019 | — |
| TweetTopicSingleClassification | default / test_2021 | AUROC (관측 클래스) | 93.4599 | 93.4617 | +0.0019 | — |

## STS

| Dataset | subset / split | 지표 | 1.38.9 | 2.28.0 | Δ | 공개 Harrier |
|---|---|---|---:|---:|---:|---:|
| STSBenchmark | default / test | cosine Spearman | 89.3352 | 89.3352 | +0.0000 | 89.3199 |
| FinParaSTS | default / test | cosine Spearman | 22.9478 | 22.9478 | +0.0000 | 22.9772 |
| SICK-R | default / test | cosine Spearman | 83.8302 | 83.8302 | +0.0000 | 83.8217 |
| STS22.v2 | en / test | cosine Spearman | 69.5700 | 69.5700 | +0.0000 | 69.5788 |
| SemRel24STS | eng / test | cosine Spearman | 83.1794 | 83.1794 | +0.0000 | 83.1812 |
| STS12 | default / test | cosine Spearman | 80.9450 | 80.9450 | +0.0000 | 80.9755 |
| STS13 | default / test | cosine Spearman | 87.9449 | 87.9449 | +0.0000 | 87.9525 |
| STS14 | default / test | cosine Spearman | 84.5694 | 84.5694 | +0.0000 | 84.5685 |
| STS15 | default / test | cosine Spearman | 90.1577 | 90.1577 | +0.0000 | 90.1548 |
| STS17 | en-en / test | cosine Spearman | 91.3977 | 91.3977 | +0.0000 | 91.3980 |
| BIOSSES | default / test | cosine Spearman | 88.0135 | 88.0135 | +0.0000 | 88.2032 |

FinancialPhrasebankClassification의 native split은 train 2,264개입니다. 분류기 support 24개를 포함하므로 독립 holdout 성능이 아닙니다. 별도 `.v2` task를 대신 선택하지 않았습니다.

BIOSSES 100쌍의 cosine Spearman은 이전과 같은 88.0135이며 공개 88.2032와 차이가 남습니다. STS22 영어도 69.5700으로 같습니다.

[데이터 참조·평가기 변경 설명](README.md) · [전체 native 지표·AUROC CSV](comparison.csv) · [50회 AUROC 검증](auroc.json) · [출처와 해시](provenance.json) · [검증 요약](verification.json)
