# Harrier-0.6B: 23개 전체 비교표

모든 값은 ×100입니다. 기존 환경과 업그레이드 환경은 동일한 모델 revision·subset·split·seed·prompt·동적 배치·MTEB 1.38.9를 사용했습니다.

기존: Torch 2.5.1 / Transformers 4.51.3 / Sentence Transformers 3.3.1. 새 환경: Torch 2.8.0+cu126 / Transformers 4.57.6 / Sentence Transformers 5.2.2. dtype 요청은 auto, 실제 로딩은 BF16입니다.

분류의 세 번째 지표는 저장된 predict_proba로 계산한 실제 AUROC입니다. 이진 분류는 classes_[1]의 확률, 다중 분류는 모든 클래스의 One-vs-Rest ROC 면적을 단순 평균합니다. 각 native trial에서 계산한 뒤 10회 평균합니다. 평가에서 클래스가 누락되면 전체 클래스 AUROC는 undefined입니다.

Poem test는 4개 중 3개 클래스만, Intent en/validation은 60개 중 59개 클래스만 등장합니다. 전체 클래스 AUROC는 이 두 데이터셋에서 N/A입니다. 별도 행의 observed classes AUROC는 양성·음성이 모두 존재하는 클래스의 ROC 면적만 평균하며 원래 확률 열을 재정규화하지 않습니다. 이는 명시적으로 다른 집계이고 논문 정의와의 일치는 미확정입니다.

이 AUROC 집계가 원 UEC 논문의 Table 2와 정확히 같은 구현인지는 미확정입니다. 공개 Harrier 원시 결과에는 이 AUROC가 없어 —로 표시했습니다. weighted F1나 AP를 AUROC로 바꾸지 않았습니다.

공개 결과는 이전에 검증한 스냅샷입니다. 6개 데이터셋의 revision과 공개 MTEB 버전이 달라 공개 점수와의 차이는 참고 비교입니다. [공식 원본 URL·blob hash](../2026-12-08/official_sources.json)를 보존합니다.

## Retrieval

| Dataset | subset / split | 지표 | 기존 환경 | 새 환경 | 공개 Harrier |
|---|---|---|---:|---:|---:|
| SCIDOCS | default / test | nDCG@10 | 23.6510 | 23.6510 | 23.3650 |
| SCIDOCS | default / test | Recall@100 | 54.1030 | 54.1030 | 53.5980 |
| SCIDOCS | default / test | AUC@10 (max nAUC) | 34.3509 | 34.3509 | 34.1509 |
| LegalBenchCorporateLobbying | default / test | nDCG@10 | 94.4560 | 94.4560 | 94.2470 |
| LegalBenchCorporateLobbying | default / test | Recall@100 | 100.0000 | 100.0000 | 100.0000 |
| LegalBenchCorporateLobbying | default / test | AUC@10 (max nAUC) | 44.3470 | 44.3470 | 47.5355 |
| BelebeleRetrieval | eng_Latn-eng_Latn / test | nDCG@10 | 96.3090 | 96.3090 | 96.2680 |
| BelebeleRetrieval | eng_Latn-eng_Latn / test | Recall@100 | 99.6670 | 99.6670 | 99.6670 |
| BelebeleRetrieval | eng_Latn-eng_Latn / test | AUC@10 (max nAUC) | 82.2546 | 82.2546 | 81.8937 |
| WikipediaRetrievalMultilingual | en / test | nDCG@10 | 92.6080 | 92.6080 | 92.5750 |
| WikipediaRetrievalMultilingual | en / test | Recall@100 | 99.8670 | 99.8670 | 99.8670 |
| WikipediaRetrievalMultilingual | en / test | AUC@10 (max nAUC) | 53.3433 | 53.3433 | 54.0077 |
| StackOverflowQA | default / test | nDCG@10 | 93.7710 | 93.7710 | 93.6940 |
| StackOverflowQA | default / test | Recall@100 | 99.2480 | 99.2480 | 99.2480 |
| StackOverflowQA | default / test | AUC@10 (max nAUC) | 87.1822 | 87.1822 | 87.0931 |
| MedicalQARetrieval | default / test | nDCG@10 | 73.9270 | 73.9270 | 73.7440 |
| MedicalQARetrieval | default / test | Recall@100 | 97.0700 | 97.0700 | 97.0700 |
| MedicalQARetrieval | default / test | AUC@10 (max nAUC) | 27.3889 | 27.3889 | 27.4190 |
| NFCorpus | default / test | nDCG@10 | 37.3920 | 37.3920 | 37.2310 |
| NFCorpus | default / test | Recall@100 | 33.9910 | 33.9910 | 34.0030 |
| NFCorpus | default / test | AUC@10 (max nAUC) | 50.3371 | 50.3371 | 50.8715 |

## Classification

| Dataset | subset / split | 지표 | 기존 환경 | 새 환경 | 공개 Harrier |
|---|---|---|---:|---:|---:|
| FinancialPhrasebankClassification | default / train | Accuracy | 95.2076 | 95.2076 | 95.1899 |
| FinancialPhrasebankClassification | default / train | macro F1 | 94.3469 | 94.3469 | 94.3312 |
| FinancialPhrasebankClassification | default / train | AUROC (전체 클래스) | 99.1050 | 99.1050 | — |
| FinancialPhrasebankClassification | default / train | AUROC (관측 클래스) | 99.1050 | 99.1050 | — |
| SwissJudgementClassification | fr / test | Accuracy | 77.0654 | 77.0654 | 73.1299 |
| SwissJudgementClassification | fr / test | macro F1 | 69.7802 | 69.7802 | 65.5391 |
| SwissJudgementClassification | fr / test | AUROC (전체 클래스) | 86.1178 | 86.1178 | — |
| SwissJudgementClassification | fr / test | AUROC (관측 클래스) | 86.1178 | 86.1178 | — |
| PoemSentimentClassification | default / test | Accuracy | 83.6538 | 83.6538 | 83.7500 |
| PoemSentimentClassification | default / test | macro F1 | 79.4205 | 79.4205 | 79.5085 |
| PoemSentimentClassification | default / test | AUROC (전체 클래스) | N/A (class absent) | N/A (class absent) | — |
| PoemSentimentClassification | default / test | AUROC (관측 클래스) | 95.6568 | 95.6568 | — |
| MassiveIntentClassification | en / validation | Accuracy | 79.9410 | 79.9410 | 79.9311 |
| MassiveIntentClassification | en / validation | macro F1 | 75.1007 | 75.1007 | 75.0723 |
| MassiveIntentClassification | en / validation | AUROC (전체 클래스) | N/A (class absent) | N/A (class absent) | — |
| MassiveIntentClassification | en / validation | AUROC (관측 클래스) | 98.8888 | 98.8888 | — |
| TweetTopicSingleClassification | default / test_2021 | Accuracy | 78.6178 | 78.6178 | 78.6119 |
| TweetTopicSingleClassification | default / test_2021 | macro F1 | 62.5580 | 62.5580 | 62.4754 |
| TweetTopicSingleClassification | default / test_2021 | AUROC (전체 클래스) | 93.4599 | 93.4599 | — |
| TweetTopicSingleClassification | default / test_2021 | AUROC (관측 클래스) | 93.4599 | 93.4599 | — |

## STS

| Dataset | subset / split | 지표 | 기존 환경 | 새 환경 | 공개 Harrier |
|---|---|---|---:|---:|---:|
| STSBenchmark | default / test | Spearman | 89.3352 | 89.3352 | 89.3199 |
| FinParaSTS | default / test | Spearman | 22.9478 | 22.9478 | 22.9772 |
| SICK-R | default / test | Spearman | 83.8302 | 83.8302 | 83.8217 |
| STS22.v2 | en / test | Spearman | 69.5700 | 69.5700 | 69.5788 |
| SemRel24STS | eng / test | Spearman | 83.1794 | 83.1794 | 83.1812 |
| STS12 | default / test | Spearman | 80.9450 | 80.9450 | 80.9755 |
| STS13 | default / test | Spearman | 87.9449 | 87.9449 | 87.9525 |
| STS14 | default / test | Spearman | 84.5694 | 84.5694 | 84.5685 |
| STS15 | default / test | Spearman | 90.1577 | 90.1577 | 90.1548 |
| STS17 | en-en / test | Spearman | 91.3977 | 91.3977 | 91.3980 |
| BIOSSES | default / test | Spearman | 88.0135 | 88.0135 | 88.2032 |

## 검증

23개 선택 단위 완료. 분류 5개 × 10회에서 실제 학습 support와 평가 label/class 순서를 확인했고, 저장된 예측에서 Accuracy·macro F1를 재계산해 native 값과 대조했습니다. AUROC는 클래스별 이진 ROC 계산으로도 교차 확인했습니다.

기존 native 지표 1,108개는 저장된 정밀도에서 모두 동일합니다. 전체 클래스 AUROC로 교체한 주요 지표 47개 중 45개 수치는 동일하고, Poem·Intent AUROC 2개는 양쪽 모두 N/A입니다. 별도 관측 클래스 AUROC 5개도 양쪽 환경에서 동일합니다.

최대 PyTorch allocated memory는 3.3005 → 2.6858 GiB, OOM retry는 0회입니다. 전체 GPU 점유량/NVML 메모리를 뜻하지 않습니다.

FinancialPhrasebank는 native train 2,264개에서 평가하며 24개 support가 포함됩니다. BIOSSES 100쌍의 Spearman은 88.0135로 공개 88.2032와 차이가 남습니다.

[전체 지표 CSV](comparison.csv) · [AUROC 정의·trial별 계산 근거](auroc.json) · [실행 출처·해시](provenance.json) · [패키지 변경](package_changes.json)
