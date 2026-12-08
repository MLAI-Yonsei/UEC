# Harrier-0.6B: 23 selected-subset evaluation (2026-12-08)

Harrier-0.6B 단독 baseline 23/23 완료. 새 LA fitting·UA 학습·UEC 2/3단계 평가는 실행하지 않았습니다.

모델 revision은 `f9b9dc8d367d443f2479d27aa5d8d2850c0774ee`, MTEB는 1.38.9입니다. dtype 요청은 auto, 실제 로딩은 BF16이며 512문장/16,384 padded tokens/64,000,000 attention cost/pad8 동적 배치를 사용했습니다.

## 결과

- [Retrieval](table_01_retrieval.md)
- [Classification](table_02_classification.md)
- [STS](table_03_sts.md)
- [Medical](table_04_medical.md)
- [공개 Harrier 결과와 동일 subset/split 비교](official_comparison.md)
- [전체 native aggregate metrics CSV](metrics.csv)

AUC@10은 `nauc_ndcg_at_10_max`입니다. 논문 classification AUROC의 구현 대응은 미확정이며 weighted F1/AP를 AUROC로 바꾸지 않았습니다. FinancialPhrasebank는 MTEB native train 평가입니다. 클래스당 8개 support(총24개)로 분류기를 학습하고 이를 포함한2,264개를 평가하므로 독립 holdout test로 해석하지 않습니다.

공개 결과와 데이터 revision 17개 일치/6개 불일치, MTEB 버전은 모두 다릅니다. BIOSSES Spearman은 이번88.0135/공개88.2032이며 정확한 재현은 주장하지 않습니다. Swiss는 패키지·데이터 revision 변경 없이 scoped datasets/NumPy compatibility shim으로 재시도했습니다.

## 검증과 재실행

23개 선택 단위,50개 분류 trial의 저장된 예측/지표,물리 배치 예산과 입력 coverage를 확인했습니다. 최종 실행의 OOM retry는0회입니다. 실행 당시 source hash와 runtime은 [provenance](provenance.json)에 보존했습니다. 문서 정리는 실행 후에 이루어졌습니다.

실행법은 [Harrier 안내](../../../exp_mteb/HARRIER_BASELINE.md), UA 검토는 [통합 검토 문서](../../../docs/UEC_UA_INTEGRATION_REVIEW.md)를 보세요.
