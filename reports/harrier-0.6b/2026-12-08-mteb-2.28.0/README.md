# Harrier-0.6B · MTEB 2.28.0 (2026-12-08)

23개 선택 subset/split을 모두 새로 평가했습니다. 데이터 참조가 바뀐 9개를 먼저 실행한 뒤, 나머지 14개도 같은 환경에서 실행했습니다. UA 적용 전 단독 baseline입니다.

- [23개 전체 비교표: 1.38.9 / 2.28.0 / 공개 Harrier](comparison.md)
- [전체 native 지표와 실제 AUROC CSV](comparison.csv)
- [새 native aggregate·입력 coverage](summary.json)
- [실행별 모델·prompt·패키지·source hash](provenance.json)
- [분류 50회 AUROC 및 이전 trial 재검증](auroc.json)
- [전체 검증](verification.json), [nAUC 동점 처리 실증](nauc_tie_audit.json)
- [실제 환경 83개 패키지](packages.json), [변경 목록](package_changes.json)
- [실행 방법](../../../exp_mteb/HARRIER_BASELINE.md)

## 버전과 데이터 참조 재확인

2026-12-08 UTC에 [GitHub 최신 정식 릴리스](https://github.com/embeddings-benchmark/mteb/releases/tag/2.28.0)와 [PyPI](https://pypi.org/project/mteb/2.28.0/)를 확인했습니다. 2.28.0은 2026-12-07 23:11:21 UTC에 공개됐고 prerelease/draft가 아닙니다. 이번 실험은 이 버전으로 고정합니다. 최신판을 매 실행마다 자동 선택하지 않습니다.

공식 wheel SHA256을 확인한 뒤 1.38.9·2.26.20·2.28.0의 선택 23개 task 정의를 추출했습니다. 69개 task source hash를 검증하고 2.28.0 런타임 메타데이터도 대조했습니다. **2.26.20 → 2.28.0은 23/23개 dataset 사전 전체가 동일하며, 1.38.9 → 2.28.0은 9개 참조가 바뀝니다.** 이는 저장소·revision·dataset 옵션의 비교입니다. 소스 참조 변경이 실제 문장·라벨 변경을 뜻하지는 않습니다. 평가 코드와 점수까지 같다는 뜻도 아닙니다.

[태스크별 세 버전의 저장소·revision·소스 hash 및 공식 wheel URL](../../../configs/mteb_2_28_0_reference.json)에 원본을 기록합니다.

| Task | 1.38.9 저장소 | 2.26.20 / 2.28.0 저장소 |
|---|---|---|
| BelebeleRetrieval | facebook/belebele | mteb/belebele |
| WikipediaRetrievalMultilingual | ellamind/wikipedia-2023-11-retrieval-multilingual-queries | mteb/WikipediaRetrievalMultilingual |
| StackOverflowQA | CoIR-Retrieval/stackoverflow-qa | mteb/StackOverflowQA |
| FinancialPhrasebankClassification | takala/financial_phrasebank | mteb/FinancialPhrasebankClassification |
| SwissJudgementClassification | rcds/swiss_judgment_prediction | mteb/SwissJudgementClassification |
| PoemSentimentClassification | google-research-datasets/poem_sentiment | mteb/PoemSentimentClassification |
| TweetTopicSingleClassification | cardiffnlp/tweet_topic_single | mteb/TweetTopicSingleClassification |
| FinParaSTS | TurkuNLP/turku_paraphrase_corpus | mteb/FinParaSTS |
| SemRel24STS | SemRel/SemRel2024 | mteb/SemRel24STS |

## 평가 코드에서 실제로 다른 부분

1.38.9에서 2.28.0으로 옮기며 native `mteb.evaluate`·DataLoader·ResultCache API를 사용합니다. ST wrapper는 입력을 모아 동일한 동적 배치 함수로 넘깁니다. 검색 문서 키는 passage에서 document로 바꾸되 prompt 문자열은 그대로이며 SICK-R fallback도 같은 문자열입니다. 각 호출의 prompt hash, 모든 입력 인덱스의 정확한 1회 처리, 배치 예산을 검증했습니다. 선택 subset/split·모델 revision·auto dtype·tokenizer 길이를 유지했습니다.

분류는 native LogisticRegression, seed 42, 클래스당 최대 8개, 10회입니다. 2.28.0은 10회 support의 합집합을 먼저 임베딩하며, 1.38.9는 각 trial에서 support를 임베딩합니다. 실제 50회 support hash는 전부 이전과 같습니다. 1.38.9의 evaluator도 매 trial에 seed를 재설정하므로 `np.random.shuffle`과 `RandomState`라는 함수명 차이만으로 support가 바뀌었다고 판단할 수 없습니다. 배치 구성과 similarity 구현 등 차이가 있으나 점수 차이의 원인을 하나로 분리한 실험은 하지 않았습니다.

초기 request의 classifier_parameters.random_state=null은 평가 전 생성자 값입니다. 고정된 MTEB 소스가 fit 전에 random_state=task.seed=42를 설정함을 확인했습니다. 원본 request를 수정하지 않고 공개 provenance에 생성자 값과 실제 fit 설정을 구분했습니다. 현재 실행기는 두 설정과 trial별 fitted parameters를 별도로 기록합니다.

특히 Retrieval nAUC는 confidence 동점 그룹의 평균 metric을 쓰도록 달라졌습니다. 공식 함수만 추출해 confidence가 모두 같은 100개 입력의 순서를 뒤집으면 1.38.9는 nAUC +1/−1, 2.26.20과 2.28.0은 모두 약 0입니다. 이 예시는 구현 차이를 보이는 합성 검증이며 이번 실제 데이터 점수 차이의 원인 분석은 아닙니다. 근거는 [함수 hash와 계산값](nauc_tie_audit.json), [2.28.0 소스](https://github.com/embeddings-benchmark/mteb/blob/2.28.0/mteb/_evaluators/retrieval_metrics.py)에 있습니다.

데이터 참조가 같은 나머지 14개도 평가 코드를 통일하기 위해 재실행했습니다. 2.26.20과 2.28.0의 실제 점수가 같다는 결론을 낸 실험은 아닙니다.

## 결과와 검증

주요 47개 셀 중 전체 클래스 AUROC 2개는 양쪽 모두 N/A이고, 수치가 정의된 45개 중 29개가 저장 정밀도에서 같습니다. 16개는 작은 차이가 있습니다. 별도 관측 클래스 AUROC는 주 지표 셀 수에 포함하지 않았습니다.

- STS 11개 cosine Spearman은 모두 이전과 같습니다. STS22 영어 69.5700, BIOSSES 88.0135입니다. 공개 BIOSSES 88.2032의 정확한 재현은 달성하지 못했습니다.
- 분류 Accuracy·macro F1는 새 확률 기록의 예측에서 재계산해 native trial·aggregate와 대조했습니다. AUROC는 새 50회와 이전 50회 모두 클래스별 binary ROC로 교차 검증했습니다.
- 23개 전부 새 결과의 MTEB 버전·task·revision·단일 subset/split을 검증했습니다. Retrieval nDCG@10·Recall@100·nAUC 세 종류, 분류 Accuracy·macro F1, STS cosine Spearman을 필수 확인했습니다.
- 모든 배치의 입력 인덱스·토큰/attention 예산·prompt hash를 확인했습니다. OOM retry는 0회, 최대 PyTorch allocated memory는 2,883,872,256 bytes (약 2.6858 GiB)입니다. 전체 GPU/NVML 메모리 수치가 아닙니다.
- 실제 83개 패키지 중 바뀐 것은 MTEB 1.38.9 → 2.28.0 하나입니다. Torch 2.8.0+cu126·Transformers 4.57.6·Sentence Transformers 5.2.2 등 encoder 패키지는 같습니다.
- 최종 테스트: 새 MTEB 환경 80 passed / 5 skipped, 이전 환경 83 passed / 2 skipped. 버전별 native hook 테스트는 해당 환경에서 실행하며, 의존성 검사도 통과했습니다.
- 이전 실행·게시 자료 59개 hash를 대조해 보존을 확인했습니다. 새 원시 request·probability·학습 문장도 로컬에 보존하며 공개 보고서에는 원문·예측 배열·로컬 파일 경로를 포함하지 않습니다.

분류 AUROC는 predict_proba의 이진 또는 macro OvR 면적을 10회 평균한 값입니다. Poem은 4개 중 3개 클래스, Intent는 60개 중 59개 클래스만 있어 전체 클래스 AUROC는 N/A입니다. 원 확률을 재정규화하지 않고 관측 클래스만 평균한 별도 AUROC를 함께 표기합니다. 원 논문 구현의 multiclass reduction·누락 클래스 정책과 정확히 일치하는지는 미확정입니다. AP나 weighted F1를 AUROC로 바꾸지 않았습니다.

FinancialPhrasebankClassification은 native train에서 support 24개를 포함한 2,264개를 평가합니다. 독립 holdout 결과가 아니며 별도 `.v2` task로 바꾸지 않았습니다. Retrieval AUC@10은 max confidence에 따른 nDCG@10 abstention nAUC로 표기하며 std/diff1도 보존합니다. 논문의 confidence 변형과 정확히 같은지는 미확정입니다.

공개 Harrier 열은 [공식 원본 URL·blob hash를 확보한 이전 스냅샷](../2026-12-08/official_sources.json)의 값입니다. 공개 MTEB 버전은 2.3.0/2.26.11/2.26.20이며 현재 실행과 전체 프로토콜 일치는 확인하지 못했습니다. dataset revision의 일치 여부는 각 task provenance에서 새 revision과 다시 비교했습니다.

## 실행 기록과 코드 보완

각 invocation은 실행 당시 source snapshot과 hash를 갖습니다. 초반 검색 3개는 새 TypedDict에 attribute 접근을 시도한 coverage 기록 코드에서 실패했고, 사전 검증을 고쳐 새 invocation으로 재시도했습니다. 수정은 input_coverage에 한정되며 encoder·분류 sampling·metric 계산은 바뀌지 않았습니다. 성공한 초기 6개는 원래 snapshot을 보존했습니다. [수정 범위와 두 snapshot hash](verification.json)를 기록합니다. 실패 invocation도 로컬에 남깁니다.

최종 코드 리뷰에서 결과 중복 행·누락 지표를 거부하는 검증을 강화하고 classifier seed 기록을 명확히 했습니다. frozen 실행 소스는 덮어쓰지 않았고 완료 결과 전체에 새 검증을 적용했습니다. 따라서 실행 hash와 최종 코드 hash가 다른 이유를 추적할 수 있습니다. 신규 실행은 강화한 검증을 사용합니다.

현재 단독 평가 환경을 기존 LA/ensemble/merging 코드의 MTEB 2 호환성 검증으로 해석하지 않습니다. 새로운 Harrier LA·UA 학습이나 UEC 단계 2/3 평가는 수행하지 않았습니다. [Notion UA 구현과 입력 계약](../../../x_uec/ua/README.md)을 별도로 참고합니다.
