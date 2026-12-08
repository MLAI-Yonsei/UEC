# UEC와 같은 데이터에 의료 3개를 추가해 평가하기

[처음으로](../README.md) · [데이터 선정 대조](suite_sources.md) · [임베딩만 추출하기](../embedding_export/README.md)

## 평가 범위

**UEC 논문 Table 1·2·3과 공개 코드의 20개 데이터셋을 그대로 사용하고, MedicalQARetrieval·NFCorpus·BIOSSES만 추가합니다.**

UEC 원본 main과 같은 MTEB 1.38.9를 사용합니다. 기존 X-UEC의 설치 프로필은 `requirements/legacy-x-uec.txt`입니다. 이 과거 실행 경로는 언어나 평가 split을 따로 줄이지 않고 실행하므로, 해당 버전의 공식 언어 subset과 평가 split을 모두 유지합니다. 23개 태스크 이름은 실제로 556개의 언어·split 단위가 됩니다. 현재 Harrier-0.6B의23개 선택 subset baseline과는 다른 실행 경로입니다.

| 구분 | 원래 UEC 데이터셋 | 추가 데이터셋 |
|---|---|---|
| 검색 | SCIDOCS, LegalBenchCorporateLobbying, BelebeleRetrieval, WikipediaRetrievalMultilingual, StackOverflowQA | MedicalQARetrieval, NFCorpus |
| 분류 | FinancialPhrasebankClassification, SwissJudgementClassification, PoemSentimentClassification, MassiveIntentClassification, TweetTopicSingleClassification | 없음 |
| 문장 유사도 | STSBenchmark, FinParaSTS, SICK-R, STS22.v2, SemRel24STS, STS12, STS13, STS14, STS15, STS17 | BIOSSES |

원문과 역할, 질의–문서 정답, 문장 쌍 점수, 분류 정답과 support 선택을 함께 보관합니다. 원래 MTEB의 Swiss·FinPara 내부 표본 선택도 유지합니다. 영어만 선택하거나 임의로 관측 수를 줄이지 않습니다. 분류의 고정된 10회 support 선택은 실제 MTEB 코드와 대조합니다.

기본 결과는 **원래 UEC와 같은 공식 평가 행을 유지**합니다. 불확실성 피팅 문장과 겹치는 항목도 기본 결과에서는 제거하지 않고 `fit_overlap_audits/`에 기록합니다. 별도의 겹침 제외 분석이 필요할 때만 새 출력 폴더와 `--exclude-fit-overlap`을 사용합니다. 이전 6개 pilot 결과의 겹침 제외 정책과 다릅니다.

## UEC에 넣는 입력

문장마다 각 모델에서 두 벡터를 계산합니다. 여기서 **평균 임베딩은 그 문장의 일반 임베딩**을 뜻합니다.

| 모델 | 문장별 평균 | 문장별 출력 분산 | 모델이 공유하는 CAIA 행렬 |
|---|---|---|---|
| Qwen | 1,024차원 | 1,024차원 | 1,024×1,024 |
| Harrier | 640차원 | 640차원 | 640×1,024 |
| GTE | 768차원 | 768차원 | 768×1,024 |

각 문장의 평균·분산과 ID 순서를 맞춰 저장합니다. UEC 계산부는 평균을 공통 1,024차원으로 옮기고, 원래 분산 벡터와 공유 정렬 행렬로 정렬 공분산의 영향을 계산합니다. 비대각 성분도 계산에 포함하며 문장마다 1,024×1,024 행렬을 저장하지 않습니다.

평가 문장에서는 기존에 피팅한 불확실성 정보와 GPA/CAIA 행렬을 재사용합니다. **평가 정답으로 인코더·불확실성·정렬을 다시 피팅하지 않습니다.** 불확실성 계산 방식은 원본 인코더를 고정하기 위해 채택한 frozen-teacher 곡률 근사입니다.

## random seed

| 항목 | seed | 원래 UEC와의 관계 |
|---|---|---|
| MS MARCO·SNLI 피팅 자료 선택 | 2025 | 원래 UEC와 동일하며 선택 문장·순서도 대조 |
| MTEB 평가와 10회 분류 support 선택 | 42 | 원래 MTEB 1.38.9와 동일하며 실제 표본도 대조 |
| CAIA 피팅·진단 문장 분할 | 42 | CAIA에 추가한 설정 |
| frozen-teacher 곡률 probe | Qwen 241241, Harrier 241301, GTE 241128 | 추가 계산의 모델별 고정 난수 |

곡률 계산의 배치 순서는 seed 2025로 고정합니다. 위의 추가 probe 난수까지 원래 UEC-LA와 같은 계산이라는 뜻은 아닙니다. 평가 단계에서는 피팅한 Gaussian과 행렬을 그대로 읽고, 평가 정답으로 seed나 설정을 고르지 않습니다.

## 실행

먼저 [README의 1·2단계](../README.md)로 전체 불확실성 피팅과 GPA/CAIA 정렬을 끝냅니다. 작업 폴더가 `/data2/xuec-full`이고 결과에 `alignment_ready_for_handoff=true`가 있어야 합니다. 기존에 끝낸 작업 폴더를 그대로 사용할 수 있습니다.

저장소의 최상위 `UEC` 폴더에서 실행합니다.

```bash
source .venv-xuec/bin/activate

OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
python exp_mteb/run_uec.py --x-uec \
  --fit-work /data2/xuec-full \
  --output /data2/xuec-uec-evaluation \
  --gpus 1 2
```

`--gpus`에는 현재 비어 있는 물리 GPU 번호를 넣습니다. 이 명령은 다음 일을 수행합니다.

1. UEC의 20개와 추가 의료 3개의 공식 평가 자료를 준비합니다.
2. 모든 평가 문장의 평균·분산을 계산합니다. 같은 원문·모델·prompt는 인코딩을 공유하고 원래 문장 ID와 정답 관계는 유지합니다.
3. 원본 모델, 정렬한 개별 모델, 균등 결합, UEC 결합을 같은 입력에서 평가합니다.
4. 언어·split별 결과와 데이터셋별 집계표를 저장합니다.

프로그램은 23개 전체를 기본으로 선택합니다. `--tasks BIOSSES` 같은 명시적 선택은 해당 태스크만 실행하는 기능이며 전체 평가 완료로 표시하지 않습니다. 다운로드가 끝난 캐시에서는 `--offline`을 추가할 수 있습니다. 기존 UEC 실행 경로는 `--x-uec`를 붙이지 않은 원래 명령으로 사용할 수 있습니다.

### 대규모 GTE 분산 계산의 정밀도 선택

기본값은 float64입니다. 같은 분산 식을 더 빠르게 계산하려면 `--gte-variance-dtype float32`를 명시할 수 있습니다. **평균 임베딩은 계속 float64로 계산하고 평균·분산 파일도 float64로 저장**합니다. GTE 분산 식 내부의 연산 정밀도만 바뀌며, CAIA 행렬이나 피팅한 Gaussian은 재학습하지 않습니다.

float32 모드는 TF32를 끄고, 매 chunk의 처음·중간·마지막·가장 긴 문장에서 float64 결과와 비교합니다. 허용 오차는 `1e-12 + 5e-6 * abs(float64 기준값)`으로 고정합니다. 검산에 실패하거나 잘못된 분산이 나오면 그 chunk 전체를 float64로 다시 계산합니다. 실제 계산 정밀도, 검산 위치와 오차, 대체 여부를 저장합니다. 모든 행에 float64와의 비트 일치를 보장하는 옵션은 아닙니다.

[실제 문장 12개 비교](../artifacts/full_suite_20261128/precision_option_validation.json)에서는 평균이 동일했고 분산의 최대 상대 오차는 약 4.80e-7이었습니다. 전체 자료를 위한 입력 풀은 모델별 약 95만 문장이며, 평균·분산 파일만 약 34.6 GiB입니다. 재개용 chunk와 예측 결과 공간도 추가로 필요합니다.

## 저장 파일과 재개

```text
xuec-uec-evaluation/
├── pipeline_request.json         # 선택한 범위와 고정 설정
├── pipeline_status.json          # 현재 단계와 완료/실패 상태
├── sources/tasks/                # 원문·역할·정답·출처
├── inputs/
│   ├── rows/                     # 중복 인코딩을 줄인 문장 입력
│   ├── indices/                  # 원래 문장 순서로 돌려놓는 인덱스
│   ├── encoded/                  # 모델별 mean/variance/독립 ID
│   └── pool_index.json
├── fit_overlap_audits/           # 피팅 문장과의 겹침 기록
├── evaluation/                  # 언어·split별 13개 조건의 결과
├── summary.csv                   # 언어 subset 평균, split별 전체 지표
├── results.md                    # 데이터셋별 대표 지표 표
└── logs/                         # 입력 추출 진행·실패 로그
```

중단되면 **같은 소스 코드와 같은 명령**으로 재실행합니다. 완료한 입력 chunk와 평가 조건은 해시를 확인해 재사용합니다. 설정이나 입력이 달라지면 새 출력 폴더를 사용합니다. `--stage prepare`, `--stage extract`, `--stage evaluate`로 필요한 단계만 실행할 수도 있습니다.

`pipeline_status.json`의 `requested_scope_complete`는 선택한 요청 범위의 완료 여부입니다. `full_evaluation_complete`는 기본 23개·556개 평가 단위가 모두 끝난 경우에만 참입니다. 실행 중에는 미완료 데이터를 결과 표에 `진행 중`으로 표시합니다.

## 어떤 성능을 비교하나요?

총 13개 조건을 평가합니다. 원본 세 모델, GPA 변환 후 세 모델, CAIA 변환 후 세 모델, GPA/CAIA 균등 결합 두 개, GPA/CAIA UEC 결합 두 개입니다.

- 검색: NDCG@10, Recall@10·100, MAP@10, MRR@10, 정의 가능한 질의의 top-10 AUROC.
- 문장 유사도: Spearman·Pearson 상관.
- 분류: 고정된 10회 support 선택으로 accuracy·macro F1·정의 가능한 AUROC.

언어 subset에는 같은 비중을 주고 validation과 test 결과를 따로 제공합니다. 분류는 불확실성으로 가중치를 정한 결합 평균을 기존 분류기 프로토콜에 넣습니다. 문장 쌍 점수의 분산 보정은 검색과 문장 유사도에서 적용합니다.

## UEC 계산식과 기존 코드의 관계

새 연결 경로의 가중치는 논문 식의 `softmax(-분산의 합 / T)`입니다. T=1.8과 beta=0.01을 평가 전에 고정합니다. 결합 평균을 단위 길이로 만들 때 공분산도 같은 배율의 제곱으로 조정하고, 전체 공분산의 내적 분산을 포함한 논문 점수 식을 계산합니다. 작은 dense 기준과 최종 점수까지 검산하는 테스트가 있습니다.

기존 `exp_mteb/run_uec.py`에는 좌표별 역분산 가중치와 다른 점수 분모가 들어 있습니다. `--x-uec` 경로는 논문 식과 CAIA 전체 공분산 계산을 연결한 구현입니다. **평가 데이터는 원래 UEC와 맞추되, 현재의 Qwen·Harrier·GTE 및 frozen-teacher 불확실성으로 수행한 새 실험**입니다. 원래 논문의 BGE/E5/GTE 실험 수치를 그대로 재현했다는 의미는 아닙니다.
