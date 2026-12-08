# Harrier-0.6B 단독 평가와 UEC main 대조

## 현재 평가 방식과 완료 상태 (2026-12-08)

현재 검증한 실행기는 `exp_mteb/run_paper.py`입니다. 23개 선택 subset 평가를
완료했으며 업그레이드 환경에서도 23개를 모두 재평가했습니다.
[23개 전체 비교표](../reports/harrier-0.6b/2026-12-08-upgraded/comparison.md)에
기존·새 환경·공개 점수와 실제 확률 기반 AUROC를 보관합니다.
UA 적용 전 단독 baseline이고, 새 LA fitting·UA 학습은 실행하지
않았습니다. 아래의 기존
`run_individual.py` 고정 배치 128·전체 언어 실행과 결과 경로를 구분합니다.
동적 배치가 공개 BIOSSES 점수와의 일치를 보장한다는 뜻은 아닙니다.

사용자가 전달한 lsj9862 `run_native.py`의 규칙은 다음과 같습니다.

- 실제 instruction과 tokenizer truncation을 포함한 토큰 길이로 안정 정렬.
- 최대 512문장에서 시작하고, 가장 긴 토큰 길이를 8의 배수로 올림해 패딩.
- `문장 수 × 패딩 길이 ≤ 16,384`와 `문장 수 × 패딩 길이² ≤ 64,000,000`을 모두 만족할 때까지 문장 수를 정수 절반으로 감소.
- 단일 문장은 예산 검사에서 제외. GPU OOM은 배치를 절반으로 나누어 재시도하고, 단일 문장 OOM은 실패로 기록.
- 4,096은 참조 실행의 저장 chunk 크기이며 physical GPU batch가 아님.

Sentence Transformers의 기본 문자 길이 재정렬을 막아, 실제 forward도
토큰 안정 정렬을 따릅니다. native forward·last-token pooling·L2 정규화와
`auto` dtype은 그대로 사용합니다. 모델은 원본 revision으로 고정하고,
최대 입력 길이를 메모리 때문에 줄이지 않습니다. 검색의 완료 임베딩은 CPU에
모아 전체 출력 tensor가 GPU 메모리를 추가 점유하지 않도록 합니다.

실행 전에 `configs/uec_paper_reporting.json`의 subset과 split을 선택합니다.
native loader 중에는 선택 후에도 다국어 병합 원본을 여는 구현이 있지만,
임베딩 계산과 점수 계산은 선택한 subset에만 수행합니다.

| 데이터셋 | 비교에 사용할 subset / split | 근거 |
| --- | --- | --- |
| Belebele | `eng_Latn-eng_Latn` / test | 공개 GTE 영어 nDCG·Recall와 Table 1 대응 |
| Wikipedia | `en` / test | 공개 GTE 영어 nDCG·Recall·max nAUC와 Table 1 대응 |
| Judgement | `fr` / test | Appendix Table 15 프랑스어 행이 Table 2와 대응 |
| Intent | `en` / validation | 공개 BGE/E5/GTE validation accuracy·macro F1가 Table 2와 대응 |
| SemRel24 | `eng` / test | Appendix Table 16 영어 행이 Table 3와 대응 |
| STS17 | `en-en` / test | 영어 비교 subset. GTE 87.88의 원시 레코드는 아직 미확보 |
| STS22.v2 | `en` / test | 공개 GTE 영어 Spearman 67.6592와 Table 3 대응 |

Poem과 FinPara는 test, Financial은 native train, Topic은 test_2021을 사용합니다.
Financial의 `train`은 MTEB task 정의의 기본값입니다. 클래스당8개(총24개)
support로 분류기를 학습하고 이를 포함한2,264개를 평가하므로 독립 holdout
test 결과로 해석하지 않습니다. Harrier 가중치는 고정하고 분류기만 학습합니다.
나머지는 단일 native test/default를 사용합니다. 각 데이터셋의 source·선택
근거는 설정 파일에 적었습니다. subset을 줄여 실행하면 분류 support의 난수
진행 순서가 전체 언어 실행과 다를 수 있으므로, 원래 native seed 42·10회·
클래스당 최대 8개를 유지하고 실제 support 문장·클래스·예측 확률과
subset/split/trial을 저장합니다. 이 기록을 논문 AUROC라고 임의 해석하지 않습니다.

기존 native STS의 두 encode 호출과 반복 문장은 유지합니다. 참조 270M
실행이 두 문장 열을 합쳐 182개 고유 문장으로 만든 것과 동일한 입력
deduplication을 구현했다고 주장하지 않습니다. 모델과 tokenizer도 다르므로
같은 예산 규칙이어도 실제 배치 구성은 달라질 수 있습니다.

최신 검증 순서는 STS22 영어 OOM 확인 → 같은 정책의 BIOSSES 100쌍을 공개
Spearman 0.882032와 비교 → 23개 재평가입니다. 각 invocation은 새 경로와
source snapshot·해시·배치 로그·선택한 입력 수를 가지며, 이전 결과를
native skip으로 재사용하지 않습니다.

```bash
.venv-harrier-upgraded/bin/python exp_mteb/run_paper.py --check_protocol
.venv-harrier-upgraded/bin/python exp_mteb/run_paper.py --tasks STS22.v2 --gpu_uuid GPU_UUID
.venv-harrier-upgraded/bin/python exp_mteb/run_paper.py --tasks BIOSSES --gpu_uuid GPU_UUID
```

기준 코드는 UEC `main`의
[`1235269c727832a5d17bb1cefba80ce125eb2912`](https://github.com/MLAI-Yonsei/UEC/tree/1235269c727832a5d17bb1cefba80ce125eb2912)입니다.
작업 브랜치는 `X-UEC`입니다. 기존 원격 브랜치의 `x_uec/` 구현과 이력은
보존하지만, 이번 단독 baseline은 그 별도 평가기·앙상블·불확실성 계산을
호출하지 않습니다. 모델은 `microsoft/harrier-oss-v1-0.6b`입니다.

## main과 같은 부분과 변경한 부분

| 항목 | 이 실행기의 설정 | main과의 관계 |
| --- | --- | --- |
| 평가기 | MTEB 1.38.9 | 동일 버전 |
| 모델 생성 | Harrier ID·revision 고정, `dtype=auto` | 새 모델에 필요한 명시적 예외 |
| 배치 크기 | 최대512·16,384 tokens·64M attention cost·pad8 동적 배치 | 사용자 제공 정책 적용 |
| 데이터 분할·언어 subset | native task의 명시적 subset/split을 평가 전에 선택 | 위 표와 `configs/uec_paper_reporting.json` 참고 |
| 분류 | native logistic regression, seed 42, 10회, 클래스당 support 최대 8개 | native 메타데이터에서 확인 |
| 분류 support·shuffle | MTEB 원본 코드 사용 | 재구현하거나 다시 고정하지 않음 |
| 프롬프트 | 공식 Harrier MTEB task instruction, 검색 문서는 instruction 없음 | 새 모델에 필요한 명시적 예외 |
| 유사도 | native 모델/MTEB 동작 | 별도 함수 미지정 |
| 지표 키 | native 출력 그대로 | 이름 변경·지표 대체 없음 |
| `--task all` | 세 범주 모두 실행 | 원본의 `if/elif` 선택 오류 수정 |
| 데이터셋 | 기존 20개 + 의료 3개 | 사용자가 요청한 확장 |
| 캐시·출력 | 실제 경로가 `/data1` 또는 `/data2` 내부 | 사용자 저장 정책 적용 |

이는 **공개 main의 평가기·native 분류기·지표를 유지하고, 비교 대상 subset과
배치 정책은 명시적으로 제한한다**는 뜻입니다. Harrier의
입력 instruction·revision·dtype까지 main의 원시 호출과 같다는 뜻은 아닙니다. 새 모델을
사용하는 실험이고, 논문 표를 만든 모든 실행 조건과 수치가 동일하게
재현되었다는 뜻은 아닙니다. 언어·split을 집계해 논문 표의 평균을 만드는
규칙도 확인 없이 새로 정하지 않습니다.

Harrier의 모델 파일에 정의된 pooling·정규화·길이를 사용합니다.
[공식 모델 카드](https://huggingface.co/microsoft/harrier-oss-v1-0.6b)는
instruction 사용을 요구합니다. 원시 main 호출은 모델의 `sts_query` 등의 키를
MTEB task 키로 해석하지 못해 전체 prompt 설정을 무시하는 로그가 확인됐습니다.
기본 `--encoder_profile auto`는 Harrier에 대해 `harrier_reference`를 선택합니다.
고정된 [공식 결과의 모델 설정](https://github.com/embeddings-benchmark/results/blob/4b7e36baa0062362f27801217cb416dbab4b40f0/results/microsoft__harrier-oss-v1-0.6b/f9b9dc8d367d443f2479d27aa5d8d2850c0774ee/model_meta.json)의
task instruction과 MTEB 2.26.20의 세 task fallback을
`configs/harrier_0_6b_reference_encoding.json`에 보관합니다. 프롬프트는
테스트 점수를 보고 선택하거나 튜닝한 문구가 아닙니다.

`dtype="auto"`를 사용하며 BF16을 하드코딩하지 않습니다. 이전 환경의
Transformers 4.51.3에서는 같은 옵션의 구형 인자명 `torch_dtype="auto"`를
사용했습니다. 현재 검증한 4.57.6에서는 `dtype="auto"`를 사용하며, 둘 다 실제
파라미터가 BF16으로 로딩됐습니다. 실제 선택된 dtype은 실행 요청에 기록합니다.

모델 카드의 generic `sts_query`와 공식 MTEB task wrapper는 문구와 공백이
다릅니다. 현재 기본값은 공개 MTEB 결과와 대조할 task wrapper 기준입니다.
검색 query에만 instruction을 적용하고 문서에는 적용하지 않습니다.
SICK-R은 native 1.38.9의 하이픈 키 파싱 문제를 피하도록 동일 문구의 STS
fallback으로 연결합니다. 23개에 대한 30개 prompt 키가 native 검증을 통과했습니다.

`--encoder_profile main`은 비교용으로 원시 main 모델 생성과 프롬프트 동작을
보존합니다. 같은 `--output_folder`를 주어도 reference 모드는 그 아래
`harrier_reference/`에 저장하여 raw main과 native skip 결과를 공유하지 않습니다.

## 의존성 파일

기본 설치 파일은 저장소 루트의 **`requirements.txt` 하나**입니다. 23개
재평가를 완료한 업그레이드 환경의 주요 패키지 13개를 고정합니다.
전체 83개 패키지는 [실제 환경 기록](../reports/harrier-0.6b/2026-12-08-upgraded/upgraded_packages.json)에
보존하며, [변경 목록](../reports/harrier-0.6b/2026-12-08-upgraded/package_changes.json)에서
기존 환경과 비교할 수 있습니다. MTEB·datasets·NumPy·scikit-learn·SciPy는
기존 실행과 같은 버전입니다.

| 패키지 | main | 이전 Harrier | 현재 Harrier |
| --- | --- | --- | --- |
| Torch | 2.5.1 | 2.5.1 | 2.8.0+cu126 |
| Transformers | 4.49.0 | 4.51.3 | 4.57.6 |
| Sentence Transformers | 3.3.1 | 3.3.1 | 5.2.2 |

PEFT 0.15.2, tokenizers 0.22.2, sympy 1.13.3도 실제 새 환경과 맞춥니다.
CUDA 12.6 빌드는 RTX A6000/driver 535.230.02에서 BF16 SDPA와 실제 23개
평가를 확인했습니다. 설치는 아래의 Torch 선행 설치 순서를 따릅니다.

Harrier-0.6B의 [모델 설정](https://huggingface.co/microsoft/harrier-oss-v1-0.6b/blob/main/config.json)은
`qwen3`인데, [Transformers 4.49.0](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/auto/configuration_auto.py)에는
Qwen3 지원이 없습니다. 따라서 **전체 실행 환경까지 main과 완전히 동일한
상태는 아닙니다.** main이 고정하지 않은 전이 의존성까지 동일하다고 주장하지
않습니다. 단독 평가가 import하지 않는 `laplace`와 `pec`는 설치 대상에서
제외했습니다. LA fitting 환경의 복원·검증은 별도 과제입니다.

main의 원래10개 버전·원본 commit·파일 해시는
[`configs/uec_main_reference.json`](../configs/uec_main_reference.json)에 기록하고
런타임 대조에 사용합니다. 설치용 중복 파일은 두지 않습니다.
테스트 도구는 `requirements-dev.txt`, 과거 X-UEC 환경은
`requirements/legacy-x-uec.txt` 하나로 관리합니다. 기존 환경 파일의 필수 버전은
바꾸지 않았고, 과거 실행 provenance와 source snapshot도 그대로 보존합니다.

`--dry_run`에는 설치된 버전과 요구 버전의 차이가 출력됩니다. 실제 평가
명령은 위 실행용 13개 버전이 맞지 않으면 모델 로딩 전에 중단합니다.
CUDA 빌드 표기(예: `torch 2.8.0+cu126`)는 기본 버전 `2.8.0`으로 비교하고
실제 전체 버전 문자열도 기록합니다. main 원본 버전과 설치된 버전의
차이는 별도 기록합니다. 명시적으로 기존 BGE 등의 모델을 선택하면
Transformers는 main의 4.49.0을 기준으로 검사합니다. `--check_protocol`은 MTEB 1.38.9가
있는 기존 환경으로도 수행할 수 있으며, 그 환경의 버전 차이를 숨기지 않습니다.

## AUC@10과 AUROC

확인한 자료는 [원 논문 Table 1·2와 부록 B.3.3·B.4.3](https://arxiv.org/html/2507.20718v3),
공개 main 실행기, MTEB 1.38.9 평가기입니다.

| 논문 지표 | 확인된 정의·코드 | 현재 처리 |
| --- | --- | --- |
| Table 1 AUC@10 | 질의를 confidence 순으로 제외할 때 nDCG@10–abstention 면적을 baseline/oracle로 정규화 | 새 비교 표는 max를 기본으로, 나머지 2종도 보존 |
| Table 2 AUROC | Appendix는 클래스 분리를 위한 ROC 면적을 설명하지만 native 분류 평가기에는 계산 코드가 없음 | 논문 표의 실제 결과 키 대응은 미확정 |

검색의 native 키는 `nauc_ndcg_at_10_max`, `nauc_ndcg_at_10_std`,
`nauc_ndcg_at_10_diff1`입니다. 12월 8일 공개 GTE 원시 결과를 추가 대조하여
Lobbying 55.0261, Wikipedia 영어 61.5766, StackOverflow 68.2879의
`max` 값이 Table 1과 대응함을 확인했습니다. 이 근거로 새 비교 표는 max를
사용하고, 가장 높은 값을 고르지 않습니다. Belebele 영어 max 87.1864와
논문 86.18의 차이는 남으므로 정확한 전체 표 재현으로 주장하지 않습니다.
음수도 가능한 지표이고, oracle 면적과
baseline 면적이 같으면 native 결과가 정의되지 않을 수 있습니다.
상위 10개 문서의 관련 여부로 계산한 ROC-AUC와도 다릅니다.

[MTEB 1.38.9의 분류 평가기](https://github.com/embeddings-benchmark/mteb/blob/1.38.9/mteb/evaluation/evaluators/ClassificationEvaluator.py)는
accuracy, macro F1, weighted F1, 이진 분류의 AP를 반환합니다. **AP는 AUROC가
아닙니다.** 논문 Table 2의 다중 분류 집계 방식, 누락 클래스 처리, 실제 점수
입력과 구현은 아직 확인하지 못했습니다. 추가로 공개 BGE/E5/GTE의 Poem
test `f1_weighted`가 각각 56.7054/57.3839/53.4078로, 논문의 AUROC
행 56.70/57.38/53.41과 대응하는 단서를 찾았습니다. GTE Intent test의
`f1_weighted` 63.0901도 해당 AUROC 63.09와 대응하지만, 다른 모델까지
모두 같은 대응은 아니어서 단정하지 않습니다. weighted F1를 AUROC로
이름만 바꿔 저장하지 않습니다. 공개 원본 URL과 blob hash는
[결과 보고서](../reports/harrier-0.6b/2026-12-08/README.md)에 보관하고,
원시 소스 스냅샷은 Git에서 제외한 로컬 `runs/`에 유지합니다.

별도 `run_classification_auroc.py`는 확률 기반 macro OvR를 검산하는 진단용이며,
논문 AUROC 구현이라고 확인된 것이 아닙니다. 새 `run_paper.py`는 이 계산을
primary에 넣지 않고 실제 native 분류기의 support·예측 확률만 저장합니다.
논문 Table 1·2의 정확한 지표 재현 여부는 계속 `false`입니다.

현재 [23개 전체 비교표](../reports/harrier-0.6b/2026-12-08-upgraded/comparison.md)는
동일한 native 분류기의 저장된 `predict_proba`에서 실제 AUROC를 후처리해
보고합니다. 이진 분류는 `classes_[1]`을 양성으로, 다중 분류는 클래스별
One-vs-Rest ROC 면적을 단순 평균하고 native 10회 trial을 평균합니다.
Poem test에는 4개 중 1개 클래스, Intent en/validation에는 60개 중 1개 클래스가
없어 전체 클래스 AUROC는 N/A입니다. 표에는 평가에 양성·음성이 모두 있는
관측 클래스만 평균한 AUROC도 별도 행으로 보존합니다. 원래 확률 열을
재정규화하지 않고, 제외 정책과 trial별 클래스 수를
[AUROC 기록](../reports/harrier-0.6b/2026-12-08-upgraded/auroc.json)에 명시합니다.
weighted F1와 AP는 보조 native 지표로 CSV에 남깁니다.

## 23개 데이터셋

| 범주 | main의 기존 데이터셋 | 추가 데이터셋 |
| --- | --- | --- |
| Retrieval (7) | SCIDOCS, LegalBenchCorporateLobbying, BelebeleRetrieval, WikipediaRetrievalMultilingual, StackOverflowQA | MedicalQARetrieval, NFCorpus |
| Classification (5) | FinancialPhrasebankClassification, SwissJudgementClassification, PoemSentimentClassification, MassiveIntentClassification, TweetTopicSingleClassification | 없음 |
| STS (11) | STSBenchmark, FinParaSTS, SICK-R, STS22.v2, SemRel24STS, STS12, STS13, STS14, STS15, STS17 | BIOSSES |

보존한 `run_individual.py`의 MTEB 기본 범위는 언어 subset·split 기준 **556개
평가 단위**입니다. 현재 `run_paper.py`는 설정 파일에서23개 단위를 선택합니다.
기본 범위에서는 Poem과 MASSIVE가 validation·test 둘 다 포함되고,
FinancialPhrasebank의 공식 평가 split은 train입니다. 이 native 정의를
임의로 test로 바꾸지 않습니다.

## 실행과 검증

저장소 루트에서 실행합니다. 다음 설치 명령은 새 전용 환경을 만들며 기존
실험 환경을 바꾸지 않습니다. 설치 전에 저장 경로와 여유 공간을 확인합니다.

```bash
# 프로젝트와 모든 cache/output의 실제 경로를 /data1 또는 /data2에 둡니다.
# 아래 cache 경로는 서버에 맞게 지정합니다. runner는 /home 저장을 거부합니다.
export HF_HOME=/data2/claire/.cache/huggingface
export XDG_CACHE_HOME=/data1/claire/cache
export TMPDIR=/data1/claire/tmp
df -h . "$HF_HOME" "$XDG_CACHE_HOME"
python3.11 -m venv .venv-harrier-upgraded
source .venv-harrier-upgraded/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

이 `.venv-harrier-upgraded`는 **23개 데이터셋 전체에 공통으로 쓰는 환경**입니다.
BIOSSES test 100쌍을 먼저 실행하여 로딩과 평가를 확인한 뒤 같은 환경에서
아래 task별 loop로 전체 평가를 진행합니다. BIOSSES에 맞춰 설정을 튜닝하거나
별도의 환경을 만드는 절차가 아닙니다. 설치 오류가 발생하면
임의의 버전 업그레이드로 넘어가지 말고, 해결한 변경을 별도 기록해야 합니다.

설정만 확인하기:

```bash
python exp_mteb/run_paper.py --dry_run
python exp_mteb/run_paper.py --check_protocol
```

`--dry_run`은 모델·데이터를 로드하지 않고 MTEB도 import하지 않지만,
동적 배치 모듈의 NumPy/Torch 등 실행용 의존성은 필요합니다.
`--check_protocol`은 태스크 메타데이터만 읽으며 모델 가중치나 평가 데이터를
다운로드하지 않습니다. 두 명령 모두 결과 폴더를 만들지 않습니다.

작은 태스크 하나를 먼저 실제 평가하기:

```bash
python exp_mteb/run_paper.py \
  --tasks BIOSSES \
  --gpu_uuid GPU_UUID \
  --output_folder results/harrier-smoke
```

전체23개를 task별 별도 process로 평가하기(Bash). `GPU_UUID`를 실제 GPU UUID로
바꿉니다. Swiss만 scoped NumPy compatibility 진입점을 사용하고, 패키지나
데이터 revision을 바꾸지 않습니다. task별 process는 native seed42의 시작
상태를 유지하며, 여러 task를 한 process에서 실행하는 것과 구분합니다.

```bash
export HARRIER_GPU_UUID=GPU_UUID
while IFS= read -r task; do
  runner=exp_mteb/run_paper.py
  if [[ "$task" == SwissJudgementClassification ]]; then
    runner=exp_mteb/run_paper_numpy_compat.py
  fi
  python "$runner" --tasks "$task" --gpu_uuid "$HARRIER_GPU_UUID" \
    --output_folder "results/harrier-budgeted-paper/$task" || break
done < <(python -c 'import json; print("\n".join(json.load(open("configs/uec_paper_reporting.json"))["tasks"]))')
```

실제 평가에는 모델·데이터 다운로드와 GPU/CPU 계산이 발생합니다. 결과는
native MTEB 구조로 저장하고, 각 실행의 `budgeted_paper/invocation-*/`에
`request.json`, source snapshot, `batches.jsonl`과 분류 예측 audit를 보관합니다.
설정이나 모델 revision이 다른 기존 결과
폴더를 재사용하면 native skip 동작 때문에 결과가 섞일 수 있으므로 새
출력 폴더를 사용합니다. 이 실행기는 native task 결과를 만들며, 별도
embedding-cache wrapper 없이 앙상블용 임베딩 파일이 저장된다고 보장하지 않습니다.

## BIOSSES test 100쌍 실측과 남은 차이

동일한 모델 revision `f9b9dc8d367d443f2479d27aa5d8d2850c0774ee`, 데이터 revision
`d3fb88f8f02e40887cd149695127462bbcf29b4a`로 실행했습니다. 캐시의 실제 test
예제 수 100을 확인했고 모든 실측은 비어 있던 RTX A6000 GPU 0에서 수행했습니다.
각 조건은 새 출력 폴더를 사용하여 native skip 결과를 반복 실행으로 오인하지 않았습니다.

| 조건 | Spearman ×100 | Pearson ×100 |
| --- | ---: | ---: |
| 원시 main 입력, FP32 (2회 동일) | 80.0753 | 83.2296 |
| 공식 MTEB instruction, FP32 | 87.9225 | 88.2204 |
| 공통 실행기 기본값: 공식 task instruction + auto(실제 BF16) | 88.0135 | 88.2299 |
| 모델 카드 generic sts_query + auto(실제 BF16) | 87.1032 | 87.3216 |
| 사용자가 지정한 공식 결과 | 88.2032 | 88.7414 |

공식 결과에 기록된 MTEB 버전은 2.26.20입니다. 모델 config에 기록된
Transformers 4.57.6과 로컬 검산용으로 선택한 Sentence Transformers 5.2.2도
공통 설치와 분리한 진단 경로에서 비교했습니다. 뒤의 두 버전이 공식 결과의
실제 실행 환경이었다고 확인된 것은 아닙니다. task instruction과
batch 128 및 auto(실제 BF16)가 같으면 88.0135로 동일했습니다. 공식 API의
기본 배치를 사용한 대조는 87.9659였습니다. 이 중 높은 점수를 골라 설정한
것이 아니라, 외부 소스가 정한 조건과 main의 batch 128을 각각 확인한 것입니다.

**현재 공통 실행기와 공식 결과는 Spearman ×100 기준 0.1897 차이가 남습니다.**
프롬프트 누락이 큰 차이를 만든 것은 확인했지만, 남은 차이의 원인을 특정하거나
공식 점수와 정확히 재현됐다고 표시하지 않습니다. 공개 결과에는 전체 라이브러리·
하드웨어·실행 인자가 모두 기록돼 있지 않습니다. 원격 세 경로의 과거 결과와도
아직 대조하지 못했습니다.

과거 BIOSSES 실측·환경 기록은 Git에서 제외한 로컬 `runs/harrier-main-setup/`과
`results/harrier-biosses-check-20261207/`에 보관합니다. 이후 동적 배치로23개
평가를 완료했고,50개 실제 분류 trial의 예측과 지표를 검증했습니다.
분류 support 선택은 synthetic 자료로 native
10회·클래스당 8개의 실제 선택 행이 두 encoder profile에서 동일함을 별도로
확인했습니다. 이 확인을 실제 classification AUROC 재현으로 해석하지 않습니다.

## 테스트와 공개 보고서

테스트 도구는 평가 의존성과 분리했습니다. 검증용 환경에서 다음을 실행합니다.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
```

CUDA가 없는 환경에서는 실제 CUDA contract 검사가 skip됩니다. 원시 실행
artifact는 `results/`·`runs/`에 보존하고 Git에서는 제외합니다. 정리된 점수표와
공개 점수 비교, source hash는 `reports/harrier-0.6b/2026-12-08-upgraded/`에 게시합니다.
업그레이드 이전 기록은 `reports/harrier-0.6b/2026-12-08/`에 보존합니다.
실행 후 게시 정리에서는 reporting config의 설명 메타데이터를 실제 사전 subset
선택 동작에 맞게 바로잡았습니다. 모델·프롬프트·task/subset/split·배치 정책은
바꾸지 않았으며, provenance의 source hash는 실행 당시 스냅샷을 가리킵니다.
이미 검증한 로컬 campaign의 보고서를 다시 추출하는 명령은 다음과 같습니다.

```bash
python scripts/export_harrier_report.py \
  --run-dir runs/harrier-budgeted-paper-20261208 \
  --output-dir reports/harrier-0.6b/2026-12-08
```

이 export는 원시 artifact가 있는 환경에서만 가능합니다. Git clone만으로 과거
GPU 실행의 batch log·support/probability를 복원할 수 있다고 주장하지 않습니다.
