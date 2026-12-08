# Notion UA → UEC fusion and scoring

고정된 **UEC 1단계 native Gaussian**을 입력으로 받아 UA 정렬을 피팅하고,
UEC 2단계 결합과 3단계 점수를 계산합니다. 기존 covariance-root CAIA와 다른
목적함수입니다. 모델·차원·행 순서를 입력 manifest에서 읽고, 기존 공분산
계산부를 재사용합니다. Harrier-0.6B 단독 실행기·결과는 변경하지 않습니다.

## 기준과 구현 범위

- 정렬 명세: [사용자가 지정한 Notion](https://app.notion.com/p/42efcda0d70780729e69cbcbd1a038b4).
  실시간 페이지는 열리지 않아 동일 페이지 ID의 2026-12-06 저장본을 대조했습니다.
  저장본과 참조 코드의 해시는 [sources.json](sources.json)에 있습니다.
- solver 출처: `/data2/claire/UEC/runs/x_uec_original_ef_20261206_post/code/experiment/alignment.py`.
  GPA 초기화·row-Stiefel tangent gradient·Armijo line search·polar retraction을
  포팅하고 중복된 downstream 점수 구현은 가져오지 않았습니다.
- 제공: Gaussian 파일 입출력·검증, UA 피팅/재사용, 결합 feature, 순서 보존 STS
  pair 점수, 전체 query/document block 점수 iterator.
- **모델별 Stage1 posterior fitting/출력 Jacobian producer를 새로 구현한 것은
  아닙니다.** Jina의 올바른 Stage1 Gaussian은 별도 검증이 필요합니다. 기존
  GTE Gaussian을 Jina로 바꾸거나 BF16 평균에 FP32 posterior를 임의 연결하지 않습니다.
- 이 코드는 새로운 23개 X-UEC 실험을 완료했다는 의미가 아닙니다. 기존 23개
  선택 subset/split과 native MTEB evaluator에 연결할 계산 API를 제공합니다.

## 수식과 정책

행 벡터 convention으로 모델별 `R: native_dim × common_dim`, `R R.T=I`입니다.
공통 차원은 최대 native 차원이며 첫 번째 모델을 identity reference로
고정합니다. 예를 들어 Qwen 1024 → Harrier-270M 640 → Jina nano 768 순서가
가능합니다. 모델명이나 차원은 코드에 고정하지 않습니다.

```text
a_m = mu_m R_m
C_m = R_m.T diag(v_m) R_m
t_mn = a_m · a_n
V_mn = a_m C_n a_m.T + a_n C_m a_n.T + trace(C_m C_n)
L_UA = (2/M) sum_i sum_m<n [1 - t_mn/sqrt(1+pi V_mn/8)]

f = sum_m alpha_m a_m
S = sum_m alpha_m^2 C_m
mu_fused = f / ||f||
C_fused = S / ||f||^2
```

UA는 `mu,v`를 고정하고 `R`만 학습합니다. 학습 목적함수에 평가용 beta나
추가 GPA loss는 없습니다. GPA는 초기화입니다. 저장 중복을 줄인 fitting
문장은 `occurrence_indices`로 원래 순서와 빈도에 복원합니다.

| profile | 입력별 가중치 | T | pair score | beta |
|---|---|---:|---|---:|
| `main` (기본) | `softmax(sum_j 1/(v_mj+1e-30)/T)` | 10 | `dot/(1+beta*abs(V)/pi)` | 0 |
| `paper` | `softmax(-sum_j v_mj/T)` | 1.8 | `dot/sqrt(1+pi*beta*V/8)` | .01 |

`main`은 native 분산에서 계수를 계산하여 좌표 회전만으로 계수가 달라지지
않게 합니다. **main의 수식을 full covariance와 서로 다른 차원으로 확장한
경로**이며 원래 실행의 bit-exact 재현을 주장하지 않습니다. 기존 variance
벡터 자체의 norm으로 나누는 동작은 적용하지 않고, Gaussian 전체를 결합
평균의 norm으로 스케일합니다. 수치 계산은 FP64입니다.

`main` 기본 beta=0에서는 3단계 penalty가 꺼집니다. `paper`에서는 trace가
등거리 변환에 불변이므로 같은 native Gaussian/T이면 GPA·UA의 계수는 같습니다.
달라지는 것은 정렬 방향과 cross covariance입니다. 분산에는 alpha의 제곱이
들어가며, `v @ R`이나 정렬 후 대각만으로 full covariance를 대체하지 않습니다.
문장마다 dense D×D covariance를 저장하지 않고 기존 implicit kernel로 계산합니다.

main의 역분산 합은 native 차원 수와 정확한 zero variance 개수에 민감합니다.
특히 마스킹 후 0인 좌표가 많으면 `1e-30` 때문에 특정 모델의 계수가 포화될 수
있습니다. 이를 숨기려고 variance floor나 다른 계수로 바꾸지 않으며, 저장된
`alpha.npy`에서 실제 모델별 기여도를 확인해야 합니다.

## Stage1 입력 계약

인코더의 **최종 pooling과 L2 정규화 이후** 평균과, 같은 출력 함수로 전파한
native 공분산의 대각이 필요합니다. 이 대각 근사에서 이미 버린 상관관계를
UA가 복원하지는 않습니다. Stage1 seed는 main 기준 2025, native 평가 seed는
42로 분리합니다. UA 초기화·solver 자체는 난수를 사용하지 않습니다.

이미 검증한 Stage1 producer에서 다음 API로 파일을 내보냅니다.

```python
from x_uec.ua.artifacts import write_native_bundle

manifest = write_native_bundle(
    "/data2/your_project/runs/stage1_fit",
    means, variances, mean_ids, variance_ids, model_info,
    purpose="alignment_fit", context=fit_context,
    occurrence_indices=original_occurrence_indices,
)
```

각 dict의 키는 동일한 모델 alias입니다. `model_info`의 첫 모델이 최대 차원
reference이며, 각 모델은 다음 필드를 명시합니다.

```python
{
    "model_id": "Qwen/Qwen3-Embedding-0.6B",
    "revision": "고정된 checkpoint commit",
    "adapter_id": "none",  # adapter를 쓰면 실제 task/adapter identity
    "tokenizer_id": "Qwen/Qwen3-Embedding-0.6B",
    "tokenizer_revision": "고정된 tokenizer commit",
    "tokenizer_state_sha256": "실제 tokenizer assets의 SHA256",
    "encoder_state_sha256": "실제 가중치와 adapter 상태의 64자리 SHA256",
    "posterior_sha256": "실제 Stage1 posterior artifact의 SHA256",
    "producer_sha256": "실제 Stage1 producer의 SHA256",
}
```

`context`에는 역할·벤치마크 범위·원문/ID source hash와 모델별 실제 encoding을
명시합니다. 예시의 hash는 해당 producer가 계산한 실제 값으로 채웁니다.

```python
fit_context = {
    "task": "uec_alignment_pairs", "subset": "ms_marco+snli", "split": "train",
    "dataset_revision": "고정된 fitting source revision/선택 기록",
    "source_sha256": "원래 문장·선택 ID·순서에 대한 SHA256",
    "role": "alignment",
    "encoding": {
        alias: {"pooling": "last_valid_token", "actual_dtype": "float32",
                "max_length": 512, "prompt_sha256": "실제 prompt의 SHA256"}
        for alias in model_info
    },
}
```

평가 bundle은 실제 task/subset/split/revision과 `role="query"`, `"document"`,
또는 `"sentences"`를 기록합니다. query와 document는 같은 벤치마크 범위여야
하며, 역할을 뒤집거나 다른 split을 섞으면 오류가 납니다. 모델마다 pooling과
실제 dtype은 fitting Gaussian producer와 같아야 합니다. prompt와 최대 길이는
역할/벤치마크에 맞는 값을 각각 기록합니다.

mean/variance는 같은 shape의 float32 또는 float64, variance는 유한한 0 이상
값입니다. 평균·분산의 독립 ID가 정확히 같은 순서여야 합니다. 모델 간 ID도
같아야 하며 fitting occurrence를 펼치기 전 ID는 고유해야 합니다. 원래
zero variance를 유지합니다. unit norm의 허용 오차 1e-5는 FP32 producer의
FP64 저장을 위한 검증 허용치이며 추가 정규화가 아닙니다.

평가 Gaussian은 같은 API에 `purpose="evaluation"`을 지정하고 occurrence를
생략합니다. 모델 revision·adapter·가중치·posterior·producer identity가 fitting과
다르면 정렬을 재사용하지 못합니다. **Jina의 task adapter가 바뀌면 같은
인코더/posterior라고 간주하지 않습니다.** fitting 데이터 선택의 진실성은
Stage1 producer의 책임이며 manifest 목적 필드만으로 데이터 누출 부재를
증명하지 않습니다. 평가 문장을 alignment fitting에 넣으면 안 됩니다.

## 실행

저장소 루트에서, 현재 root requirements 환경의 Python을 사용합니다.
기존 `exp_mteb/run_uec.py --x-uec`는 과거 CAIA 경로입니다. 아래 명령이
새 Notion UA의 진입점입니다.

```bash
python -m x_uec.ua fit \
  --input-manifest /data2/your_project/runs/stage1_fit/manifest.json \
  --output /data2/your_project/runs/ua_alignment --device cpu

python -m x_uec.ua transform \
  --input-manifest /data2/your_project/runs/classification_native/manifest.json \
  --alignment /data2/your_project/runs/ua_alignment \
  --output /data2/your_project/runs/classification_fused --profile main

python -m x_uec.ua score-pairs \
  --input-manifest /data2/your_project/runs/sts_native/manifest.json \
  --alignment /data2/your_project/runs/ua_alignment \
  --pairs /data2/your_project/runs/sts_pairs.npy \
  --output /data2/your_project/runs/sts_scores --profile main
```

`fit`의 `--solver`는 선택 JSON 파일이며 `mean_gpa`·`uncertainty` 섹션만
허용합니다. 실제 기본값은 결과 manifest에 펼쳐 기록합니다. 최대 반복·line
search 실패로 끝나면 수렴으로 표시하지 않고, accepted manifest를 만들지
않습니다. relative-improvement 종료는 gradient tolerance 만족이나 전역
최적해 보장이 아닙니다. 실패 폴더의 로그를 보존하고 새 폴더에서 재시도합니다.
완료한 동일 입력·solver의 fit은 checksum 검증 후 재사용합니다.

`transform`은 분류 feature용 `mean.npy`, `alpha.npy`, `ids.npy`를 저장합니다.
native logistic regression의 support sampling·seed·metric은 바꾸지 않으며
pairwise score를 분류기에 적용하지 않습니다. AUROC는 기존 보고서와 같이
실제 `predict_proba`에서 계산하고 누락 클래스 정책을 명시해야 합니다.

`score-pairs`의 입력은 evaluation row를 가리키는 정수 N×2 배열입니다.
순서·반복 pair를 보존하고 `score.npy`, `dot_mean.npy`, `dot_variance.npy`를
저장합니다. Retrieval은 아래 iterator의 모든 block을 native evaluator로
연결합니다. 점수를 임의로 embedding cosine으로 대체하지 않습니다.

```python
from x_uec.ua.pipeline import load_alignment, load_native_bundle, iter_score_blocks

alignment = load_alignment("/data2/your_project/runs/ua_alignment")
query = load_native_bundle("/data2/your_project/runs/query_native/manifest.json", purpose="evaluation")
corpus = load_native_bundle("/data2/your_project/runs/corpus_native/manifest.json", purpose="evaluation")
for qs, ds, values in iter_score_blocks(query, corpus, alignment, profile="main"):
    scores = values["score"]  # 모든 query/corpus block을 처리하며 샘플링하지 않습니다.
    # qs/ds의 원래 IDs에 대응시켜 native evaluator에 전달합니다.
```

큰 실험은 block 크기·메모리·시간을 먼저 확인해야 합니다. full-covariance
점수는 일반 cosine보다 비싸며, 현재 코드는 계산 정확성과 입력 바인딩을
검증한 구현입니다. 새 모델의 실제 Stage1 및 23개 전체 X-UEC 실행 시간을
실측했다고 주장하지 않습니다.

## 검증 범위

새 UA 테스트 30개는 literal dense covariance transport, autograd finite-difference
gradient, microbatch tail, zero covariance, 수렴 실패, 입력/adapter/tokenizer/역할·split
검증, 저장 파일 충돌과 입력 변경 감지, CLI fit→transform→score-pairs를 확인합니다.
전체 회귀 검사는 309개 통과·2개 skip이었습니다. 실제 모델의 새 Stage1 출력이나
23개 X-UEC 성능을 검증한 숫자는 아닙니다.
