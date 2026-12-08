# UEC 1단계 → UA 정렬 → UEC 2단계 → UEC 3단계 검토

작성일: 2026-12-08. 범위는 코드·수식 검토와 구현 수정 제안입니다. 이 문서를
작성하면서 새로운 LA 피팅이나 UA 학습을 실행하지 않았습니다. Harrier-0.6B의
23개 선택 subset 단독 평가는 별도로 완료했습니다.

후속 구현은 [Notion UA 모듈](../x_uec/ua/README.md)에 있습니다. 고정된 Stage1
Gaussian의 입력 검증·정렬·2/3단계 계산을 제공하며, 모델별 새 Stage1 producer나
새 23개 X-UEC 전체 평가를 완료했다는 뜻은 아닙니다.

핵심은 **평균과 공분산을 같은 좌표계로 옮기는 것**입니다. UA를 넣는 순서는
타당하지만, main의 대각 분산 전용 2·3단계를 그대로 연결하면 안 됩니다.
또한 공개 main과 `/data2/claire/UEC` 참조 구현은 결합 가중치와 최종 점수
수식부터 다릅니다. 정렬 효과와 수식 변경 효과를 분리해 평가해야 합니다.

## 1. 대조한 코드

공개 기준은 [UEC main의 고정 commit 1235269c](https://github.com/MLAI-Yonsei/UEC/tree/1235269c727832a5d17bb1cefba80ce125eb2912)입니다.
주요 파일은 [fit_la.py](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/exp_mteb/fit_la.py), [run_uec.py](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/exp_mteb/run_uec.py),
[uec.py](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/uec.py)입니다.

실제 UA 참조는 다음 frozen source와 이에 대응하는
`/data2/claire/UEC/.worktrees/x-uec-ef-ggn/` 구현입니다. 주요 파일의 SHA256이
대응 worktree와 동일함을 대조했습니다.

- UA 목적함수와 solver (`LOCAL_UA_SOURCE/experiment/alignment.py:19`)
- Stage1→UA→평가 연결 (`LOCAL_UA_SOURCE/post_uec/pipeline.py:39`)
- 정렬된 Gaussian의 결합·점수 (`LOCAL_UA_SOURCE/x_uec/tools/uec_bridge.py:1`)
- 공분산의 dense oracle과 implicit 계산 (`LOCAL_UA_SOURCE/x_uec/covariance_ops.py:99`)

`/data2/claire/UEC/uec_experiment/alignment.py`는 평균 기반 OP/LS 구현입니다.
이번 UA의 출처는 위 `experiment/alignment.py`입니다. OP/LS, GPA, UA,
covariance-root CAIA를 같은 정렬이라고 부르지 않습니다.

외부 frozen source를 `LOCAL_UA_SOURCE`라고 표기합니다. 이 소스의 파일·줄
참조는 로컬 감사 위치이며 이번 게시물에는 포함하지 않았습니다. 기존 공개
`x_uec/`의 CAIA 코드를 이 UA 구현과 동일하다고 해석하지 않습니다.

## 2. 단계별 역할과 입출력

```mermaid
flowchart LR
    A[고정된 각 임베딩 모델] --> B[UEC 1단계: LA posterior와 입력별 Gaussian]
    B --> C[UA: 같은 입력의 모델별 좌표계를 정렬]
    C --> D[UEC 2단계: 불확실성 가중 Gaussian 결합]
    D --> E[UEC 3단계: 불확실성 반영 pair 점수]
    D --> F[분류: 결합 평균으로 native logistic regression]
```

| 단계 | 역할 | 입력 | 출력 |
| --- | --- | --- | --- |
| UEC 1단계 | 모델별 가중치 posterior를 추정하고 입력별 임베딩 불확실성으로 전파 | 고정 모델, fitting pair, LA 설정 | 모델별 평균 `mu_k(x)`와 공분산 근사 `C_k(x)` |
| UA 정렬 | 같은 원문을 표현한 서로 다른 모델의 좌표계를 맞춤 | Stage1의 고정 Gaussian, fitting occurrence | 모델별 정렬 행렬 `R_k`와 정렬된 Gaussian 표현 |
| UEC 2단계 | 입력마다 모델 기여도를 정해 Gaussian을 선형 결합 | 정렬된 평균·공분산, 가중치 정책·T | 결합 평균 `f_x`와 공분산 `S_x` |
| UEC 3단계 | 유사도의 평균과 불확실성을 함께 사용 | query/document 또는 STS pair의 결합 Gaussian | uncertainty-aware similarity |

분류는 참조 구현에서 **2단계 결합 평균을 로지스틱 회귀의 feature로 사용**합니다.
3단계의 pairwise 유사도 penalty를 분류기에 자동으로 적용하지 않습니다.
모델이 하나뿐이면 UA의 모델 간 정렬은 정의되지 않고, 2단계 가중치는 1입니다.
향후 앙상블 모델 구성은 별도 명시해야 하며, 현재 0.6B 단독 평가를 미래
앙상블의 모델 구성으로 확대 해석하지 않습니다.

### UEC 1단계: Gaussian 생성

main의 [LA 실행기](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/exp_mteb/fit_la.py#L125)는 fitting 자료로 posterior를 추정합니다.
기본 backend는 **AsdlEF**, Hessian 구조는 diag, seed는 **2025**입니다.
GGN으로 바꾸는 것은 별도 설정 변경이며 main의 기본값이라고 적으면 안 됩니다.
가중치 평균은 사전 학습 모델 값이고, 가중치 분산을 입력별 출력 불확실성으로
전파합니다. 간단한 선형 head라면

\[
\operatorname{Var}[z_j(x)]\approx\sum_l\operatorname{Var}[W_{jl}]h_l(x)^2.
\]

실제 Harrier-0.6B는 Qwen3, hidden size 1024, intermediate size 3072,
28 layers, last-token pooling입니다. residual·RMSNorm·pooling·L2 정규화까지
고려해 **현재 native 임베딩과 같은 단계의 평균/분산**을 만들어야 합니다.
참조 head_math.py (`LOCAL_UA_SOURCE/ef_stage1/head_math.py:276`)는
전파된 native covariance의 **대각만 저장**합니다. 이후의 full covariance
계산은 이 저장된 대각 Gaussian 근사에 대해 정확한 것이며, 1단계에서 버린
native 상관관계를 복원하는 것은 아닙니다.

### UA: 고정 Gaussian의 좌표 정렬

행 벡터 convention을 사용합니다. 모델 k의 native 차원은 d_k, 공통 차원은
`D=max(d_k)`이며

\[
R_k\in\mathbb R^{d_k\times D},\quad R_kR_k^\top=I_{d_k},
\qquad a_k=\mu_kR_k,\quad\widetilde C_k=R_k^\top C_kR_k.
\]

작은 모델을 더 큰 공통 공간에 등거리로 삽입합니다. 직사각형 행렬에는
일반적으로 `R_k^T R_k=I_D`가 성립하지 않습니다. `D<d_k`를 선택하면 차원
축소가 되므로 norm·trace 보존을 가정할 수 없습니다.

참조 UA는 같은 입력 i를 표현한 모델 m,n의 Gaussian 간 점수를 높입니다.

\[
t_{imn}=a_{im}a_{in}^\top,
\quad v_{imn}=a_{im}\widetilde C_{in}a_{im}^\top
+a_{in}\widetilde C_{im}a_{in}^\top
+\operatorname{tr}(\widetilde C_{im}\widetilde C_{in}),
\]
\[
L=\frac2K\sum_i\sum_{m<n}
\left(1-\frac{t_{imn}}{\sqrt{1+\pi v_{imn}/8}}\right).
\]

Stage1 mean/variance를 고정하고 map만 학습합니다. 최대 차원 모델 하나를
identity reference로 고정하고, mean GPA 초기값에서 row-Stiefel 제약,
Armijo line search, polar retraction으로 최적화합니다. 이 목적함수에는
평가용 beta가 없습니다. 이는 query–positive contrastive loss가 아니라
**같은 입력의 모델 간 정렬**입니다. 저장 시 중복 원문을 줄였더라도 fitting에는
원래 query/positive occurrence의 순서와 빈도를 복원합니다.

근거: 목적함수 (`LOCAL_UA_SOURCE/experiment/alignment.py:39`),
occurrence 복원 (`LOCAL_UA_SOURCE/post_uec/pipeline.py:52`).

### UEC 2단계: 선형 Gaussian 결합

독립 모델 Gaussian 근사와 입력별 deterministic 가중치 alpha_k(x)를 사용하면

\[
f_x=\sum_k\alpha_k(x)a_k(x),\qquad
S_x=\sum_k\alpha_k(x)^2\widetilde C_k(x).
\]

공분산에는 **가중치의 제곱**이 들어갑니다. main도 대각 표현에서 이 제곱을
이미 사용합니다. Gaussian mixture의 between-means 항을 임의로 추가하면
다른 모델이 됩니다. 모델 간 오차 상관은 이 독립 근사에 포함되지 않습니다.

### UEC 3단계: pairwise uncertainty 점수

독립 query/document Gaussian 근사에서 내적의 평균·분산은

\[
t=a_q a_d^\top,
\qquad V=a_qS_da_q^\top+a_dS_qa_d^\top+\operatorname{tr}(S_qS_d).
\]

UA 이후에는 세 항을 **full covariance 기준**으로 계산해야 합니다.
최종 점수의 분모는 main과 참조에서 다르므로 다음 절의 정책을 명시해야 합니다.

## 3. main과 UA 참조의 수식 차이

| 항목 | 실제 공개 main MMTEB 코드 | `/data2/claire/UEC` UA 참조 |
| --- | --- | --- |
| 2단계 logit | `sum_j 1/(v_kj+1e-30)` | `-trace(C_k)` |
| 가중치 | `softmax(logit/T)` | `softmax(-trace(C_k)/T)` |
| 기본 결합 T | 10 | 1.8 |
| 3단계 점수 | `cosine / (1 + beta*abs(V)/pi)` | `dot / sqrt(1 + pi*beta*V/8)` |
| 기본 beta | 0 | 0.01 |
| covariance 표현 | 대각 벡터 | native 대각 + 정렬 행렬의 implicit full covariance |

main 근거: [역분산 합](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/exp_mteb/run_uec.py#L169), [softmax](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/exp_mteb/run_uec.py#L291),
[분모](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/exp_mteb/run_uec.py#L491), [기본 T·beta](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/exp_mteb/run_uec.py#L531).
참조도 module 설명 (`LOCAL_UA_SOURCE/x_uec/tools/uec_bridge.py:8`)에서
legacy main과 다르다고 명시합니다. main의 beta=0 기본값에서는 3단계 분산
penalty가 꺼져 있지만, 2단계 가중치에는 여전히 불확실성이 반영됩니다.

권장 비교 순서는 **main 계수·점수를 고정하고 UA transport만 추가한 대조군**을
먼저 만드는 것입니다. 그 후 trace 계수·sqrt 점수의 참조 방식을 별도 실험으로
비교합니다. 둘을 동시에 바꾸고 향상을 전부 UA 효과라고 해석하면 안 됩니다.
정규화 수정 역시 별도 정책·변경점으로 기록해야 합니다.

## 4. UA를 추가할 때 필요한 수정

### P0: 공분산을 함께 이동하고 비대각 항을 보존

native 대각 분산 v에서 정확한 transport는

\[
\widetilde C=R^\top\operatorname{diag}(v)R.
\]

`v @ R`은 분산 변환이 아닙니다. `v @ (R*R)`은 옮긴 covariance의 대각만
구하며, 전체 covariance를 대체하지 못합니다. 대각만 남기는 방법은 명시적인
ablation으로 비교할 수는 있지만 full UA covariance 구현으로 표시하면 안 됩니다.

작은 예로 `C=diag(1,4)`를 45도 회전하면

\[
\widetilde C=\begin{pmatrix}2.5&-1.5\\-1.5&2.5\end{pmatrix}.
\]

| 검사 | 정확한 값 | 대각만 유지하면 |
| --- | ---: | ---: |
| `trace(C^2)` | 17 | 12.5 |
| `a C a^T`, `a=(1,1)/sqrt(2)` | 1 | 2.5 |
| 회전 전후 `sum(1/diag(C))` | 1.25 → 0.8 | 같은 covariance라도 계수 순위가 변함 |

trace는 5로 보존됩니다. 실제 NumPy 계산과 seed 재설정 검증은
[ua_math_seed_checks.json](../reports/harrier-0.6b/2026-12-08/ua_math_seed_checks.json)에 저장했습니다.

### P0: 2단계 계수를 어느 좌표계·정책에서 계산할지 고정

main 역분산 계수를 유지하려면 **native 분산에서 계수를 계산한 다음** 같은
계수를 정렬된 평균과 covariance 결합에 사용하세요. 정렬 후 marginal variance에
main의 역분산 합을 적용하면 좌표계만 바꿔도 계수가 달라집니다. 차원이 다른
모델에서는 원래 합 자체의 차원·스케일 의존성도 별도로 기록해야 합니다.

참조 trace 정책은 row-isometry에서

\[
\operatorname{tr}(R_k^\top C_kR_k)=\operatorname{tr}(C_k)
\]

이므로 native total variance로 계산할 수 있습니다. 같은 Stage1 Gaussian과
T를 쓰면 GPA와 UA에서 trace 가중치는 같습니다. 달라지는 것은 정렬된
평균들의 결합 방향·norm과 3단계 교차 항입니다. LS·scale·축소 projection을
허용하면 이 trace 불변성을 사용할 수 없습니다.

개별 transported covariance는 d_k<D일 때 singular일 수 있습니다. 이는 정상입니다.
2·3단계에 covariance inverse는 필요 없습니다. precision 정책으로 바꾸거나
ridge를 더하면 새로운 방법이 됩니다. 특히

\[
\operatorname{tr}[(R^\top\operatorname{diag}(v)R+\epsilon I_D)^{-1}]
=\sum_{j=1}^{d_k}\frac1{v_j+\epsilon}+\frac{D-d_k}{\epsilon}
\]

이라서 null space의 인위적인 항이 가중치를 지배할 수 있습니다.

### P0: 정규화 단계를 하나로 정의

평균 norm r을 deterministic 상수로 쓰는 Gaussian rescaling은

\[
\bar\mu=f/r,\qquad \bar S=S/r^2,\qquad r=\|f\|.
\]

참조는 이 방식을 사용합니다. Gaussian sample 각각을 L2 normalize하는
비선형 변환의 covariance는 다른 문제이고, delta method라면
`J=(I-u u^T)/r`, `C_norm≈J C J^T`입니다. 둘을 섞거나 정규화를 두 번
적용하지 마세요. 평균과 분산 metadata에 `moment_stage`를 기록해야 합니다.

main의 [map loader](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/exp_mteb/run_uec.py#L90)는 분산을 **분산 벡터 자신의 norm 제곱**으로
나누고 있습니다. 이는 평균 norm에 맞춘 Gaussian scaling과 다릅니다.
3단계도 numerator에는 정규화 평균, variance term에는 원래 평균·분산을
사용합니다. 이는 UA가 새로 만든 문제가 아니라 기존 정규화 계약을 먼저
정리해야 하는 부분입니다. literal main 대조와 이 정리를 적용한 실험을 구분하세요.

### P0: 3단계는 full covariance moment를 계산

문서마다 D×D 행렬을 저장할 필요는 없습니다. 입력별로

\[
h_{x,k}=\alpha_k(x)^2v_k(x),\quad
B_{kl}=(R_kR_l^\top)\odot(R_kR_l^\top)
\]

를 사용하면

\[
f_xS_yf_x^\top=\sum_l (f_xR_l^\top)^{\odot2}h_{y,l}^\top,
\]
\[
\operatorname{tr}(S_xS_y)=\sum_{k,l}h_{x,k}B_{kl}h_{y,l}^\top
\]

로 비대각 성분을 정확히 유지할 수 있습니다. 정규화했다면 h와 projected
mean-square도 같은 r²로 맞춥니다. 참고할 구현은
covariance_ops.py (`LOCAL_UA_SOURCE/x_uec/covariance_ops.py:149`)와
query cache·score_block (`LOCAL_UA_SOURCE/x_uec/tools/uec_bridge.py:145`)입니다.
전체 pair matrix 대신 query/document block을 사용하세요. 큰 음수 variance를
`abs`로 덮지 말고 covariance/ID 계산 오류로 검출해야 합니다.

### P1: 모델별 adapter와 캐시 계약 일반화

- `qwen/harrier/gte` 3개 고정과 Qwen identity reference를 실제 모델 목록,
  native 차원, 최대 차원 reference로 일반화합니다.
- Stage1 posterior를 다시 피팅할 필요는 없지만, 정렬 행렬이나 T·정규화가
  바뀌면 aligned/fused cache는 새로 만들어야 합니다. encoder 자체·posterior
  fitting 대상이 바뀌면 Stage1부터 다시 검증해야 합니다.
- mean과 variance의 ID 파일, 원문 occurrence, role, task/subset/split, 모델·
  tokenizer·posterior·정렬 행렬의 실제 checksum을 함께 묶습니다. 누락 입력을
  영벡터로 대체해 정상 점수로 저장하지 않습니다.
- query와 document는 같은 map·정규화 정책을 사용하되, 문서의 계수는 문서
  입력만으로 계산합니다. 그래야 문서 표현을 offline 준비할 수 있습니다.
  query–document 쌍마다 계수를 바꾸면 하나의 재사용 문서 표현으로 저장할 수 없습니다.
- 불확실성 분모가 pair마다 달라서 일반 cosine ANN이 최종 순위를 보장하지
  않습니다. ANN 후보 후 rerank는 근사 실험으로 구분하고, 정확한 비교는
  bounded block으로 corpus를 모두 점수화해야 합니다.
- 참조는 query cache와 문서 chunk 준비를 구현했지만, 현재 loop는 query block마다
  문서 chunk를 다시 준비합니다. 완성된 영구 offline factor cache가 있다고
  가정하지 말고, 실제 matrix bytes/T/normalization/source에 binding해 추가합니다.

## 5. UA와 별개로 main에서 먼저 확인할 부분

| 확인점 | 코드 근거 | 필요한 조치 |
| --- | --- | --- |
| BERT 전용 차원·층 접근 | [uec.py:20](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/uec.py#L20), [층 접근](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/uec.py#L167) | 768×3072 reshape, encoder.layer[11]을 Harrier-0.6B에 사용하지 않음. 모델별 projection 이름·shape·pooling adapter 필요 |
| 새 LayerNorm 및 중간 층 재계산 | [uec.py:23](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/uec.py#L23), [forward](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/uec.py#L166) | `hidden_states[10]`/layer[11] 대응, mask 누락, 새 norm 삽입을 검토. Stage1 mean이 native mean과 같은지 먼저 검증 |
| LA 실행기 import | [fit_la.py:31](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/exp_mteb/fit_la.py#L31), [la_utils.py](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/utils/la_utils.py) | 현재 la_utils에 evaluate_model 정의가 없음. 외부 수정 없이 실행 가능한 인터페이스를 복원해야 함 |
| posterior 파라미터 범위 | [EmbeddingModel.py:53](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/utils/EmbeddingModel.py#L53), [저장](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/exp_mteb/fit_la.py#L143) | 마지막 output의 dense weight·bias·LayerNorm을 모두 풀면서 downstream은 dense weight 크기만 가정. 파라미터 이름·shape·offset으로 선택해 저장 |
| 환경 | [실행용 requirements](../requirements.txt) | 현재 공유 환경은 단독 평가를 검증한 환경. LA fitting library/backend 실행은 별도 복원·검증 필요 |

위는 정적 소스 점검입니다. 원격 원본 실험에서 별도 패치·필터링한 artifact를
사용했는지는 확인하지 않았습니다. 현재 단독 평가의 native Harrier mean을
Stage1 Gaussian mean과 일치시키는 검증을 먼저 통과해야 UA 효과를 해석할 수 있습니다.

## 6. seed 2025와 42의 관계

**2025는 LA fitting용, 42는 MTEB 평가용입니다.** 두 값을 하나로 통일하면
각각의 원래 프로토콜이 달라집니다.

| 난수의 용도 | 확인된 설정 | 관리 방법 |
| --- | --- | --- |
| main LA 데이터 선택·DataLoader·EF fitting | 기본 2025 | [fit_la.py:170](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/exp_mteb/fit_la.py#L170), fitting row ID·순서와 RNG state도 저장 |
| native MTEB task·evaluator | 기본 42 | [AbsTask:69](https://github.com/embeddings-benchmark/mteb/blob/1.38.9/mteb/abstasks/AbsTask.py#L69), [Evaluator:18](https://github.com/embeddings-benchmark/mteb/blob/1.38.9/mteb/evaluation/evaluators/Evaluator.py#L18) |
| native 분류기 | random_state=self.seed, 기본 42 | 실제 support 원문/라벨 순서와 trial별 예측을 고정해 방법 간 재사용 |
| 참조 UA solver | 고정 Gaussian·GPA 초기화·SVD/line search | 별도 stochastic init을 쓰지 않음. 입력과 solver 설정·실제 map hash를 고정 |
| alignment.py의 9001 | 합성 수치 감사 generator | 실제 UA fitting seed와 구분 |

문제는 숫자의 충돌이 아니라 **process-global RNG의 재설정**입니다. MTEB
task/evaluator 생성자는 Python·NumPy·Torch/CUDA seed를 42로 다시 설정합니다.
같은 process에서 LA seed2025를 설정한 뒤 MTEB 객체를 만들고 fitting을
계속하면, 의도했던 난수 흐름이 바뀔 수 있습니다. 실제 CPU 확인에서
`np.seed(2025)` 다음 값은 0.135488…인데, 실제 BIOSSES task 생성 후에는
seed42의 0.374540…으로 바뀌었습니다.

현재 23개 평가는 dataset별 별도 process이므로 future LA/UA process의 RNG와
공유되지 않습니다. BIOSSES는 고정 100쌍·eval 모드로 측정했으며, 2025/42의
차이가 공개 Spearman gap의 원인이라고 확인한 것은 아닙니다.

새 pipeline에서는 단계별 process 또는 전용 `torch.Generator`/NumPy Generator,
필요한 범위의 RNG save/restore를 사용하세요. main의 DataLoader는 shuffle되고
모델·head 초기화도 RNG를 소비하므로 seed 숫자만 같다고 fitting 순서가 같지는
않습니다. 참조 curvature.py:45 (`LOCAL_UA_SOURCE/ef_stage1/curvature.py:45`)는
저장한 model-init 이후 RNG state에서 loader 순서를 재생하고 외부 상태를 복구합니다.

## 7. 구현 전 고정할 사항과 검증 순서

1. 앙상블 모델 ID/revision과 native 차원을 확정하고, 현재 단독 baseline의
   prompt·dtype·tokenizer·선택 subset 설정을 fitting/output adapter 계약에 연결합니다.
2. mean/variance가 같은 최종 embedding 단계를 나타내는지 확인합니다. posterior
   variance=0에서 mean이 native encoder와 일치해야 합니다. EF/GGN, 대상 파라미터,
   prior, fitting temperature와 seed2025/RNG 순서를 따로 기록합니다.
3. Stage1 완료 검증 후 같은 fitting occurrence로 GPA와 UA를 비교합니다.
   row-isometry 오차·convergence·map checksum을 검사합니다. fitting source와
   evaluation source를 분리하고 exact-text overlap 허용 여부도 명시합니다.
   참조는 source binding은 하지만 현재 `blocked_endpoint_hashes=[]`이므로
   exact-overlap 배제까지 보장한다고 쓰면 안 됩니다.
4. 작은 입력에서 dense transport와 implicit full covariance의 값·gradient를
   대조합니다. 공통 직교 회전, 한 모델만 활성화, 동일 map, 서로 다른 차원,
   zero variance/singular covariance를 포함합니다.
5. main 계수/점수와 참조 trace/sqrt 정책을 별도 arm으로 고정합니다. beta=0
   확인만으로 covariance 구현이 검증되지는 않으므로 beta>0 moment도 대조합니다.
6. Retrieval은 문서 factor/index binding, STS는 pair 순서, classification은
   동일 support/label 순서와 native random_state42를 유지합니다. 현재 저장된
   support에는 원문·라벨 순서가 있고, 향후 cache에는 immutable row ID도 명시합니다.
7. `baseline → Stage1 → GPA/UA → Stage2 → Stage3`의 artifact ID를 분리하고,
   전체 23개에 같은 subset/split·지표 정의를 적용합니다. 논문 AUROC의 키 정체가
   미확정인 상태에서 weighted F1/AP를 AUROC로 바꾸지 않습니다.

이 검토는 수정 설계이며, 이 파일을 작성했다는 이유로 Stage1/UA/UEC 학습이나
코드 이식을 완료했다고 주장하지 않습니다. 참조 구현의 기존 수치 감사 코드도
이번에 전체 재실행한 것은 아닙니다.
