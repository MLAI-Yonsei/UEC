# UEC · X-UEC branch

현재 작업은 **UEC main 기반 Harrier-0.6B 단독 평가와 UA 통합 검토**입니다.
Harrier의 23개 선택 subset 평가는 완료했으며, 이 baseline에 대한 새로운
LA fitting·UA 정렬 학습·UEC 2/3단계 평가는 아직 실행하지 않았습니다.

- [Harrier 실행 환경·선택 subset·지표 정의](exp_mteb/HARRIER_BASELINE.md)
- [23개 결과표와 공개 Harrier 결과 비교](reports/harrier-0.6b/2026-12-08/README.md)
- [UEC 1단계 → UA → UEC 2/3단계의 역할과 수정점](docs/UEC_UA_INTEGRATION_REVIEW.md)

평가는 MTEB 1.38.9, `dtype=auto`(실제 BF16), 토큰 길이에 따른 동적 배치를
사용합니다. 논문 classification AUROC의 구현 대응과 BIOSSES 공개 점수의
정확한 재현은 미확정입니다. `requirements.txt`는 UEC main 그대로 유지하고,
Harrier 단독 평가 환경은 `requirements-harrier-eval.txt`로 분리했습니다.

## 기존 X-UEC 구현과 과거 실험

기존 원격 브랜치의 `x_uec/` 구현과 실험 이력을 보존합니다. 아래 자료는
새 Harrier 단독 평가의 UA 적용 결과와 구분해서 읽어야 합니다.

- [기존 CAIA SVD v3 구현·실행 안내](x_uec/README.md)
- [입력 데이터 계약](x_uec/docs/data.md), [UEC 연결 가이드](x_uec/docs/integration.md)
- [기존 목적함수와 SVD 갱신식](x_uec/docs/math.md)
- [과거 MS MARCO/SNLI 실험](x_uec/docs/uec_main_results.md)
- [과거 전체 평가·입력 생성](x_uec/docs/full_evaluation.md)

새로 검토한 UA는 기존 CAIA와 목적함수가 다릅니다. 통합 검토 문서에
참조 소스와 수식 차이를 명시했습니다. 환경·모델·데이터·원시 실행 로그와
예측 확률은 Git에서 제외하고, `reports/`에는 요약 점수와 provenance만 게시합니다.

아래는 UEC main의 원래 설치·평가 안내입니다. Harrier 단독 평가에는 위의
Harrier 실행 안내와 별도 의존성 파일을 사용하세요.

---

# Uncertainty-driven Embedding Convolution

This repository contains PyTorch implemenations of "Uncertainty-driven Embedding Convolution" <!--[paper](.)-->.

## Introduction
Uncertainty-driven Embedding Convolution (UEC) is a framework for combining embeddings in principled, uncertainty-aware manner. UEC consists of three key components.

<img width="9643" height="4862" alt="Image" src="https://github.com/user-attachments/assets/142f35f2-a464-4d94-bccc-1f8875ac993a" />

1. post-hoc conversion of deterministic embeddings into probabilistic ones via
Laplace approximation
2. Gaussian convolution with uncertainty-aware weights
3. uncertainty-aware similarity scoring 


## 🔧 Installation

To install the required dependencies, please follow the steps in order:

```bash
# 1. Install the base dependencies
pip install -r requirements.txt

# 2. Manually install flash-attn (version must match)
pip install flash-attn==2.7.4.post1
```

## ▶️ Running Scripts

Below are example commands to execute the different Python scripts in this project.

### 1. Multilingual Evaluation

For details on how to run the multilingual evaluation, please refer to the [Multilingual Evaluation README](exp_miracls/README.md).



### 2. MTEB Experiments

For details on how to run the MTEB experiments, please refer to the [MTEB Experiments README](exp_mteb/README.md).
