# UEC · X-UEC branch

현재 작업은 **Harrier-0.6B의 MTEB 2.28.0 평가와 UA 통합**입니다.
Harrier의 23개 선택 subset 평가는 완료했으며, 이 baseline에 대한 새로운
LA fitting·UA 정렬 학습·UEC 2/3단계 평가는 아직 실행하지 않았습니다.

- [Harrier 실행 환경·선택 subset·지표 정의](exp_mteb/HARRIER_BASELINE.md)
- [23개 전체 비교표: MTEB 1.38.9 / 2.28.0 / 공개 Harrier](reports/harrier-0.6b/2026-12-08-mteb-2.28.0/comparison.md)
- [데이터 리비전·평가기 변경·확률 기반 AUROC 검증](reports/harrier-0.6b/2026-12-08-mteb-2.28.0/README.md)
- [UEC 1단계 → UA → UEC 2/3단계의 역할과 수정점](docs/UEC_UA_INTEGRATION_REVIEW.md)
- [Notion UA 구현·Stage1 입력 계약·UEC 2/3단계 연결](x_uec/ua/README.md)

평가는 **MTEB 2.28.0으로 고정**하고, `dtype=auto`(실제 BF16), 토큰 길이에 따른 동적 배치를
사용합니다. 분류는 Accuracy·macro F1·예측 확률 기반 AUROC를 보고합니다.
다중 분류 AUROC는 macro OvR이며 원 논문과의 정확한 구현 대응은 미확정입니다.
BIOSSES 공개 점수의 정확한 재현도 미확정입니다. 기본 설치 파일은
`requirements.txt` 하나이며, 23개 재평가를 검증한 업그레이드 환경의 주요
패키지 13개를 고정합니다. 전체 83개 패키지 버전은 보고서에 기록합니다.

## 설치

Python 3.11 가상환경에서 저장소 루트를 기준으로 실행합니다.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Linux NVIDIA GPU에서 검증한 Torch 빌드는 `2.8.0+cu126`입니다. 기존 가상환경을
유지하려면 새 환경에 설치합니다. 기존 MTEB 1.38.9 결과·실행 당시 provenance는
[이전 보고서](reports/harrier-0.6b/2026-12-08-upgraded/README.md)에 보존합니다.
현재 실행기는 `exp_mteb/run_paper_v2.py`입니다. 2.26.20과 2.28.0의 데이터
참조는 선택한 23개 모두 같고, 1.38.9 대비 9개가 바뀝니다. 데이터 참조와
평가 코드의 일치는 별도로 확인합니다.

| 파일 | 용도 |
| --- | --- |
| [requirements.txt](requirements.txt) | 현재 Harrier-0.6B 단독 평가 |
| [requirements-dev.txt](requirements-dev.txt) | 같은 평가 환경 + 테스트 도구 |
| [requirements/legacy-x-uec.txt](requirements/legacy-x-uec.txt) | 기존 Qwen/Harrier-270M/GTE CAIA 실행; 별도 가상환경 사용 |

UEC main의 원래 버전 목록과 출처·해시는
[참조 기록](configs/uec_main_reference.json)에 보관합니다. 설치 파일이 아닙니다.
기존 X-UEC의 환경은 버전이 달라 현재 Harrier 환경과 합치지 않았습니다.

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

아래는 UEC의 원래 개요와 실험 스크립트 안내입니다. Harrier 단독 평가의
설치와 실행은 위 안내 및 Harrier 문서를 따릅니다.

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


For the original UEC environment, see the
[upstream main requirements](https://github.com/MLAI-Yonsei/UEC/blob/1235269c727832a5d17bb1cefba80ce125eb2912/requirements.txt).
The current root requirements cover the verified Harrier single-model evaluation;
LA fitting and UA integration require the checks described in the integration review.

## ▶️ Running Scripts

Below are example commands to execute the different Python scripts in this project.

### 1. Multilingual Evaluation

For details on how to run the multilingual evaluation, please refer to the [Multilingual Evaluation README](exp_miracls/README.md).



### 2. MTEB Experiments

For details on how to run the MTEB experiments, please refer to the [MTEB Experiments README](exp_mteb/README.md).
