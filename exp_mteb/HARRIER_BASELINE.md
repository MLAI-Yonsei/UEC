# Harrier-0.6B 평가

현재 실행기는 `exp_mteb/run_paper_v2.py`이며 **MTEB 2.28.0을 실험 종료까지
고정**합니다. 모델은 `microsoft/harrier-oss-v1-0.6b`, revision은
`f9b9dc8d367d443f2479d27aa5d8d2850c0774ee`입니다.

- [23개 비교표: MTEB 1.38.9 / 2.28.0 / 공개 Harrier](../reports/harrier-0.6b/2026-12-08-mteb-2.28.0/comparison.md)
- [데이터·평가기 변경 및 실행 검증](../reports/harrier-0.6b/2026-12-08-mteb-2.28.0/README.md)
- [이전 MTEB 1.38.9 결과와 환경 업그레이드 검증](../reports/harrier-0.6b/2026-12-08-upgraded/README.md)

## 설치와 실행

기본 설치 파일은 루트 `requirements.txt` 하나입니다. Python 3.11 환경에서
Torch CUDA 12.6 빌드를 먼저 설치합니다. 13개 주요 패키지를 고정하고 전체
83개 버전은 보고서의 환경 기록으로 보존합니다.

```bash
cd /data2/claire/X-UEC
python3.11 -m venv .venv-harrier-mteb2
.venv-harrier-mteb2/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.venv-harrier-mteb2/bin/python -m pip install -r requirements.txt
.venv-harrier-mteb2/bin/python exp_mteb/run_paper_v2.py --dry_run
.venv-harrier-mteb2/bin/python exp_mteb/run_paper_v2.py --check_protocol
.venv-harrier-mteb2/bin/python exp_mteb/run_paper_v2.py --tasks BIOSSES --gpu_uuid GPU_UUID
```

전체 평가도 같은 실행기를 사용합니다. 태스크마다 별도 프로세스를 사용하면
앞 태스크의 메모리가 다음 태스크에 남지 않습니다. 실제 사용할 유휴 GPU의
UUID를 `GPU_UUID`에 넣습니다. 23개 목록과 선택 단위는
[`configs/uec_paper_reporting.json`](../configs/uec_paper_reporting.json)에 있습니다.

```bash
TASK_PYTHON=/data2/claire/X-UEC/.venv-harrier-mteb2/bin/python
for task in $("$TASK_PYTHON" -c 'import json; print(" ".join(json.load(open("configs/uec_paper_reporting.json"))["tasks"]))'); do
    "$TASK_PYTHON" exp_mteb/run_paper_v2.py --tasks "$task" --gpu_uuid GPU_UUID || break
done
```

현재 서버의 검증 환경은
`/data2/claire/X-UEC/runs/mteb-upgrade-20261208/environment/bin/python`입니다.
이 환경은 이전 encoder 환경의 패키지를 읽고 MTEB만 별도로 설치했습니다.
이전 환경은 수정하지 않았으며, 실제 패키지 83개 중 변경은 MTEB 하나입니다.
위 설치 명령은 그 로컬 공유 경로에 의존하지 않는 신규 설치 방법입니다.

모델·캐시·환경·출력은 `/data1` 또는 `/data2`에 둡니다. 실행기가 storage
환경 변수와 `MTEB_CACHE`를 설정하고 실제 경로를 검증합니다. 각 실행은 새
`invocation-*` 디렉터리에 source snapshot·request·batch log·native result를
저장합니다. 이전 점수에 대한 native skip을 허용하지 않습니다.

## 고정 조건과 선택 단위

| 항목 | 현재 조건 |
| --- | --- |
| 평가기 | MTEB 2.28.0 native `mteb.evaluate` |
| 모델 | Harrier-0.6B, 위 revision 고정 |
| dtype | `auto`, 실제 가중치 BF16; BF16 강제 지정 아님 |
| 모델 처리 | 원본 tokenizer truncation·last-token pooling·prompt 포함·L2 정규화 |
| 프롬프트 | 공식 Harrier task instruction, 검색 문서는 빈 instruction |
| 배치 | 최대 512문장, 패딩 포함 16,384 tokens 및 64,000,000 attention cells |
| 분류 | native LogisticRegression, seed 42, 10회, 클래스당 최대 8 support |
| STS | native cosine Spearman |
| 결과 검증 | 버전·태스크·리비전·단일 subset/split·모든 보고 지표 확인 |

사용자가 제공한 lsj9862 정책대로 실제 instruction·truncation을 포함한 토큰
길이로 안정 정렬합니다. 최대 길이는 8의 배수로 올림하며, 예산을 넘으면
문장 수를 정수 절반으로 줄입니다. 단일 문장은 예산 검사에서 제외하고,
OOM은 재귀적으로 반으로 나눠 재시도합니다. 단일 문장 OOM은 실패합니다.
Sentence Transformers의 문자 길이 재정렬을 막아 실제 forward 순서도 유지합니다.
4,096은 참조 실행의 저장 chunk 크기이며 GPU batch가 아닙니다.

MTEB 2의 DataLoader wrapper는 입력을 모아 같은 동적 배치 함수에 전달합니다.
`-passage` 키를 `-document`로 옮기고 SICK-R에 기존 STS fallback과 동일한
prompt를 지정합니다. 문자열은 바꾸지 않습니다. 각 호출의 prompt hash와
입력 수·인덱스·패딩 길이·메모리·OOM을 기록합니다. STS의 두 encode 호출과
반복 문장은 유지하며, 270M 실행의 문장 deduplication까지 재현한 것은 아닙니다.

| 데이터셋 | subset / split | 선택 근거 |
| --- | --- | --- |
| Belebele | eng_Latn-eng_Latn / test | 공개 GTE 영어 행과 Table 1 대응 |
| Wikipedia | en / test | 공개 GTE 영어 행과 Table 1 대응 |
| Swiss Judgement | fr / test | Appendix Table 15 프랑스어 행과 Table 2 대응 |
| MASSIVE Intent | en / validation | 공개 BGE/E5/GTE validation 행과 Table 2 대응 |
| SemRel24 | eng / test | Appendix Table 16 영어 행과 Table 3 대응 |
| STS17 | en-en / test | 영어 비교 subset; GTE 87.88의 원시 레코드는 미확보 |
| STS22.v2 | en / test | 공개 GTE 영어 Spearman과 Table 3 대응 |
| FinancialPhrasebankClassification | default / train | 선택한 native task 정의 |
| TweetTopicSingleClassification | default / test_2021 | 선택한 native task 정의 |

나머지는 default/test입니다. FinancialPhrasebank는 24개 support를 포함한
train 2,264개에서 평가하며 독립 holdout 결과가 아닙니다. 별도의 `.v2` task로
바꾸지 않았습니다. Harrier 가중치는 고정하고 분류기만 학습합니다.

## UEC main과 다른 부분

기준 main은 [`1235269c`](https://github.com/MLAI-Yonsei/UEC/tree/1235269c727832a5d17bb1cefba80ce125eb2912)입니다.
main의 원래 MTEB는 1.38.9입니다. 현재는 사용자 요청으로 2.28.0에 올렸으므로
평가 코드까지 main과 같다고 주장하지 않습니다. 모델 instruction·동적 배치·
명시적 언어 선택·의료 3개 추가도 문서화된 변경입니다. main의 원래 버전·
파일 hash는 [`configs/uec_main_reference.json`](../configs/uec_main_reference.json)에
보존합니다. Qwen3 기반 Harrier에는 main보다 새 Transformers가 필요합니다.

MTEB 2.26.20과 2.28.0의 선택 23개 데이터 참조는 같고, 1.38.9 대비 9개가
바뀝니다. 이는 저장소·revision 등 dataset 사전 전체의 비교이며 입력 내용이나
평가기·점수까지 동일하다는 뜻은 아닙니다. 공식 wheel hash와 태스크별 소스는
[`configs/mteb_2_28_0_reference.json`](../configs/mteb_2_28_0_reference.json)에 기록합니다.

MTEB 2는 분류 support의 합집합을 먼저 임베딩하고, 실제 native 분류기를
학습합니다. 이 과정의 배치 구성이 달라질 수 있습니다. seed 표기나 난수 함수
차이만으로 실제 support가 달라졌다고 결론내리지 않고 저장된 support hash를
trial별로 비교합니다. Retrieval nAUC의 같은 confidence 처리도 달라졌습니다.

## AUC@10과 AUROC

[논문 Table 1·2와 Appendix B.3.3·B.4.3](https://arxiv.org/html/2507.20718v3)을
참고합니다. Retrieval AUC@10은 ROC AUC가 아니라 query abstention에 따른
nDCG@10의 정규화 면적 nAUC입니다. max·std·diff1 세 confidence 변형을 모두
보존하고, 비교표는 기존 선택인 max를 사용합니다. 논문의 변형과 정확히 같은지는
미확정입니다. 2.28.0은 동점 confidence 그룹의 평균 metric을 사용하므로
1.38.9와 같은 정의 이름이어도 구현·값이 달라질 수 있습니다.

분류는 native Accuracy·macro F1와 같은 분류기의 **predict_proba 기반 AUROC**를
보고합니다. 이진 분류는 classes_[1], 다중 분류는 macro OvR을 계산한 뒤
native 10회 trial을 평균합니다. 학습·표본추출·native score는 변경하지 않습니다.
Poem test는 4개 중 3개 클래스, Intent validation은 60개 중 59개 클래스만 있어
전체 클래스 AUROC는 N/A입니다. 양성·음성이 모두 있는 클래스만 평균한
observed-class AUROC를 별도 행에 적고 원 확률을 재정규화하지 않습니다.
이 집계와 원 UEC 논문의 정확한 구현 대응은 미확정이며, AP나 weighted F1를
AUROC라고 표시하지 않습니다. BIOSSES 공개 Spearman과의 정확한 일치도
달성했다고 주장하지 않습니다.

## 이전 실행과 UA

`run_paper.py`·Swiss 호환 어댑터·`run_individual.py`는 MTEB 1.38.9용입니다.
이전 서버 환경은
`/data2/claire/X-UEC/runs/harrier-upgraded-20261208/environment/bin/python`입니다.
이전 설치 파일이 필요하면 Git commit
[`4fdd6e3`의 requirements](https://github.com/MLAI-Yonsei/UEC/blob/4fdd6e3879c924b2511a0d00904406898630fd95/requirements.txt)를
별도 환경에 사용합니다. 현재 루트 requirements를 그 실행기에 적용하지 않습니다.
과거 실행 snapshot·점수·환경·확률 기록은 보존합니다.

이번 결과는 UA 적용 전 단독 baseline입니다. 새로운 Harrier LA fitting·UA 학습·
UEC 2/3단계 평가는 수행하지 않았습니다. [Notion UA 구현](../x_uec/ua/README.md)은
검증된 Stage1 Gaussian artifact를 입력받아 UA 이후 전체 공분산을 보존하며,
기존 CAIA와 구분합니다. 기존 ensemble/LA 평가기의 MTEB 2 포팅과 새로운
모델군·GroVE/Uni/Wt 실험은 이 단독 평가에서 구현·실행하지 않습니다.
