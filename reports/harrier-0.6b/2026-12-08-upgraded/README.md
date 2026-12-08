# Harrier-0.6B upgraded environment (2026-12-08)

23개 선택 subset/split 재평가 완료. 분류는 Accuracy / macro F1 / **확률 기반 AUROC**로 보고합니다. AUROC는 같은 native 분류기의 저장된 예측 확률에서 계산했습니다.

- [23개 전체 비교표: 기존 환경 / 새 환경 / 공개 Harrier](comparison.md)
- [전체 지표 CSV](comparison.csv)
- [AUROC 정의와 50회 계산 근거](auroc.json)
- [새 환경 83개 패키지 기록](upgraded_packages.json), [이전 환경](baseline_packages.json), [변경 목록](package_changes.json)
- [실행 source hash·모델·prompt·배치·dataset revision](provenance.json)
- [Native aggregate 결과와 coverage](summary.json)

주요 지표는 분류의 weighted F1 대신 AUROC를 사용합니다. weighted F1와 AP는 원시 native 지표라는 이름으로 CSV에만 보존합니다. 전체 classifier class macro OvR은 평가에 클래스가 누락된 Poem·Intent에서 N/A입니다. 관측 클래스만 평균한 AUROC를 별도 행으로 함께 표기하고 분모와 제외 정책을 auroc.json에 기록했습니다. 원 UEC 논문의 AUROC 집계와 정확히 일치하는지는 미확정입니다. 공개 Harrier에는 같은 AUROC가 없어 비교표에 값을 만들지 않았습니다.

기본 설치는 루트 requirements.txt를 사용하고 [Harrier 실행 안내](../../../exp_mteb/HARRIER_BASELINE.md)의 CUDA 12.6 설치 순서를 따릅니다. 전체 패키지 JSON은 실제 실행 환경 기록이며 설치용 requirements 파일이 아닙니다. 기존 실행 기록은 [이전 보고서](../2026-12-08/README.md)에 보존합니다. 원시 확률·학습 문장·데이터·로컬 경로는 게시하지 않습니다.
