"""Publish compact score/provenance reports without local paths or dataset text."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run_dir, args.output_dir
    summary = read(run / "summary.json")
    comparison = read(run / "official_comparison/comparison.json")
    assert summary["state"] == "complete"
    assert summary["datasets"] == summary["selected_units"] == 23
    assert comparison["coverage"]["available_primary_metric_cells"] == 47
    records = {d["dataset"]: d for d in comparison["datasets"]}
    assert len(records) == 23
    public_rows = []
    provenance = []
    for row in summary["rows"]:
        record = records[row["dataset"]]
        assert digest(row["result_file"]) == record["local_result_sha256"]
        assert digest(row["request_file"]) == record["local_request_sha256"]
        request = read(row["request_file"])
        public_rows.append({
            "dataset": row["dataset"], "kind": row["kind"],
            "subset": row["subset"], "split": row["split"],
            "dataset_revision": record["local_dataset_revision"],
            "metrics": row["metrics"],
            "input_coverage": {k: v for k, v in row["input_coverage"].items()
                               if k != "result_file"},
        })
        provenance.append({
            "dataset": row["dataset"],
            "native_result_sha256": record["local_result_sha256"],
            "request_sha256": record["local_request_sha256"],
            "evaluated_source_sha256": request["source_sha256"],
            "encoding": request["encoding"],
            "batching": request["batching"],
            "installed_packages": request["runtime"]["installed"],
            "resolved_tasks": request["resolved_tasks"],
            "runtime_compatibility": request.get("runtime_compatibility"),
        })
    output.mkdir(parents=True, exist_ok=True)
    published = {k: v for k, v in summary.items() if k not in ("rows", "verification")}
    published.update(rows=public_rows, verification=summary["verification"],
                     artifact_scope="Aggregate scores only; raw data, predictions and local execution files are excluded.")
    dump(output / "summary.json", published)
    dump(output / "provenance.json", provenance)
    # Normalize CSV line endings for Git without changing field values.
    (output / "metrics.csv").write_text((run / "metrics.csv").read_text())
    with (run / "official_comparison/comparison.csv").open(newline="") as source:
        reader = csv.DictReader(source)
        fields = [f for f in reader.fieldnames if f != "local_result_file"]
        rows = [{k: v for k, v in row.items() if k in fields} for row in reader]
    assert len(rows) == 61
    with (output / "official_comparison.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifests = [read(run / "official_comparison" / name)
                 for name in ("source_manifest.json", "protocol_source_manifest.json")]
    sources = []
    for manifest in manifests:
        for source in manifest["sources"]:
            sources.append({k: source[k] for k in
                            ("filename", "source_url", "blob_sha", "byte_size")})
    dump(output / "official_sources.json", sources)
    shutil.copyfile(run / "official_comparison/aggregate_summary.json",
                    output / "aggregate_summary.json")
    shutil.copyfile(run / "ua_math_seed_checks.json", output / "ua_math_seed_checks.json")
    for table in sorted((run / "tables").glob("*.md")):
        shutil.copyfile(table, output / table.name)
    report = (run / "official_comparison/comparison.md").read_text()
    report = report.split("## Audit artifacts")[0]
    report = report.replace("`comparison.json`", "`summary.json`")
    report += (
        "## Published evidence\n\n"
        "- [All 61 metric comparisons](official_comparison.csv)\n"
        "- [Local native aggregate scores and coverage](summary.json)\n"
        "- [Category and per-metric aggregates](aggregate_summary.json)\n"
        "- [Evaluated source hashes and runtime](provenance.json)\n"
        "- [Official URLs and verified Git blob hashes](official_sources.json)\n\n"
        "Raw native artifacts, official snapshots, batch logs, training supports and "
        "predictions remain in local runs/results and are excluded from Git.\n"
    )
    (output / "official_comparison.md").write_text(report)
    (output / "README.md").write_text(
        "# Harrier-0.6B: 23 selected-subset evaluation (2026-12-08)\n\n"
        "Harrier-0.6B 단독 baseline 23/23 완료. 새 LA fitting·UA 학습·UEC 2/3단계 "
        "평가는 실행하지 않았습니다.\n\n"
        "모델 revision은 `f9b9dc8d367d443f2479d27aa5d8d2850c0774ee`, "
        "MTEB는 1.38.9입니다. dtype 요청은 auto, 실제 로딩은 BF16이며 "
        "512문장/16,384 padded tokens/64,000,000 attention cost/pad8 동적 배치를 사용했습니다.\n\n"
        "## 결과\n\n"
        "- [Retrieval](table_01_retrieval.md)\n"
        "- [Classification](table_02_classification.md)\n"
        "- [STS](table_03_sts.md)\n"
        "- [Medical](table_04_medical.md)\n"
        "- [공개 Harrier 결과와 동일 subset/split 비교](official_comparison.md)\n"
        "- [전체 native aggregate metrics CSV](metrics.csv)\n\n"
        "AUC@10은 `nauc_ndcg_at_10_max`입니다. 논문 classification AUROC의 "
        "구현 대응은 미확정이며 weighted F1/AP를 AUROC로 바꾸지 않았습니다. "
        "FinancialPhrasebank는 MTEB native train 평가입니다. 클래스당 8개 "
        "support(총24개)로 분류기를 학습하고 이를 포함한2,264개를 평가하므로 "
        "독립 holdout test로 해석하지 않습니다.\n\n"
        "공개 결과와 데이터 revision 17개 일치/6개 불일치, MTEB 버전은 모두 "
        "다릅니다. BIOSSES Spearman은 이번88.0135/공개88.2032이며 정확한 "
        "재현은 주장하지 않습니다. Swiss는 패키지·데이터 revision 변경 없이 "
        "scoped datasets/NumPy compatibility shim으로 재시도했습니다.\n\n"
        "## 검증과 재실행\n\n"
        "23개 선택 단위,50개 분류 trial의 저장된 예측/지표,물리 배치 예산과 "
        "입력 coverage를 확인했습니다. 최종 실행의 OOM retry는0회입니다. "
        "실행 당시 source hash와 runtime은 [provenance](provenance.json)에 "
        "보존했습니다. 문서 정리는 실행 후에 이루어졌습니다.\n\n"
        "실행법은 [Harrier 안내](../../../exp_mteb/HARRIER_BASELINE.md), "
        "UA 검토는 [통합 검토 문서](../../../docs/UEC_UA_INTEGRATION_REVIEW.md)를 보세요.\n"
    )
    print(json.dumps({"datasets": 23, "comparison_cells": 61,
                      "published_files": len(list(output.iterdir())),
                      "output_dir": str(output)}))


if __name__ == "__main__":
    main()
