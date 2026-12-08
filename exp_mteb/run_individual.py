"""Individual-model evaluation using the native UEC main/MTEB protocol."""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN_COMMIT = "1235269c727832a5d17bb1cefba80ce125eb2912"

RETRIEVAL_TASKS = [
    "SCIDOCS", "LegalBenchCorporateLobbying", "BelebeleRetrieval",
    "WikipediaRetrievalMultilingual", "StackOverflowQA",
    "MedicalQARetrieval", "NFCorpus",
]
CLASSIFICATION_TASKS = [
    "FinancialPhrasebankClassification", "SwissJudgementClassification",
    "PoemSentimentClassification", "MassiveIntentClassification",
    "TweetTopicSingleClassification",
]
STS_TASKS = [
    "STSBenchmark", "FinParaSTS", "SICK-R", "STS22.v2", "SemRel24STS",
    "STS12", "STS13", "STS14", "STS15", "STS17", "BIOSSES",
]
TASK_GROUPS = {
    "retrieval": RETRIEVAL_TASKS,
    "classification": CLASSIFICATION_TASKS,
    "sts": STS_TASKS,
}
ALL_TASKS = RETRIEVAL_TASKS + CLASSIFICATION_TASKS + STS_TASKS


def data_path(value, name):
    """Resolve symlinks before enforcing the user's bulk-storage policy."""
    path = Path(os.path.expandvars(value)).expanduser().resolve()
    if not any(path.is_relative_to(Path(root)) for root in ("/data1", "/data2")):
        raise ValueError(f"{name} must resolve under /data1 or /data2: {path}")
    return path


def configure_storage():
    defaults = {
        "HF_HOME": "/data2/claire/.cache/huggingface",
        "XDG_CACHE_HOME": "/data1/claire/cache",
        "TMPDIR": "/data1/claire/tmp",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    hf_home = data_path(os.environ["HF_HOME"], "HF_HOME")
    os.environ.setdefault("HF_DATASETS_CACHE", str(hf_home / "datasets"))
    os.environ.setdefault("HF_HUB_CACHE", os.environ.get(
        "HUGGINGFACE_HUB_CACHE", str(hf_home / "hub")))
    keys = [*defaults, "HF_DATASETS_CACHE", "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE", "HF_ASSETS_CACHE", "HUGGINGFACE_ASSETS_CACHE",
            "HF_XET_CACHE", "HF_MODULES_CACHE", "HF_METRICS_CACHE",
            "HF_DATASETS_DOWNLOADED_DATASETS_PATH", "HF_DATASETS_EXTRACTED_DATASETS_PATH",
            "TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE",
            "PYTORCH_PRETRAINED_BERT_CACHE", "SENTENCE_TRANSFORMERS_HOME", "TORCH_HOME"]
    return {key: str(data_path(os.environ[key], key))
            for key in keys if key in os.environ}


def runtime_report(model_name="microsoft/harrier-oss-v1-0.6b", *, target_mteb=None):
    evaluation_file = PROJECT_ROOT / "requirements.txt"
    main_reference = json.loads((PROJECT_ROOT / "configs/uec_main_reference.json").read_text())

    def read_pins(filename):
        return dict(line.strip().split("==", 1)
                    for line in (PROJECT_ROOT / filename).read_text().splitlines()
                    if line.strip() and not line.lstrip().startswith("#"))

    main_pins = main_reference["pins"]
    expected = read_pins("requirements.txt")
    if target_mteb is not None:
        expected['mteb'] = target_mteb
    harrier_reference = dict(main_pins)
    harrier_reference["transformers"] = expected["transformers"]
    is_harrier = model_name.lower().rstrip("/") == "microsoft/harrier-oss-v1-0.6b"
    reference = harrier_reference if is_harrier else main_pins
    if not is_harrier:
        expected["transformers"] = main_pins["transformers"]
    installed = {}
    for package in sorted(main_pins.keys() | reference.keys() | expected.keys()):
        try:
            installed[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed[package] = None
    def mismatches(pins):
        return {package: {"expected": pin, "installed": installed[package]}
                for package, pin in pins.items()
                if (installed[package] or "").split("+", 1)[0] != pin}

    full_mismatches, evaluation_mismatches = mismatches(reference), mismatches(expected)
    return {
        "main_requirements_sha256": main_reference["requirements_sha256"],
        "evaluation_requirements_sha256": hashlib.sha256(evaluation_file.read_bytes()).hexdigest(),
        "main_requirements_source": main_reference.get("source_url"),
        "main_pins": main_pins,
        "profile": "harrier" if is_harrier else "main",
        "harrier_reference_pins": harrier_reference,
        "evaluation_pins": expected,
        "unused_main_requirements": sorted(main_pins.keys() - expected.keys()),
        "compatibility_exception": {package: {"main": main_pins.get(package),
            "runtime": pin} for package, pin in reference.items()
            if main_pins.get(package) != pin},
        "installed": installed,
        "full_reference_mismatches": full_mismatches,
        "evaluation_mismatches": evaluation_mismatches,
        "matches_full_reference_pins": not full_mismatches,
        "matches_evaluation_pins": not evaluation_mismatches,
    }


def native_task_protocol(task):
    """Inspect native task metadata without loading evaluation examples."""
    result = {
        "name": task.metadata.name,
        "kind": task.metadata.type,
        "hf_subsets": task.hf_subsets,
        "eval_splits": task.metadata.eval_splits,
        "seed": task.seed,
        "dataset": task.metadata.dataset,
    }
    result["evaluation_units"] = len(result["hf_subsets"]) * len(result["eval_splits"])
    if task.metadata.type == "Classification":
        result["classifier"] = task.method
        result["n_experiments"] = task.n_experiments
        result["samples_per_label"] = task.samples_per_label
    return result


def encoding_report(profile, model_name, names, transformers_version):
    is_harrier = model_name.lower().rstrip("/") == "microsoft/harrier-oss-v1-0.6b"
    if profile == "auto":
        profile = "harrier_reference" if is_harrier else "main"
    if profile == "main":
        return {"profile": "main", "model_options": {}, "prompts": None,
                "dtype": "native main constructor default"}
    if not is_harrier:
        raise ValueError("harrier_reference encoding requires microsoft/harrier-oss-v1-0.6b")
    source = PROJECT_ROOT / "configs/harrier_0_6b_reference_encoding.json"
    spec = json.loads(source.read_text())
    prompts = {}
    for name in names:
        task = spec["tasks"][name]
        prompt = spec["prompt_template"].format(instruction=task["instruction"])
        if task["kind"] == "Retrieval":
            prompts[f"{name}-query"] = prompt
            prompts[f"{name}-passage"] = ""
        else:
            # Native 1.38.9 splits prompt-map keys at '-'. SICK-R uses its
            # matching STS fallback so this name cannot invalidate every key.
            prompts["STS" if name == "SICK-R" else name] = prompt
    version = tuple(int(p) for p in transformers_version.split(".")[:2])
    dtype_key = "dtype" if version >= (4, 56) else "torch_dtype"
    return {"profile": profile, "dtype": "auto", "prompts": prompts,
            "model_options": {"revision": spec["revision"],
                              "model_kwargs": {dtype_key: "auto"}},
            "source": str(source.relative_to(PROJECT_ROOT)),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "source_model_metadata": spec["source_model_metadata"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", default="microsoft/harrier-oss-v1-0.6b")
    parser.add_argument("--task", default="all", choices=[*TASK_GROUPS, "all"])
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS,
                        help="Explicit task selection; overrides --task.")
    parser.add_argument("--output_folder", default="results")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--encoder_profile", choices=["auto", "main", "harrier_reference"],
                        default="auto", help="Harrier uses pinned official instructions and dtype=auto; main preserves the raw constructor.")
    inspection = parser.add_mutually_exclusive_group()
    inspection.add_argument("--dry_run", action="store_true",
                            help="Print the request without importing MTEB or loading assets.")
    inspection.add_argument("--check_protocol", action="store_true",
                            help="Resolve native task metadata without loading weights or datasets.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    names = args.tasks or (ALL_TASKS if args.task == "all" else TASK_GROUPS[args.task])
    if len(names) != len(set(names)):
        parser.error("--tasks must not contain duplicates")
    try:
        output_root = data_path(args.output_folder, "output_folder")
        storage = configure_storage()
        runtime = runtime_report(args.model_name, target_mteb='1.38.9')
        encoding = encoding_report(args.encoder_profile, args.model_name, names,
            runtime["installed"]["transformers"] or runtime["evaluation_pins"]["transformers"])
        prefix = output_root if encoding["profile"] == "main" else output_root / encoding["profile"]
        output = data_path(f"{prefix}/{args.model_name}", "model output")
        if not output.is_relative_to(output_root):
            raise ValueError("Model output must stay inside output_folder")
    except ValueError as error:
        parser.error(str(error))

    request = {
        "main_commit": MAIN_COMMIT,
        "model_name": args.model_name,
        "tasks": names,
        "task_count": len(names),
        "batch_size": args.batch_size,
        "output_folder": str(output),
        "runtime": runtime,
        "encoding": encoding,
        "storage": storage,
        "evaluation_policy": {
            "splits": "native task metadata; no override",
            "language_subsets": "all native subsets; no filter",
            "classifier_sampling_seed": "native MTEB defaults; no override",
            "prompts": "raw native defaults" if encoding["profile"] == "main" else
                       "official Harrier task instructions; retrieval passages receive no instruction",
            "similarity": "native model/MTEB behavior; no override",
            "metric_keys": "native MTEB outputs; no renaming or substitution",
        },
        "metrics": {
            "table_1": {
                "auc_definition": "normalized nDCG@10 versus query-abstention area",
                "native_keys": [f"nauc_ndcg_at_10_{name}" for name in ("max", "std", "diff1")],
                "paper_confidence_variant": "unresolved",
            },
            "table_2": {
                "auroc_status": "unavailable_in_native_main",
                "paper_protocol_status": "unresolved: no AUROC code or multiclass reduction/missing-class policy",
                "native_metrics": ["accuracy", "f1", "f1_weighted", "ap (binary)", "ap_weighted (binary)"],
                "ap_is_auroc": False,
            },
        },
        "paper_tables_1_2_exact_reproduction_verified": False,
    }
    if args.dry_run:
        print(json.dumps(request, indent=2, ensure_ascii=False))
        return

    # Inspection may use the existing reproduction environment; evaluation
    # requires the declared pins rather than silently mixing runtimes.
    if request["runtime"]["installed"]["mteb"] != "1.38.9":
        parser.error("Legacy runner requires MTEB 1.38.9; use the archived environment in exp_mteb/HARRIER_BASELINE.md. Current root requirements use run_paper_v2.py.")
    if not args.check_protocol and request["runtime"]["evaluation_mismatches"]:
        parser.error("Legacy runtime differs from its declared pins; inspect --dry_run and the archived environment in exp_mteb/HARRIER_BASELINE.md")

    import mteb

    if args.check_protocol:
        tasks = mteb.get_tasks(tasks=names)
        request["resolved_tasks"] = [native_task_protocol(task) for task in tasks]
        request["evaluation_units"] = sum(task["evaluation_units"] for task in request["resolved_tasks"])
        print(json.dumps(request, indent=2, ensure_ascii=False))
        return

    from sentence_transformers import SentenceTransformer

    output.mkdir(parents=True, exist_ok=True)
    records = output / "requests"
    records.mkdir(exist_ok=True)
    request_file = records / f"{time.time_ns()}.json"
    request_file.write_text(
        json.dumps(request, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Keep native evaluation; model-specific input formatting and dtype are
    # explicit, separately recorded exceptions for the new Harrier model.
    model = SentenceTransformer(args.model_name, **encoding["model_options"])
    if encoding["prompts"] is not None:
        model.prompts = encoding["prompts"]
        model.default_prompt_name = None
    encoding["actual_dtype"] = str(next(model.parameters()).dtype)
    request_file.write_text(json.dumps(request, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Main constructs tasks after the model. AbsTask constructors seed the
    # sampler, so model initialization must not happen after that reset.
    tasks = mteb.get_tasks(tasks=names)
    evaluation = mteb.MTEB(tasks=tasks)
    evaluation.run(model, output_folder=str(output), batch_size=args.batch_size)
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
