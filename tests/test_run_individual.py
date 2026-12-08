"""Check the runner boundary without downloading datasets or model weights."""
import json
import importlib.metadata
from pathlib import Path
import random
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest


RUNNER = Path(__file__).resolve().parents[1] / "exp_mteb/run_individual.py"
MODEL = "microsoft/harrier-oss-v1-0.6b"
ALL_TASKS = [
    "SCIDOCS", "LegalBenchCorporateLobbying", "BelebeleRetrieval",
    "WikipediaRetrievalMultilingual", "StackOverflowQA",
    "MedicalQARetrieval", "NFCorpus",
    "FinancialPhrasebankClassification", "SwissJudgementClassification",
    "PoemSentimentClassification", "MassiveIntentClassification",
    "TweetTopicSingleClassification",
    "STSBenchmark", "FinParaSTS", "SICK-R", "STS22.v2", "SemRel24STS",
    "STS12", "STS13", "STS14", "STS15", "STS17", "BIOSSES",
]


@pytest.fixture
def boundary(monkeypatch):
    calls = {}

    def load_model(name, **kwargs):
        calls["model"] = (name, kwargs)
        value = SimpleNamespace(prompts={"sts_query": "native preset"}, default_prompt_name=None,
                                parameters=lambda: iter([SimpleNamespace(dtype="torch.bfloat16")]))
        calls["loaded_model"] = value
        return value

    def get_tasks(tasks):
        calls["tasks"] = tasks
        return tasks

    class Evaluation:
        def __init__(self, tasks):
            calls["evaluation_tasks"] = tasks

        def run(self, model, **kwargs):
            calls["run"] = kwargs

    monkeypatch.setitem(sys.modules, "mteb", SimpleNamespace(
        get_tasks=get_tasks, MTEB=Evaluation))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(
        SentenceTransformer=load_model))
    monkeypatch.setenv("HF_HOME", "/data2/claire/.cache/huggingface")
    monkeypatch.setenv("HF_DATASETS_CACHE", "/data2/claire/.cache/huggingface/datasets")
    pins = {
        "datasets": "2.19.0", "laplace": "0.1", "mteb": "1.38.9",
        "numpy": "2.3.1", "pec": "2.0.1", "sentence_transformers": "5.2.2",
        "tabulate": "0.9.0", "torch": "2.8.0+cu126", "tqdm": "4.67.1",
        "transformers": "4.57.6", "peft": "0.15.2", "tokenizers": "0.22.2",
        "sympy": "1.13.3", "scikit-learn": "1.9.1", "scipy": "1.17.1",
    }
    monkeypatch.setattr(importlib.metadata, "version", lambda name: pins[name])
    return calls


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [str(RUNNER), *map(str, args)])
    runpy.run_path(str(RUNNER), run_name="__main__")


def test_all_dispatches_every_category_to_native_evaluator(monkeypatch, boundary, tmp_path):
    run(monkeypatch, "--task", "all", "--output_folder", tmp_path)
    assert boundary["tasks"] == ALL_TASKS
    assert boundary["model"] == (MODEL, {
        "revision": "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee",
        "model_kwargs": {"dtype": "auto"},
    })
    # Adding custom metrics, splits, language filters, prompts, or similarity
    # here would change the native main evaluation contract.
    assert boundary["run"] == {
        "output_folder": f"{tmp_path}/harrier_reference/{MODEL}", "batch_size": 128,
    }


def test_dry_run_reports_request_without_loading_external_assets(
        monkeypatch, boundary, tmp_path, capsys):
    run(monkeypatch, "--dry_run", "--output_folder", tmp_path / "not-created")
    request = json.loads(capsys.readouterr().out)
    assert request["tasks"] == ALL_TASKS
    assert request["model_name"] == MODEL
    assert request["metrics"]["table_1"]["paper_confidence_variant"] == "unresolved"
    assert request["metrics"]["table_2"]["auroc_status"] == "unavailable_in_native_main"
    assert boundary == {}
    assert not (tmp_path / "not-created").exists()


def test_explicit_task_selection_keeps_native_evaluation_defaults(
        monkeypatch, boundary, tmp_path):
    run(monkeypatch, "--tasks", "PoemSentimentClassification", "NFCorpus",
        "--output_folder", tmp_path)
    assert boundary["tasks"] == ["PoemSentimentClassification", "NFCorpus"]
    assert boundary["run"] == {
        "output_folder": f"{tmp_path}/harrier_reference/{MODEL}", "batch_size": 128,
    }


def test_explicit_data_cache_is_preserved(monkeypatch, boundary, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    run(monkeypatch, "--task", "classification", "--output_folder", tmp_path)
    import os
    assert os.environ["HF_HOME"] == str(tmp_path / "hf")
    assert os.environ["HF_DATASETS_CACHE"] == str(tmp_path / "datasets")


def test_home_cache_is_rejected_before_model_load(monkeypatch, boundary, tmp_path):
    # The real ~/.cache is already a /data symlink; use an unmigrated path.
    monkeypatch.setenv("HF_HOME", "/home/claire/xuec-unmapped-cache-20261207")
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, "--task", "classification", "--output_folder", tmp_path)
    assert error.value.code == 2
    assert "model" not in boundary


def test_different_runtime_is_rejected_before_loading_the_model(
        monkeypatch, boundary, tmp_path):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "99.0")
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, "--task", "classification", "--output_folder", tmp_path)
    assert error.value.code == 2
    assert "model" not in boundary


def test_model_initialization_cannot_shift_native_sampling_seed(
        monkeypatch, boundary, tmp_path):
    model_library = sys.modules["sentence_transformers"]
    task_library = sys.modules["mteb"]
    load = model_library.SentenceTransformer
    resolve = task_library.get_tasks
    evaluate = task_library.MTEB.run

    def initialize_model(name, **kwargs):
        random.seed(17)  # Loading a model may consume/reset RNG state.
        return load(name, **kwargs)

    def initialize_tasks(tasks):
        random.seed(42)  # Native AbsTask constructors reset this seed.
        return resolve(tasks)

    def record_sampling(self, model, **kwargs):
        boundary["sampling_draw"] = random.random()
        return evaluate(self, model, **kwargs)

    monkeypatch.setattr(model_library, "SentenceTransformer", initialize_model)
    monkeypatch.setattr(task_library, "get_tasks", initialize_tasks)
    monkeypatch.setattr(task_library.MTEB, "run", record_sampling)
    run(monkeypatch, "--task", "classification", "--output_folder", tmp_path)
    assert boundary["sampling_draw"] == 0.6394267984578837


@pytest.mark.parametrize("variable", [
    "HF_DATASETS_DOWNLOADED_DATASETS_PATH", "HF_DATASETS_EXTRACTED_DATASETS_PATH",
    "HF_MODULES_CACHE", "HF_METRICS_CACHE", "HF_ASSETS_CACHE", "HF_XET_CACHE",
])
def test_indirect_cache_overrides_cannot_write_to_home(
        variable, monkeypatch, boundary, tmp_path):
    monkeypatch.setenv(variable, "/home/claire/xuec-unmapped-cache-20261207")
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, "--dry_run", "--output_folder", tmp_path)
    assert error.value.code == 2
    assert "model" not in boundary


def test_legacy_hub_cache_is_preserved(monkeypatch, boundary, tmp_path, capsys):
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "existing-hub"))
    run(monkeypatch, "--dry_run", "--output_folder", tmp_path)
    request = json.loads(capsys.readouterr().out)
    assert request["storage"]["HF_HUB_CACHE"] == str(tmp_path / "existing-hub")


def test_unused_laplace_and_pec_do_not_block_single_model_evaluation(
        monkeypatch, boundary, tmp_path):
    installed = importlib.metadata.version

    def baseline_packages(name):
        if name in ("laplace", "pec"):
            raise importlib.metadata.PackageNotFoundError(name)
        return installed(name)

    monkeypatch.setattr(importlib.metadata, "version", baseline_packages)
    run(monkeypatch, "--tasks", "BIOSSES", "--output_folder", tmp_path)
    assert boundary["tasks"] == ["BIOSSES"]
    record = json.loads(next((tmp_path / "harrier_reference" / MODEL / "requests").glob("*.json")).read_text())
    assert record["runtime"]["installed"]["laplace"] is None
    assert record["runtime"]["matches_evaluation_pins"] is True
    assert record["runtime"]["matches_full_reference_pins"] is False


def test_original_bge_runtime_does_not_require_qwen3_transformers(
        monkeypatch, boundary, tmp_path):
    installed = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name:
                        "4.49.0" if name == "transformers" else installed(name))
    run(monkeypatch, "--model_name", "BAAI/bge-base-en-v1.5",
        "--tasks", "BIOSSES", "--output_folder", tmp_path)
    assert boundary["model"] == ("BAAI/bge-base-en-v1.5", {})


def test_dependency_report_reads_the_evaluation_install_file(
        monkeypatch, boundary, tmp_path):
    namespace = runpy.run_path(str(RUNNER))
    report = namespace["runtime_report"]
    monkeypatch.setitem(report.__globals__, "PROJECT_ROOT", tmp_path)
    (tmp_path / "requirements.txt").write_text("torch==2.5.2\ntransformers==4.51.3\n")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/uec_main_reference.json").write_text(json.dumps({
        "requirements_sha256": "original-main-file-hash",
        "pins": {"torch": "2.5.1", "transformers": "4.49.0"},
    }))
    assert report().get("evaluation_pins", {}).get("torch") == "2.5.2"


def test_default_install_preserves_the_completed_harrier_runtime():
    root = RUNNER.parents[1]
    actual = dict(line.strip().split("==", 1)
                  for line in (root / "requirements.txt").read_text().splitlines()
                  if line.strip() and not line.lstrip().startswith("#"))
    packages = json.loads((root / "reports/harrier-0.6b/2026-12-08-upgraded/upgraded_packages.json").read_text())
    normalized = {name.lower().replace("-", "_"): version.split("+", 1)[0]
                  for name, version in packages}
    package_names = ["datasets", "mteb", "numpy", "peft", "scikit-learn", "scipy",
                     "sentence_transformers", "sympy", "tabulate", "tokenizers",
                     "torch", "tqdm", "transformers"]
    expected = {name: normalized[name.replace("-", "_")] for name in package_names}
    expected['mteb'] = json.loads((root/'configs/mteb_2_28_0_reference.json').read_text())['target_version']
    assert actual == expected


def test_reference_encoding_maps_query_and_sts_prompts_without_touching_metrics(
        monkeypatch, boundary, tmp_path, capsys):
    run(monkeypatch, "--dry_run", "--output_folder", tmp_path)
    request = json.loads(capsys.readouterr().out)
    encoding = request.get("encoding", {})
    assert encoding.get("profile") == "harrier_reference"
    assert encoding.get("dtype") == "auto"
    prompts = encoding.get("prompts", {})
    assert prompts.get("NFCorpus-query") == (
        "Instruct: Given a question, retrieve relevant documents that best answer the question\nQuery:")
    assert prompts.get("NFCorpus-passage") == ""
    assert prompts.get("BIOSSES") == "Instruct: Retrieve semantically similar text.\nQuery:"
    # Native 1.38.9 interprets a '-' as a task/prompt-type separator. The STS
    # fallback must cover SICK-R without invalidating the entire prompt map.
    assert prompts.get("STS") == "Instruct: Retrieve semantically similar text\nQuery:"
    assert "SICK-R" not in prompts


def test_main_encoding_profile_preserves_raw_constructor(
        monkeypatch, boundary, tmp_path):
    run(monkeypatch, "--encoder_profile", "main", "--tasks", "BIOSSES",
        "--output_folder", tmp_path)
    assert boundary["model"] == (MODEL, {})
    assert boundary["loaded_model"].prompts == {"sts_query": "native preset"}


def test_reference_profile_is_limited_to_the_pinned_harrier_model(
        monkeypatch, boundary, tmp_path):
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, "--encoder_profile", "harrier_reference", "--model_name",
            "BAAI/bge-base-en-v1.5", "--output_folder", tmp_path)
    assert error.value.code == 2
    assert "model" not in boundary


def test_dry_run_works_without_any_site_packages(boundary, tmp_path):
    result = subprocess.run([sys.executable, "-S", str(RUNNER), "--dry_run",
                             "--output_folder", str(tmp_path)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    request = json.loads(result.stdout)
    assert request["encoding"]["dtype"] == "auto"
    assert request["runtime"]["installed"]["transformers"] is None


def test_main_and_reference_cannot_reuse_each_others_native_results(
        monkeypatch, boundary, tmp_path):
    run(monkeypatch, "--encoder_profile", "main", "--tasks", "BIOSSES",
        "--output_folder", tmp_path)
    main_output = boundary["run"]["output_folder"]
    run(monkeypatch, "--tasks", "BIOSSES", "--output_folder", tmp_path)
    auto_output = boundary["run"]["output_folder"]
    run(monkeypatch, "--encoder_profile", "harrier_reference", "--tasks", "BIOSSES",
        "--output_folder", tmp_path)
    explicit_output = boundary["run"]["output_folder"]
    assert main_output == f"{tmp_path}/{MODEL}"
    assert auto_output == explicit_output == f"{tmp_path}/harrier_reference/{MODEL}"
    assert auto_output != main_output
