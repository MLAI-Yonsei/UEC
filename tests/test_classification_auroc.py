"""Check probability AUROC and preservation of real native MTEB classification."""
import importlib
import importlib.util
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest


SOURCE = Path(__file__).resolve().parents[1] / 'exp_mteb/classification_auroc.py'
requires_v1 = pytest.mark.skipif(metadata.version('mteb') != '1.38.9',
                                 reason='Archived MTEB1 native hook; the MTEB2 hook has its own tests')


def supplement():
    assert SOURCE.exists(), 'Probability-based native AUROC supplement is missing'
    spec = importlib.util.spec_from_file_location('classification_auroc', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_binary_auroc_uses_probabilities_even_when_all_hard_predictions_are_negative():
    # All p(positive)<0.5, yet every positive outranks every negative: AUC=1.
    metrics, audit = supplement().probability_auroc(
        [-3, -3, 7, 7], [[.9,.1],[.8,.2],[.6,.4],[.7,.3]], [-3,7])
    assert metrics['auroc'] == 1.0
    assert audit['positive_class'] == 7
    assert audit['status'] == 'defined'


def test_multiclass_auroc_uses_noncontiguous_classifier_labels_in_column_order():
    metrics, audit = supplement().probability_auroc(
        [2,4,8,2,4,8],
        [[.8,.1,.1],[.1,.8,.1],[.1,.1,.8],[.7,.2,.1],[.2,.7,.1],[.2,.1,.7]],
        [2,4,8])
    assert metrics['auroc'] == 1.0
    assert metrics['auroc_weighted'] == 1.0
    assert audit['reduction'] == 'macro_ovr'


@pytest.mark.parametrize('labels,reason', [([0,0,1,1],'class_absent_from_evaluation'),
                                         ([0,1,2,3],'evaluation_class_absent_from_classifier')])
def test_missing_classes_are_explicitly_undefined(labels, reason):
    metrics, audit = supplement().probability_auroc(labels, [[.5,.3,.2]]*4, [0,1,2])
    assert np.isnan(metrics['auroc'])
    assert audit['status'] == reason


def test_malformed_probability_rows_are_rejected():
    with pytest.raises(ValueError, match='probabilit'):
        supplement().probability_auroc([0,1], [[.8,.8],[.1,.9]], [0,1])


class Embeddings:
    def encode(self, texts, **kwargs):
        # Deterministic fixed embeddings replace only model inference.
        values = {'a':[2.,0.], 'b':[1.5,.2], 'c':[0.,2.], 'd':[.2,1.5],
                  'e':[1.,.1], 'f':[.1,1.], 'g':[.8,.2], 'h':[.2,.8],
                  'i':[-2.,-2.], 'j':[-1.,-1.]}
        return np.array([values[t] for t in texts])


def evaluator(cls):
    return cls(['a','b','c','d'], [0,0,1,1], ['e','f','g','h'], [0,1,0,1],
               task_name='PoemSentimentClassification', seed=42)


@requires_v1
def test_observer_preserves_native_scores_and_test_cache_and_restores_classes(tmp_path):
    native = importlib.import_module('mteb.evaluation.evaluators.ClassificationEvaluator')
    task = importlib.import_module('mteb.abstasks.AbsTaskClassification')
    original_evaluator = task.logRegClassificationEvaluator
    original_classifier = native.LogisticRegression
    baseline, baseline_cache = evaluator(original_evaluator)(Embeddings())
    with supplement().observe_native_auroc(tmp_path):
        observed, cache = evaluator(task.logRegClassificationEvaluator)(Embeddings())
        cached_scores, reused = evaluator(task.logRegClassificationEvaluator)(Embeddings(), test_cache=cache)
    assert {k: observed[k] for k in baseline} == baseline
    assert {k: cached_scores[k] for k in baseline} == baseline
    np.testing.assert_array_equal(cache, baseline_cache)
    assert reused is cache
    assert observed['auroc'] == 1.0
    assert task.logRegClassificationEvaluator is original_evaluator
    assert native.LogisticRegression is original_classifier
    artifacts = list(tmp_path.rglob('*.npz'))
    assert len(artifacts) == 2
    saved = np.load(artifacts[0])
    np.testing.assert_array_equal(saved['classes'], [0,1])
    np.testing.assert_array_equal(saved['y_true'], [0,1,0,1])
    assert saved['probabilities'].shape == (4,2)


@requires_v1
def test_native_classes_are_restored_when_model_inference_fails(tmp_path):
    native = importlib.import_module('mteb.evaluation.evaluators.ClassificationEvaluator')
    task = importlib.import_module('mteb.abstasks.AbsTaskClassification')
    original_evaluator, original_classifier = task.logRegClassificationEvaluator, native.LogisticRegression
    class BrokenModel:
        def encode(self, *args, **kwargs):
            raise RuntimeError('inference failed')
    with pytest.raises(RuntimeError, match='inference failed'):
        with supplement().observe_native_auroc(tmp_path):
            evaluator(task.logRegClassificationEvaluator)(BrokenModel())
    assert task.logRegClassificationEvaluator is original_evaluator
    assert native.LogisticRegression is original_classifier


def test_supplement_cannot_reuse_native_output_tree(tmp_path, monkeypatch):
    entry = SOURCE.with_name('run_classification_auroc.py')
    assert entry.exists(), 'Separate AUROC entrypoint is missing'
    monkeypatch.syspath_prepend(str(SOURCE.parent))
    spec = importlib.util.spec_from_file_location('auroc_entry', entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    first = module.supplement_output(tmp_path / 'results')
    assert first != tmp_path / 'results'
    assert module.supplement_output(first) == first


@requires_v1
def test_observer_accepts_actual_massive_string_class_labels(tmp_path):
    task = importlib.import_module('mteb.abstasks.AbsTaskClassification')
    with supplement().observe_native_auroc(tmp_path):
        instance=task.logRegClassificationEvaluator(
            ['a','c','i'], ['alarm_set','audio_volume_mute','weather_query'],
            ['e','f','j'], ['alarm_set','audio_volume_mute','weather_query'],
            task_name='MassiveIntentClassification', seed=42)
        scores, _ = instance(Embeddings())
    assert scores['accuracy'] == 1.0
    assert scores['auroc'] == 1.0
    audit=np.load(next(tmp_path.rglob('*.npz')))
    assert audit['y_train'].tolist() == ['alarm_set','audio_volume_mute','weather_query']


@requires_v1
def test_native_subset_artifacts_have_unit_identity_and_strict_json(tmp_path):
    import mteb
    from datasets import Dataset, DatasetDict
    task=mteb.get_task('PoemSentimentClassification')
    task.dataset=DatasetDict({
        'train':Dataset.from_dict({'text':['a','c','i','b'],'label':[0,1,2,3]}),
        'test':Dataset.from_dict({'text':['e','f','j'],'label':[0,1,2]})})
    task.data_loaded=True
    with supplement().observe_native_auroc(tmp_path):
        result=task.evaluate(Embeddings(),eval_split='test')['default']
    import json
    json.dumps(result,allow_nan=False)
    assert result['auroc'] is None
    for number, trial in enumerate(result['scores_per_experiment'],1):
        audit=json.loads(Path(trial['prediction_audit']).read_text())
        assert (audit['hf_subset'],audit['eval_split'],audit['trial'])==('default','test',number)
        assert trial['auroc'] is None


def test_each_supplement_invocation_has_a_new_producer_directory(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(SOURCE.parent))
    import run_classification_auroc as entry
    first=entry.create_invocation(tmp_path)
    marker=first/'old-result.json'
    marker.write_text('{}')
    second=entry.create_invocation(tmp_path)
    assert first!=second and first.is_dir() and second.is_dir()
    assert marker.read_text()=='{}'
