"""Probability-based AUROC supplement for sequential native MTEB 1.38.9 calls."""
from contextlib import contextmanager
import hashlib
import importlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import roc_auc_score


METRIC_PROTOCOL = {
    'source': 'https://arxiv.org/pdf/2507.20718v4',
    'section': 'B.4.3',
    'score_input': 'predict_proba from the same fitted native logistic classifier',
    'binary_positive_class': 'classifier.classes_[1]',
    'multiclass_primary': 'macro One-vs-Rest across all classifier classes',
    'additional_metric': 'weighted One-vs-Rest',
    'missing_class_policy': 'undefined; no class exclusion or fabricated columns',
    'trial_aggregation': 'native mean over 10 trials, including undefined values',
    'paper_reduction_confirmed': False,
    'paper_table_2_metric_identity_confirmed': False,
    'native_training_and_predictions_unchanged': True,
}


def probability_auroc(y_true, probabilities, classes):
    """Compute class-discrimination AUROC; never use hard predictions as scores."""
    truth, probs, labels = np.asarray(y_true), np.asarray(probabilities), np.asarray(classes)
    if (truth.ndim != 1 or not len(truth) or labels.ndim != 1 or not len(labels)
            or len(np.unique(labels)) != len(labels)
            or probs.shape != (len(truth), len(labels))
            or not np.all(np.isfinite(probs)) or np.any(probs < 0) or np.any(probs > 1)
            or not np.allclose(probs.sum(axis=1), 1, rtol=1e-5, atol=1e-7)):
        raise ValueError('Invalid labels or probability matrix')
    audit = {'classes': labels.tolist(), 'n_test': len(truth),
             'class_counts': [int(np.sum(truth == label)) for label in labels],
             'reduction': 'binary' if len(labels) == 2 else 'macro_ovr',
             'status': 'defined'}
    if not np.all(np.isin(truth, labels)):
        audit['status'] = 'evaluation_class_absent_from_classifier'
    elif len(labels) < 2 or any(count == 0 for count in audit['class_counts']):
        audit['status'] = 'class_absent_from_evaluation'
    if audit['status'] != 'defined':
        return {'auroc': float('nan'), 'auroc_weighted': float('nan')}, audit
    if len(labels) == 2:
        audit['positive_class'] = labels[1].item()
        value = float(roc_auc_score(truth == labels[1], probs[:, 1]))
        return {'auroc': value, 'auroc_weighted': value}, audit
    # Each indicator column uses exactly the corresponding probability column.
    indicator = (truth[:, None] == labels[None, :]).astype(int)
    return {'auroc': float(roc_auc_score(indicator, probs, average='macro')),
            'auroc_weighted': float(roc_auc_score(indicator, probs, average='weighted'))}, audit


@contextmanager
def observe_native_auroc(audit_dir, *, capture_only=False):
    """Observe actual fitted native classifiers; restore all hooks on exit.

    This context is for a single sequential evaluation process, not threads.
    Original fitting, predict, score calculation, support sampling and encode
    caching run in upstream code. predict_proba is an additional read only call.
    """
    native = importlib.import_module('mteb.evaluation.evaluators.ClassificationEvaluator')
    abstask = importlib.import_module('mteb.abstasks.AbsTaskClassification')
    original_evaluator = abstask.logRegClassificationEvaluator
    original_classifier = native.LogisticRegression
    original_subset = abstask.AbsTaskClassification._evaluate_subset
    audit_dir = Path(audit_dir)
    sequence = 0
    unit = None

    def audited_subset(task, model, dataset, eval_split='test', train_split='train', **kwargs):
        nonlocal unit
        if dataset is task.dataset:
            subset = 'default'
        else:
            matches = [key for key, value in task.dataset.items() if value is dataset]
            if len(matches) != 1:
                raise RuntimeError('Cannot attribute native dataset to its language subset')
            subset = matches[0]
        previous = unit
        unit = dict(hf_subset=subset, eval_split=eval_split, trial=0, references=[])
        try:
            result = original_subset(task, model, dataset, eval_split, train_split, **kwargs)
            # Native numerical averaging has finished. Attach provenance only
            # afterward, and serialize undefined diagnostic metrics as null.
            for trial, reference in zip(result['scores_per_experiment'], unit['references'], strict=True):
                trial['prediction_audit'] = reference
                for key in ('auroc', 'auroc_weighted'):
                    if key in trial and not np.isfinite(trial[key]):
                        trial[key] = None
            for key in ('auroc', 'auroc_weighted'):
                if key in result and not np.isfinite(result[key]):
                    result[key] = None
            return result
        finally:
            unit = previous

    class ObservedEvaluator(original_evaluator):
        def __call__(self, model, test_cache=None):
            nonlocal sequence
            captured = []

            class CapturedClassifier(original_classifier):
                def predict(clf, features):
                    prediction = super().predict(features)
                    captured.append((clf.classes_.copy(), clf.predict_proba(features), prediction.copy()))
                    return prediction

            native.LogisticRegression = CapturedClassifier
            try:
                scores, cache = super().__call__(model, test_cache=test_cache)
            finally:
                native.LogisticRegression = original_classifier
            if len(captured) != 1:
                raise RuntimeError('Expected exactly one native classifier prediction')
            classes, probabilities, predictions = captured[0]
            if capture_only:
                metrics = {}
                audit = dict(classes=classes.tolist(), n_test=len(self.y_test),
                             status='predictions_captured; paper_AUROC_not_interpreted')
            else:
                metrics, audit = probability_auroc(self.y_test, probabilities, classes)
            sequence += 1
            if unit is not None:
                unit['trial'] += 1
                audit.update(hf_subset=unit['hf_subset'], eval_split=unit['eval_split'], trial=unit['trial'])
            audit.update(task_name=self.task_name, sequence=sequence,
                         metrics={k: v if np.isfinite(v) else None for k,v in metrics.items()},
                         training_support_sha256=hashlib.sha256(json.dumps(
                             [list(self.sentences_train), np.asarray(self.y_train).tolist()],
                             ensure_ascii=False).encode()).hexdigest())
            directory = audit_dir / self.task_name
            directory.mkdir(parents=True, exist_ok=True)
            stem = str(time.time_ns())
            np.savez_compressed(directory / (stem + '.npz'),
                                y_true=np.asarray(self.y_test), classes=classes,
                                probabilities=probabilities, y_pred=predictions,
                                y_train=np.asarray(self.y_train),
                                train_texts=np.asarray(self.sentences_train,dtype=str))
            audit_file = directory / (stem + '.json')
            audit_file.write_text(
                json.dumps(audit, indent=2, ensure_ascii=False) + '\n')
            if unit is not None:
                unit['references'].append(str(audit_file.resolve()))
            scores.update(metrics)
            return scores, cache

    abstask.logRegClassificationEvaluator = ObservedEvaluator
    abstask.AbsTaskClassification._evaluate_subset = audited_subset
    try:
        yield
    finally:
        abstask.logRegClassificationEvaluator = original_evaluator
        native.LogisticRegression = original_classifier
        abstask.AbsTaskClassification._evaluate_subset = original_subset
