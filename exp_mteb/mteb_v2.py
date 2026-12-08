"""Small MTEB 2.28 boundary; native sampling, fitting and metrics are untouched."""
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from classification_auroc import probability_auroc


VERSION='2.28.0'
REQUIRED_METRICS={
    'Retrieval':('ndcg_at_10','recall_at_100','nauc_ndcg_at_10_max',
                 'nauc_ndcg_at_10_std','nauc_ndcg_at_10_diff1'),
    'Classification':('accuracy','f1'),
    'STS':('cosine_spearman',),
}


def reference_prompts(prompts):
    """Translate only the renamed passage key, retaining exact prompt bytes."""
    result={key.removesuffix('-passage')+'-document' if key.endswith('-passage') else key:value
            for key,value in prompts.items()}
    if 'SICK-R' not in result and 'STS' in result:
        result['SICK-R']=result['STS']
    return result


def validate_result(result,name,selection,revision,metrics):
    if result['mteb_version']!=VERSION:
        raise ValueError('native result version differs from pinned '+VERSION)
    if result['task_name']!=name or result['dataset_revision']!=revision:
        raise ValueError('native task/revision differs from the resolved source')
    units=[(split,row['hf_subset']) for split,rows in result['scores'].items() for row in rows]
    if units!=[(selection['split'],selection['hf_subset'])]:
        raise ValueError('native result coverage must contain exactly one requested subset/split row')
    score=result['scores'][selection['split']][0]
    for metric in (metrics,) if isinstance(metrics,str) else metrics:
        value=score.get(metric)
        if not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value):
            raise ValueError('native reported metric is missing or not finite: '+metric)


def selected_protocol(task):
    value=dict(name=task.metadata.name,kind=task.metadata.type,
               dataset=task.metadata.dataset,hf_subsets=task.hf_subsets,
               eval_splits=task.eval_splits,seed=task.seed,main_score=task.metadata.main_score)
    if task.metadata.type=='Classification':
        constructor=task.evaluator_model.get_params()
        # Native _evaluate_subset sets random_state=self.seed before fitting.
        value.update(classifier=type(task.evaluator_model).__name__,
                     classifier_constructor_parameters=constructor,
                     classifier_fit_parameters=dict(constructor,random_state=task.seed),
                     n_experiments=task.n_experiments,samples_per_label=task.samples_per_label,
                     sampling='native 2.28.0 _undersample_data; new RandomState(seed) per draw',
                     training_encoding='native union of selected supports across all trials')
    return value


def input_coverage(task,selection):
    subset,split=selection['hf_subset'],selection['split']
    dataset=task.dataset
    dataset=dataset[subset] if subset in dataset else dataset
    data=dataset[split]
    def digest(value):
        return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    if task.metadata.type=='Retrieval':
        query_ids=list(map(str,data['queries']['id']));corpus_ids=list(map(str,data['corpus']['id']))
        qrels=data['relevant_docs']
        return dict(query_count=len(query_ids),corpus_count=len(corpus_ids),
                    judged_query_count=len(qrels),qrel_pair_count=sum(len(v) for v in qrels.values()),
                    query_ids_sha256=digest(sorted(query_ids)),corpus_ids_sha256=digest(sorted(corpus_ids)))
    columns=([task.input_column_name,task.label_column_name] if task.metadata.type=='Classification'
             else [*task.column_names,'score'])
    return dict(evaluation_rows=len(data),dataset_fingerprint=getattr(data,'_fingerprint',None),
                ordered_inputs_sha256=digest({k:list(data[k]) for k in columns}))


@contextmanager
def observe_coverage(task,selection):
    """Capture actual loaded inputs before native evaluate releases its data."""
    original=task.load_data
    captured={}
    @wraps(original)
    def loaded(*args,**kwargs):
        result=original(*args,**kwargs)
        captured.update(input_coverage(task,selection))
        return result
    task.load_data=loaded
    try:
        yield captured
    finally:
        task.load_data=original


@contextmanager
def observe_classification(task,audit_dir,*,task_name,subset,split):
    """Observe the actual fitted native estimator after each original trial.

    Unlike the v1 hook, this touches only the selected task instance. No clone,
    RNG call, training/index mutation or native-score injection is performed.
    Probability AUROC and missing-class policy remain separate from native keys.
    """
    original=task._run_experiment
    records=[]
    audit_dir=Path(audit_dir)
    @wraps(original)
    def observed(train,evaluation,train_embeddings,test_embeddings,**kwargs):
        scores,predictions=original(train,evaluation,train_embeddings,test_embeddings,**kwargs)
        classifier=task.evaluator_model
        probabilities=classifier.predict_proba(test_embeddings)
        classes=np.asarray(classifier.classes_)
        truth=np.asarray(evaluation[task.label_column_name])
        y_train=np.asarray(train[task.label_column_name])
        texts=list(train[task.input_column_name])
        metrics,details=probability_auroc(truth,probabilities,classes)
        eligible=[i for i,c in enumerate(classes) if 0<np.sum(truth==c)<len(truth)]
        observed_auc=(float(np.mean([roc_auc_score(truth==classes[i],probabilities[:,i]) for i in eligible]))
                      if eligible else float('nan'))
        metrics['auroc_observed_classes']=observed_auc
        metrics={k:float(v) if np.isfinite(v) else None for k,v in metrics.items()}
        audit_dir.mkdir(parents=True,exist_ok=True)
        stem=str(time.time_ns()); archive=audit_dir/(stem+'.npz')
        np.savez_compressed(archive,y_true=truth,classes=classes,probabilities=probabilities,
                            y_pred=np.asarray(predictions),y_train=y_train,train_texts=np.asarray(texts,dtype=str))
        record=dict(task_name=task_name,hf_subset=subset,eval_split=split,trial=len(records)+1,
                    classifier_fit_parameters=classifier.get_params(),
                    metrics=metrics,**details,evaluated_class_count=len(eligible),
                    training_support_sha256=hashlib.sha256(json.dumps([texts,y_train.tolist()],ensure_ascii=False).encode()).hexdigest(),
                    archive_file=str(archive.resolve()),
                    archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                    native_training_and_metrics_unchanged=True)
        (audit_dir/(stem+'.json')).write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        records.append(record)
        return scores,predictions
    task._run_experiment=observed
    try:
        yield records
    finally:
        task._run_experiment=original
