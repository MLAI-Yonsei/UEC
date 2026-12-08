"""The new native evaluator adapter must preserve instructions and predictions."""
import importlib.util
import json
from pathlib import Path
import sys
from importlib import metadata
import os

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'exp_mteb/mteb_v2.py'


def helper():
    assert SOURCE.exists(), 'MTEB 2.x boundary is missing'
    sys.path.insert(0,str(SOURCE.parent))
    spec=importlib.util.spec_from_file_location('mteb_v2_test',SOURCE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_prompt_key_migration_preserves_exact_text_and_handles_sick_r():
    module=helper()
    old={'BelebeleRetrieval-query':'instruction\nQuery:','BelebeleRetrieval-passage':'',
         'STS':'fallback','BIOSSES':'biosses-specific'}
    result=module.reference_prompts(old)
    assert result['BelebeleRetrieval-document']==''
    assert result['BelebeleRetrieval-query']==old['BelebeleRetrieval-query']
    assert result['SICK-R']=='fallback'
    assert result['BIOSSES']=='biosses-specific'
    assert old.get('SICK-R') is None


def test_probability_observer_leaves_native_results_and_global_rng_unchanged(tmp_path):
    module=helper()
    class Task:
        input_column_name='text';label_column_name='label'
        evaluator_model=LogisticRegression(max_iter=100,random_state=42)
        def _run_experiment(self,train,evaluation,train_x,test_x,**kwargs):
            self.evaluator_model.fit(train_x,train['label'])
            predictions=self.evaluator_model.predict(test_x)
            self.native_scores={'accuracy':accuracy_score(evaluation['label'],predictions)}
            return self.native_scores,predictions.tolist()
    task=Task(); original=task._run_experiment
    train={'text':['a','b','c','d'],'label':[0,0,1,1]}
    evaluation={'text':['e','f'],'label':[0,1]}
    np.random.seed(42);before=np.random.get_state()
    with module.observe_classification(task,tmp_path,task_name='Toy',subset='default',split='test') as audits:
        scores,predictions=task._run_experiment(train,evaluation,np.array([[-2],[-1],[1],[2]]),np.array([[-1],[1]]))
    after=np.random.get_state()
    assert task._run_experiment==original
    assert scores is task.native_scores and scores=={'accuracy':1.0}
    assert predictions==[0,1]
    assert len(audits)==1 and audits[0]['metrics']['auroc']==1
    assert audits[0]['classifier_fit_parameters']['random_state']==42
    assert np.array_equal(before[1],after[1]) and before[2:]==after[2:]
    with np.load(audits[0]['archive_file'],allow_pickle=False) as data:
        assert data['probabilities'].shape==(2,2)
        assert data['train_texts'].tolist()==train['text']


def test_only_exact_pinned_evaluator_version_and_selected_result_are_accepted():
    module=helper()
    task='FinancialPhrasebankClassification'; selection={'hf_subset':'default','split':'train'}
    revision=json.loads((ROOT/'configs/mteb_2_28_0_reference.json').read_text())['tasks']
    revision=next(r['versions']['2.28.0']['dataset']['revision'] for r in revision if r['task']==task)
    value={'task_name':task,'mteb_version':'2.28.0','dataset_revision':revision,
           'scores':{'train':[{'hf_subset':'default','accuracy':.9}]}}
    module.validate_result(value,task,selection,revision,'accuracy')
    for bad in ['1.38.9','2.26.20','2.28.1']:
        with pytest.raises(ValueError,match='version'):
            module.validate_result(dict(value,mteb_version=bad),task,selection,revision,'accuracy')
    with pytest.raises(ValueError,match='coverage|subset|split'):
        module.validate_result(dict(value,scores={'test':value['scores']['train']}),task,selection,revision,'accuracy')


def test_result_guard_rejects_duplicate_units_and_missing_reported_metrics():
    module=helper()
    selection={'hf_subset':'default','split':'test'}
    row={'hf_subset':'default','ndcg_at_10':.8,'recall_at_100':.9,
         'nauc_ndcg_at_10_max':.4,'nauc_ndcg_at_10_std':.3,'nauc_ndcg_at_10_diff1':.2}
    value={'task_name':'Toy','mteb_version':'2.28.0','dataset_revision':'abc','scores':{'test':[row]}}
    with pytest.raises(ValueError,match='coverage|exactly one'):
        module.validate_result(dict(value,scores={'test':[row,row]}),'Toy',selection,'abc','ndcg_at_10')
    module.validate_result(value,'Toy',selection,'abc',module.REQUIRED_METRICS['Retrieval'])
    for missing in module.REQUIRED_METRICS['Retrieval']:
        damaged=dict(row);damaged.pop(missing)
        with pytest.raises(ValueError,match='metric'):
            module.validate_result(dict(value,scores={'test':[damaged]}),'Toy',selection,'abc',module.REQUIRED_METRICS['Retrieval'])
    with pytest.raises(ValueError,match='metric'):
        module.validate_result(dict(value,scores={'test':[dict(row,nauc_ndcg_at_10_max=float('nan'))]}),
                               'Toy',selection,'abc',module.REQUIRED_METRICS['Retrieval'])


def test_protocol_distinguishes_constructor_and_effective_native_fit_seed():
    module=helper()
    from types import SimpleNamespace
    task=SimpleNamespace(metadata=SimpleNamespace(name='Toy',type='Classification',dataset={},main_score='accuracy'),
                         hf_subsets=['default'],eval_splits=['test'],seed=42,
                         evaluator_model=LogisticRegression(max_iter=100),n_experiments=10,samples_per_label=8)
    protocol=module.selected_protocol(task)
    assert protocol['classifier_constructor_parameters']['random_state'] is None
    assert protocol['classifier_fit_parameters']['random_state']==42
    assert task.evaluator_model.random_state is None


def test_input_coverage_is_captured_before_native_evaluator_unloads_data():
    module=helper()
    from datasets import Dataset
    class Task:
        input_column_name='text';label_column_name='label'
        metadata=type('Metadata',(),{'type':'Classification'})()
        def load_data(self,**kwargs):
            self.dataset={'default':{'test':Dataset.from_dict({'text':['a','b'],'label':[0,1]})}}
    task=Task();original=task.load_data
    with module.observe_coverage(task,{'hf_subset':'default','split':'test'}) as captured:
        task.load_data(num_proc=1)
        task.dataset=None
    assert captured['evaluation_rows']==2
    assert len(captured['ordered_inputs_sha256'])==64
    assert task.load_data==original


def test_retrieval_coverage_reads_the_native_typed_dictionary():
    module=helper()
    from datasets import Dataset
    from types import SimpleNamespace
    task=SimpleNamespace(metadata=SimpleNamespace(type='Retrieval'),dataset={'default':{'test':{
        'queries':Dataset.from_dict({'id':['q1','q2'],'text':['a','b']}),
        'corpus':Dataset.from_dict({'id':['d1','d2','d3'],'text':['a','b','c']}),
        'relevant_docs':{'q1':{'d1':1},'q2':{'d3':1}}}}})
    result=module.input_coverage(task,{'hf_subset':'default','split':'test'})
    assert result['query_count']==2 and result['corpus_count']==3
    assert result['qrel_pair_count']==2


@pytest.mark.skipif(metadata.version('mteb')!='2.28.0',reason='Requires the pinned modern native evaluator')
def test_observer_preserves_real_mteb2_native_trials_and_missing_class_policy(tmp_path):
    module=helper()
    os.environ.setdefault('MTEB_CACHE',str(ROOT/'runs/test-mteb-cache'))
    import mteb
    from mteb.models.abs_encoder import AbsEncoder
    from datasets import Dataset,DatasetDict
    class Encoder(AbsEncoder):
        def encode(self,inputs,**kwargs):
            vectors={'a':[2.,0.],'b':[1.5,.2],'c':[0.,2.],'d':[.2,1.5],
                     'i':[-2.,-2.],'j':[-1.,-1.],'k':[-2.,2.],'l':[-1.,1.],
                     'e':[1.,.1],'f':[.1,1.],'g':[-1.5,-1.5]}
            return np.array([vectors[t] for batch in inputs for t in batch['text']])
    def task():
        value=mteb.get_task('PoemSentimentClassification',hf_subsets=['default'],eval_splits=['test'])
        value.dataset={'default':DatasetDict({
            'train':Dataset.from_dict({'text':['a','b','c','d','i','j','k','l'],'label':[0,0,1,1,2,2,3,3]}),
            'test':Dataset.from_dict({'text':['e','f','g'],'label':[0,1,2]})})}
        value.data_loaded=True
        return value
    reference=task().evaluate(Encoder(),split='test',encode_kwargs={'batch_size':512})['default']
    native=task()
    with module.observe_classification(native,tmp_path,task_name='PoemSentimentClassification',subset='default',split='test') as audits:
        observed=native.evaluate(Encoder(),split='test',encode_kwargs={'batch_size':512})['default']
    assert set(observed)==set(reference)
    for key in ['accuracy','f1','f1_weighted','precision','recall']:
        assert observed[key]==reference[key]
    assert len(audits)==10
    assert all(a['metrics']['auroc'] is None and a['metrics']['auroc_observed_classes'] is not None for a in audits)
