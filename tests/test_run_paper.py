import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


SOURCE=Path(__file__).resolve().parents[1]/'exp_mteb/run_paper.py'


def test_paper_runner_filters_exact_subset_before_evaluation_and_isolates_results(monkeypatch,tmp_path):
    assert SOURCE.exists(), 'Paper-subset dynamic runner is missing'
    monkeypatch.syspath_prepend(str(SOURCE.parent))
    trace=[]
    class Model:
        def __init__(self,*args,**kwargs):
            trace.append(('model',kwargs))
            self.device=SimpleNamespace(type='cuda')
        def __getitem__(self,index):
            return SimpleNamespace(include_prompt=True,pooling_mode_lasttoken=True)
        def parameters(self):
            return iter([SimpleNamespace(dtype='torch.bfloat16')])
    def get_task(name,**kwargs):
        trace.append(('task',name,kwargs))
        return SimpleNamespace(metadata=SimpleNamespace(name=name,type='STS',
              eval_splits=kwargs['eval_splits'],dataset={'path':'test','revision':'revision'}),
              eval_splits=kwargs['eval_splits'],hf_subsets=kwargs['hf_subsets'],seed=42,
              dataset={kwargs['hf_subsets'][0]:{kwargs['eval_splits'][0]:[{'text':'example'}]}})
    class Evaluation:
        def __init__(self,tasks): self.tasks=tasks
        def run(self,model,**kwargs):
            trace.append(('run',kwargs))
            for task in self.tasks:
                root=Path(kwargs['output_folder']); root.mkdir(parents=True,exist_ok=True)
                (root/(task.metadata.name+'.json')).write_text(json.dumps({
                    'task_name':task.metadata.name,'dataset_revision':'revision','mteb_version':'1.38.9',
                    'scores':{task.metadata.eval_splits[0]:[{'hf_subset':task.hf_subsets[0],
                                                           'cosine_spearman':.8}]}}))
    monkeypatch.setitem(sys.modules,'mteb',SimpleNamespace(get_task=get_task,MTEB=Evaluation))
    monkeypatch.setitem(sys.modules,'sentence_transformers',SimpleNamespace(SentenceTransformer=Model))
    monkeypatch.setitem(sys.modules,'budgeted_encoding',SimpleNamespace(
        POLICY={'max_sentences':512,'max_tokens':16384,'max_attention':64000000,'pad_multiple':8},
        install_budgeted_encoding=lambda model,*args,**kwargs:model))
    spec=importlib.util.spec_from_file_location('run_paper_test',SOURCE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setattr(module.native,'runtime_report',lambda *a,**kw:
                        {'evaluation_mismatches':{},'installed':{'transformers':'4.57.6'}})
    monkeypatch.setattr(sys,'argv',[str(SOURCE),'--tasks','STS22.v2','--output_folder',str(tmp_path)])
    module.main()
    assert trace[0][0]=='model'
    assert next(t for t in trace if t[0]=='task') == ('task','STS22.v2',{'hf_subsets':['en'],'eval_splits':['test']})
    call=next(t[1] for t in trace if t[0]=='run')
    assert call['batch_size']==512
    assert Path(call['output_folder'])!=tmp_path
    request=json.loads(next(tmp_path.rglob('request.json')).read_text())
    assert request['encoding']['dtype']=='auto'
    assert request['encoding']['actual_dtype']=='torch.bfloat16'
    assert request['batching']['max_tokens']==16384
    assert request['state']=='complete'


def load_entry(monkeypatch):
    monkeypatch.syspath_prepend(str(SOURCE.parent))
    spec=importlib.util.spec_from_file_location('paper_helpers',SOURCE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_protocol_uses_filtered_splits_instead_of_unfiltered_metadata(monkeypatch):
    module=load_entry(monkeypatch)
    task=SimpleNamespace(metadata=SimpleNamespace(name='PoemSentimentClassification',type='Classification',
        eval_splits=['validation','test'],dataset={'path':'test','revision':'r'}),
        eval_splits=['test'],hf_subsets=['default'],seed=42,method='logReg',n_experiments=10,samples_per_label=8)
    protocol=module.selected_protocol(task)
    assert protocol['eval_splits']==['test']
    assert protocol['evaluation_units']==1


def test_retrieval_input_counts_use_actual_scored_maps(monkeypatch):
    module=load_entry(monkeypatch)
    task=SimpleNamespace(metadata=SimpleNamespace(type='Retrieval'),is_multilingual=True,
        dataset={'en':{'unrelated_raw_rows':range(999)}},
        queries={'en-en':{'test':{'q1':'x','q2':'y'}}},
        corpus={'en-en':{'test':{'d1':{},'d2':{},'d3':{}}}},
        relevant_docs={'en-en':{'test':{'q1':{'d1':1,'d2':1},'q2':{'d3':1}}}})
    coverage=module.input_coverage(task,{'hf_subset':'en-en','split':'test'})
    assert coverage['query_count']==2
    assert coverage['corpus_count']==3
    assert coverage['judged_query_count']==2
    assert coverage['qrel_pair_count']==3
