"""Native main evaluation on explicit paper subsets with budgeted Harrier batches."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import run_individual as native


MODEL='microsoft/harrier-oss-v1-0.6b'


def selected_protocol(task):
    result=native.native_task_protocol(task)
    result['eval_splits']=list(task.eval_splits)
    result['evaluation_units']=len(task.hf_subsets)*len(task.eval_splits)
    return result


def input_coverage(task, selection):
    subset,split=selection['hf_subset'],selection['split']
    if task.metadata.type=='Retrieval':
        def scored_map(name):
            value=getattr(task,name)
            if task.is_multilingual:
                value=value[subset]
            return value[split]
        queries,corpus,qrels=(scored_map(key) for key in ('queries','corpus','relevant_docs'))
        return dict(query_count=len(queries),corpus_count=len(corpus),
                    judged_query_count=len(qrels),qrel_pair_count=sum(len(v) for v in qrels.values()),
                    query_ids_sha256=hashlib.sha256(json.dumps(sorted(map(str,queries))).encode()).hexdigest(),
                    corpus_ids_sha256=hashlib.sha256(json.dumps(sorted(map(str,corpus))).encode()).hexdigest())
    dataset=task.dataset
    if subset in dataset:
        dataset=dataset[subset]
    return dict(evaluation_rows=len(dataset[split]),dataset_fingerprint=getattr(dataset[split],'_fingerprint',None))


def write_request(path, request):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(request,indent=2,ensure_ascii=False)+'\n')
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks',nargs='+',choices=native.ALL_TASKS,default=native.ALL_TASKS)
    parser.add_argument('--output_folder',default='results/harrier-budgeted-paper-20261208')
    parser.add_argument('--gpu_uuid',help='Physical GPU UUID; selected before importing Torch')
    parser.add_argument('--dry_run',action='store_true')
    parser.add_argument('--check_protocol',action='store_true')
    args=parser.parse_args()
    if args.gpu_uuid:
        os.environ['CUDA_VISIBLE_DEVICES']=args.gpu_uuid
    storage=native.configure_storage()
    runtime=native.runtime_report(MODEL,target_mteb='1.38.9')
    policy_file=native.PROJECT_ROOT/'configs/uec_paper_reporting.json'
    policy=json.loads(policy_file.read_text())
    selections={name:policy['tasks'][name] for name in dict.fromkeys(args.tasks)}
    from budgeted_encoding import POLICY, install_budgeted_encoding
    encoding=native.encoding_report('auto',MODEL,list(selections),runtime['installed']['transformers'] or '4.51.3')
    request=dict(model_name=MODEL,main_commit=native.MAIN_COMMIT,
                 created_at=datetime.now(timezone.utc).isoformat(),
                 tasks=selections, runtime=runtime, storage=storage,
                 gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),
                 encoding=encoding,batching=POLICY,
                 reporting_policy=str(policy_file.relative_to(native.PROJECT_ROOT)),
                 metrics=dict(retrieval=policy['retrieval'],classification=policy['classification']),
                 seed_policy='native task seed 42; selected-subset evaluation; actual support/predictions audited',
                 native_loading='Scoring uses selected subsets; native loaders may still open merged multilingual source data.',
                 paper_tables_exact_reproduction_verified=False)
    if args.dry_run:
        print(json.dumps(request,indent=2,ensure_ascii=False))
        return
    if runtime['evaluation_mismatches']:
        parser.error('Legacy MTEB 1.38.9 runner: use the archived environment in exp_mteb/HARRIER_BASELINE.md; current root requirements use run_paper_v2.py')
    import mteb
    if args.check_protocol:
        tasks=[mteb.get_task(name,hf_subsets=[s['hf_subset']],eval_splits=[s['split']])
               for name,s in selections.items()]
        request['resolved_tasks']=[selected_protocol(t) for t in tasks]
        print(json.dumps(request,indent=2,ensure_ascii=False))
        return
    output=native.data_path(args.output_folder,'output_folder')/'budgeted_paper'/('invocation-'+str(time.time_ns()))
    output.mkdir(parents=True,exist_ok=False)
    request_file=output/'request.json'
    sources=[Path(__file__),native.PROJECT_ROOT/'exp_mteb/budgeted_encoding.py',
             native.PROJECT_ROOT/'exp_mteb/classification_auroc.py',Path(native.__file__),
             policy_file,native.PROJECT_ROOT/'configs/harrier_0_6b_reference_encoding.json',
             native.PROJECT_ROOT/'requirements.txt',
             native.PROJECT_ROOT/'configs/uec_main_reference.json']
    request.update(output_folder=str(output),state='starting',source_sha256={
        str(p.relative_to(native.PROJECT_ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sources})
    for source in sources:
        destination=output/'source_snapshot'/source.relative_to(native.PROJECT_ROOT)
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,destination)
    write_request(request_file,request)
    try:
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer(MODEL,**encoding['model_options'])
        if model.device.type!='cuda':
            raise RuntimeError('A CUDA GPU is required for this evaluation')
        if not (model[1].pooling_mode_lasttoken and model[1].include_prompt):
            raise RuntimeError('Expected the fixed Harrier last-token pooling with include_prompt=True')
        model.prompts=encoding['prompts']
        model.default_prompt_name=None
        encoding['actual_dtype']=str(next(model.parameters()).dtype)
        request['effective_max_seq_length']=getattr(model,'max_seq_length',None)
        request['tokenizer_model_max_length']=getattr(getattr(model,'tokenizer',None),'model_max_length',None)
        install_budgeted_encoding(model,output/'batches.jsonl')
        # Construct/filter tasks after model initialization, before any data load.
        tasks=[mteb.get_task(name,hf_subsets=[s['hf_subset']],eval_splits=[s['split']])
               for name,s in selections.items()]
        task_refs=tuple(tasks)
        request['resolved_tasks']=[selected_protocol(t) for t in task_refs]
        request['state']='running'
        write_request(request_file,request)
        classification=any(t.metadata.type=='Classification' for t in tasks)
        context=nullcontext()
        if classification:
            from classification_auroc import observe_native_auroc
            context=observe_native_auroc(output/'prediction_audit',capture_only=True)
        with context:
            mteb.MTEB(tasks=tasks).run(model,output_folder=str(output),batch_size=POLICY['max_sentences'])
        coverage={}
        for task in task_refs:
            name=task.metadata.name
            files=list(output.rglob(name+'.json'))
            if len(files)!=1:
                raise RuntimeError(f'{name}: expected one native result, found {len(files)}')
            result=json.loads(files[0].read_text())
            wanted=selections[name]
            actual={(split,score['hf_subset']) for split,values in result['scores'].items() for score in values}
            if actual!={(wanted['split'],wanted['hf_subset'])}:
                raise RuntimeError(f'{name}: unexpected result coverage {actual}')
            if result['mteb_version']!='1.38.9' or result['dataset_revision']!=task.metadata.dataset['revision']:
                raise RuntimeError(f'{name}: version/revision differs from the resolved native task')
            metric={'STS':'cosine_spearman','Classification':'accuracy','Retrieval':'ndcg_at_10'}[task.metadata.type]
            score=result['scores'][wanted['split']][0]
            if not math.isfinite(score[metric]):
                raise RuntimeError(f'{name}: nonfinite primary score')
            coverage[name]=dict(result_file=str(files[0]),split=wanted['split'],hf_subset=wanted['hf_subset'])
            coverage[name].update(input_coverage(task,wanted))
        request.update(state='complete',coverage=coverage,finished_at=datetime.now(timezone.utc).isoformat())
        write_request(request_file,request)
        print('Results saved to '+str(output))
    except BaseException as error:
        request.update(state='failed',error=repr(error),finished_at=datetime.now(timezone.utc).isoformat())
        write_request(request_file,request)
        raise


if __name__=='__main__':
    main()
