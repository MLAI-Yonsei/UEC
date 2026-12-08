"""Pinned native MTEB 2.28.0 Harrier evaluation on explicit paper subsets."""
import argparse
from contextlib import ExitStack
from datetime import datetime,timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import time

import run_individual as native
import mteb_v2 as modern


MODEL='microsoft/harrier-oss-v1-0.6b'
REVISION='f9b9dc8d367d443f2479d27aa5d8d2850c0774ee'


def save(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks',nargs='+',choices=native.ALL_TASKS,default=native.ALL_TASKS)
    parser.add_argument('--output_folder',default='results/harrier-mteb-2.28.0-20261208')
    parser.add_argument('--gpu_uuid')
    parser.add_argument('--dry_run',action='store_true')
    parser.add_argument('--check_protocol',action='store_true')
    args=parser.parse_args()
    if args.gpu_uuid:
        os.environ['CUDA_VISIBLE_DEVICES']=args.gpu_uuid
    storage=native.configure_storage()
    os.environ.setdefault('MTEB_CACHE',str(native.PROJECT_ROOT/'runs/mteb-cache'))
    storage['MTEB_CACHE']=str(native.data_path(os.environ['MTEB_CACHE'],'MTEB_CACHE'))
    reference=native.PROJECT_ROOT/'configs/mteb_2_28_0_reference.json'
    policy=json.loads((native.PROJECT_ROOT/'configs/uec_paper_reporting.json').read_text())
    expected={r['task']:r for r in json.loads(reference.read_text())['tasks']}
    selections={n:policy['tasks'][n] for n in dict.fromkeys(args.tasks)}
    runtime=native.runtime_report(MODEL)
    from budgeted_encoding import POLICY,install_budgeted_encoding
    encoding=native.encoding_report('auto',MODEL,list(selections),runtime['installed']['transformers'] or '4.57.6')
    encoding['prompts']=modern.reference_prompts(encoding['prompts'])
    request=dict(state='planned',model_name=MODEL,model_revision=REVISION,mteb_version=modern.VERSION,
                 created_at=datetime.now(timezone.utc).isoformat(),tasks=selections,encoding=encoding,
                 runtime=runtime,storage=storage,batching=POLICY,
                 old_results_reused=False,paper_tables_exact_reproduction_verified=False,
                 version_reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest())
    if args.dry_run:
        print(json.dumps(request,indent=2,ensure_ascii=False));return
    if metadata.version('mteb')!=modern.VERSION or runtime['evaluation_mismatches']:
        parser.error('Use the root requirements with exact MTEB '+modern.VERSION)
    import mteb
    def tasks():
        result=[mteb.get_task(n,hf_subsets=[s['hf_subset']],eval_splits=[s['split']]) for n,s in selections.items()]
        for task in result:
            if task.metadata.dataset!=expected[task.metadata.name]['versions'][modern.VERSION]['dataset']:
                raise ValueError('Task data reference differs from the audited wheel')
        return result
    if args.check_protocol:
        request['resolved_tasks']=[modern.selected_protocol(t) for t in tasks()]
        print(json.dumps(request,indent=2,ensure_ascii=False));return
    output=native.data_path(args.output_folder,'output_folder')/('invocation-'+str(time.time_ns()))
    output.mkdir(parents=True,exist_ok=False)
    sources=[Path(__file__),Path(modern.__file__),Path(native.__file__),
             native.PROJECT_ROOT/'exp_mteb/budgeted_encoding.py',native.PROJECT_ROOT/'exp_mteb/classification_auroc.py',
             reference,native.PROJECT_ROOT/'configs/uec_paper_reporting.json',
             native.PROJECT_ROOT/'configs/harrier_0_6b_reference_encoding.json',
             native.PROJECT_ROOT/'configs/uec_main_reference.json',native.PROJECT_ROOT/'requirements.txt']
    request['source_sha256']={str(p.relative_to(native.PROJECT_ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    for source in sources:
        destination=output/'source_snapshot'/source.relative_to(native.PROJECT_ROOT)
        destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)
    save(output/'request.json',request)
    try:
        from sentence_transformers import SentenceTransformer
        from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
        model=SentenceTransformer(MODEL,**encoding['model_options'])
        if model.device.type!='cuda':raise RuntimeError('A CUDA GPU is required')
        if not (model[1].pooling_mode_lasttoken and model[1].include_prompt):raise RuntimeError('Harrier pooling changed')
        model.prompts=encoding['prompts'];model.default_prompt_name=None
        encoding['actual_dtype']=str(next(model.parameters()).dtype)
        request['effective_max_seq_length']=model.max_seq_length
        install_budgeted_encoding(model,output/'batches.jsonl')
        encoder=SentenceTransformerEncoderWrapper(model)
        encoder.mteb_model_meta=encoder.mteb_model_meta.model_copy(update={'name':MODEL,'revision':REVISION})
        selected=tasks()
        request.update(state='running',resolved_tasks=[modern.selected_protocol(t) for t in selected])
        save(output/'request.json',request)
        with ExitStack() as stack:
            loaded={t.metadata.name:stack.enter_context(modern.observe_coverage(t,selections[t.metadata.name]))
                    for t in selected}
            audits={t.metadata.name:stack.enter_context(modern.observe_classification(
                t,output/'prediction_audit'/t.metadata.name,task_name=t.metadata.name,
                subset=selections[t.metadata.name]['hf_subset'],split=selections[t.metadata.name]['split']))
                for t in selected if t.metadata.type=='Classification'}
            results=mteb.evaluate(encoder,selected,cache=mteb.ResultCache(output/'native_cache'),
                                  overwrite_strategy='always',raise_error=True,co2_tracker=False,
                                  encode_kwargs={'batch_size':POLICY['max_sentences'],'show_progress_bar':False},
                                  show_progress_bar=False,num_proc=1)
        coverage={};(output/'native').mkdir()
        by_name={r.task_name:r for r in results.task_results}
        if set(by_name)!=set(selections):raise ValueError('native result task coverage differs')
        for task in selected:
            name=task.metadata.name;wanted=selections[name]
            result=by_name[name]
            value=result.model_dump()
            modern.validate_result(value,name,wanted,task.metadata.dataset['revision'],
                                   modern.REQUIRED_METRICS[task.metadata.type])
            path=output/'native'/(name+'.json');result.to_disk(path)
            if not loaded[name]:raise ValueError('native input coverage was not observed')
            coverage[name]=dict(result_file=str(path),**loaded[name])
            if name in audits and len(audits[name])!=task.n_experiments:
                raise ValueError('classification trial audit coverage differs')
        request.update(state='complete',coverage=coverage,classification_audits=audits,
                       finished_at=datetime.now(timezone.utc).isoformat())
        save(output/'request.json',request)
        print('Results saved to '+str(output))
    except BaseException as error:
        request.update(state='failed',error=repr(error),finished_at=datetime.now(timezone.utc).isoformat())
        save(output/'request.json',request);raise


if __name__=='__main__':
    main()
