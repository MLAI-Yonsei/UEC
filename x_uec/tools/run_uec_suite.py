"""Create complete Gaussian inputs and evaluate the official 23-task UEC suite."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from standalone.storage import read_jsonl, sha, verify, write_json
from tools.benchmark_inputs import canonical_text_sha256
from tools.run_alignment import load_approved_maps, verify_alignment_input_binding
from tools.suite_data import enumerate_suite, prepare_suite
from tools.suite_pools import PoolStore, build_pools


def parse_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-work', type=Path, help='Completed v3 Gaussian and GPA/CAIA preparation directory')
    parser.add_argument('--output', type=Path, help='New evaluation directory on /data1 or /data2')
    parser.add_argument('--sources', type=Path, help='Prepared suite source directory; defaults to OUTPUT/sources')
    parser.add_argument('--cache-dir', type=Path, help='Public encoder Hugging Face hub cache')
    parser.add_argument('--gpus', type=int, nargs='+', default=[1])
    parser.add_argument('--tasks', nargs='+', help='Default: all 20 paper and 3 medical task names')
    parser.add_argument('--stage', choices=['all', 'prepare', 'extract', 'evaluate', 'status'], default='all')
    parser.add_argument('--list', action='store_true', help='List official task names, subsets and splits without downloading')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--exclude-fit-overlap', action='store_true',
                        help='Optional secondary analysis; default keeps the official UEC evaluation rows')
    parser.add_argument('--physical-batch', type=int, default=8)
    parser.add_argument('--chunk-size', type=int, default=128)
    parser.add_argument('--page-size', type=int, default=8192)
    parser.add_argument('--query-batch', type=int, default=128)
    parser.add_argument('--document-batch', type=int, default=2048)
    parser.add_argument('--temperature', type=float, default=1.8)
    parser.add_argument('--beta', type=float, default=.01)
    parser.add_argument('--qwen-attention', choices=['sdpa', 'flash_attention_2'], default='sdpa')
    parser.add_argument('--gte-variance-dtype', choices=['float64', 'float32'], default='float64',
                        help='GTE variance computation precision; float32 uses fixed FP64 chunk checks and fallback')
    args = parser.parse_args(argv)
    if len(set(args.gpus)) != len(args.gpus) or any(i < 0 for i in args.gpus):
        parser.error('--gpus must contain distinct nonnegative physical device indices')
    for name in ['physical_batch', 'chunk_size', 'page_size', 'query_batch', 'document_batch']:
        if getattr(args, name) < 1:
            parser.error('--' + name.replace('_', '-') + ' must be positive')
    if not args.list and (args.fit_work is None or args.output is None):
        parser.error('--fit-work and --output are required for execution')
    if not (args.temperature > 0 and args.temperature < float('inf') and 0 <= args.beta < float('inf')):
        parser.error('temperature must be finite and positive; beta finite and nonnegative')
    return args


def check_output_paths(fit_work, output):
    fit_work, output = Path(fit_work).resolve(), Path(output).resolve()
    if not any(output.is_relative_to(root) for root in [Path('/data1'), Path('/data2')]):
        raise ValueError('Keep evaluation output on /data1 or /data2')
    if output == fit_work or output.is_relative_to(fit_work) or fit_work.is_relative_to(output):
        raise ValueError('Use a separate evaluation directory, outside the sealed fit preparation')
    return fit_work, output


def completion_flags(tasks, evaluated_shards, *, exclude_fit_overlap=False):
    selected = enumerate_suite(tasks); full = enumerate_suite()
    requested_complete = evaluated_shards == selected['shard_count']
    return dict(requested_scope_complete=requested_complete,
                full_evaluation_complete=(requested_complete and not exclude_fit_overlap
                    and {r['name'] for r in selected['tasks']} == {r['name'] for r in full['tasks']}
                    and evaluated_shards == full['shard_count']))


def _fit_inputs(work):
    verify(work / 'data'); verify(work / 'inputs')
    maps, status, checks = load_approved_maps(work / 'alignment')
    if not status['alignment_ready_for_handoff'] or status['mode'] != 'full':
        raise ValueError('Full evaluation requires approved full-run maps')
    receipt = json.loads((work / 'alignment/handoff_manifest.json').read_text())
    verify_alignment_input_binding(work / 'inputs', receipt)
    provenance = json.loads((work / 'inputs/uec_input_provenance.json').read_text())
    for model in ['qwen', 'harrier', 'gte']:
        verify(work / 'models' / model); verify(work / 'models' / model / 'gaussian')
        if provenance.get('stages', {}).get(model) != sha(work / 'models' / model / 'manifest.json'):
            raise ValueError('Gaussian/model stage differs from fitted alignment input provenance: ' + model)
        summary = json.loads((work / 'models' / model / 'summary.json').read_text())
        if (provenance.get('models', {}).get(model) != summary or
                summary.get('gaussian_manifest_sha256') != sha(work / 'models' / model / 'gaussian/manifest.json')):
            raise ValueError('Gaussian summary differs from fitted alignment input provenance: ' + model)
        checks[str(work / 'models' / model / 'gaussian/manifest.json')] = sha(work / 'models' / model / 'gaussian/manifest.json')
    pairs = read_jsonl(work / 'data/pairs.jsonl')
    blocked = {canonical_text_sha256(r[side]) for r in pairs for side in ['query', 'positive']}
    checks[str(work / 'data/pairs.jsonl')] = sha(work / 'data/pairs.jsonl')
    return maps, blocked, checks


def _cached_page(folder, *, model, prompt, metadata, args, gaussian):
    """Validate completed extraction before scheduling a GPU/model load."""
    if not (folder / 'manifest.json').exists():
        return False
    verify(folder)
    request = json.loads((folder / 'request.json').read_text())
    from embedding_export.exporter import producer_hashes
    from standalone.models import package_versions
    expected = dict(model=model, role='inference_pool', physical_batch=args.physical_batch,
                    chunk_size=args.chunk_size, smoke_max_rows=None, device='cuda:0')
    if any(request.get(k) != v for k, v in expected.items()):
        raise ValueError('Completed extraction request changed: ' + str(folder))
    if request.get('gte_variance_dtype', 'float64') != args.gte_variance_dtype:
        raise ValueError('Completed GTE variance precision request changed')
    actual_metadata = dict(request['source_metadata'])
    # export_file automatically appends input path/hash to the caller metadata.
    for key, value in metadata.items():
        if key == 'source_files':
            if any(actual_metadata.get(key, {}).get(k) != v for k, v in value.items()):
                raise ValueError('Completed extraction source changed')
        elif actual_metadata.get(key) != value:
            raise ValueError('Completed extraction metadata changed')
    if (request['producer'] != producer_hashes() or request['policy']['prompt'] != prompt
            or request['policy']['versions'] != package_versions()
            or request['gaussian']['manifest_sha256'] != sha(gaussian / 'manifest.json')):
        raise ValueError('Completed extraction producer/Gaussian/runtime changed')
    return True


def extract_pools(pool_folder, index, fit_work, output, args, update):
    jobs = queue.Queue(); completed = 0; total = 0; errors = []; guard = threading.Lock()
    manifest_sha = sha(pool_folder / 'manifest.json')
    for key, group in index['groups'].items():
        for page in group['pages']:
            total += 1
            folder = pool_folder / page['output']; gaussian = fit_work / 'models' / group['model'] / 'gaussian'
            metadata = dict(pool_group=key, pool_page=page['page'],
                            source_files={str(pool_folder / 'manifest.json'): manifest_sha,
                                          str(pool_folder / page['rows']): page['sha256']})
            if _cached_page(folder, model=group['model'], prompt=group['prompt'], metadata=metadata,
                            args=args, gaussian=gaussian):
                completed += 1
            else:
                jobs.put((key, group, page, metadata))
    running = {}
    update(phase='extract', page_count=total, pages_complete=completed, failed_pages=[], running={})

    def worker(gpu):
        nonlocal completed
        while True:
            try:
                key, group, page, metadata = jobs.get_nowait()
            except queue.Empty:
                return
            job_id = key + f"-{page['page']:06d}"
            logs = output / 'logs'; logs.mkdir(exist_ok=True)
            log = logs / (job_id + '.log'); sidecar = logs / (job_id + '.source.json')
            write_json(sidecar, metadata)
            command = [sys.executable, '-m', 'embedding_export', '--input-jsonl', str(pool_folder / page['rows']),
                       '--gaussian-dir', str(fit_work / 'models' / group['model'] / 'gaussian'),
                       '--model', group['model'], '--output', str(pool_folder / page['output']),
                       '--cache-dir', str(args.cache_dir), '--device', 'cuda:0', '--role', 'inference_pool',
                       '--prompt', group['prompt'], '--source-metadata-json', str(sidecar),
                       '--physical-batch', str(args.physical_batch), '--chunk-size', str(args.chunk_size),
                       '--qwen-attention', args.qwen_attention]
            if args.gte_variance_dtype != 'float64':
                command.extend(['--gte-variance-dtype', args.gte_variance_dtype])
            if args.offline:
                command.append('--offline')
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(ROOT),
                               OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
            with log.open('a') as stream:
                process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
                with guard:
                    running[str(gpu)] = dict(job=job_id, pid=process.pid, model=group['model'], rows=page['count'], log=str(log))
                    update(running=dict(running))
                returncode = process.wait()
            with guard:
                running.pop(str(gpu), None)
                if returncode:
                    errors.append(dict(job=job_id, returncode=returncode, log=str(log)))
                else:
                    completed += 1
                update(pages_complete=completed, failed_pages=list(errors), running=dict(running))
            jobs.task_done()
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as executor:
        list(executor.map(worker, args.gpus))
    if errors:
        raise RuntimeError(f'{len(errors)} extraction pages failed; see pipeline_status.json and page logs')
    if completed != total:
        raise RuntimeError('Extraction did not finish every page')


def main(argv=None):
    args = parse_cli(argv)
    if args.list:
        print(json.dumps(enumerate_suite(args.tasks), ensure_ascii=False, indent=2)); return 0
    fit_work, output = check_output_paths(args.fit_work, args.output)
    if args.stage == 'status':
        print((output / 'pipeline_status.json').read_text()); return 0
    output.mkdir(parents=True, exist_ok=True)
    args.cache_dir = (args.cache_dir or Path(json.loads((fit_work / 'preparation_config.json').read_text())['cache_dir'])).resolve()
    sources = (args.sources or output / 'sources').resolve()
    for path in [args.cache_dir, sources]:
        if not any(path.is_relative_to(root) for root in [Path('/data1'), Path('/data2')]):
            raise ValueError('Keep source/model caches on /data1 or /data2')
    environment = dict(HF_HOME=str(output / 'cache/huggingface'), HF_HUB_CACHE=str(args.cache_dir),
                       HF_DATASETS_CACHE=str(sources / 'cache/datasets'), TOKENIZERS_PARALLELISM='false',
                       TMPDIR='/data1/claire/tmp', TORCH_HOME='/data1/claire/cache/torch',
                       XDG_CACHE_HOME='/data1/claire/cache')
    os.environ.update(environment)
    registry = enumerate_suite(args.tasks)
    request = dict(schema_version=1, fit_work=str(fit_work), sources=str(sources),
                   tasks=[t['name'] for t in registry['tasks']], expected_shards=registry['shard_count'],
                   cache_dir=str(args.cache_dir), physical_batch=args.physical_batch, chunk_size=args.chunk_size,
                   page_size=args.page_size, temperature=args.temperature, beta=args.beta,
                   evaluation_rows='exclude_fit_overlap_secondary' if args.exclude_fit_overlap else 'official_uec_keep_all',
                   qwen_attention=args.qwen_attention, pipeline_source_sha256=sha(__file__))
    request['gte_variance_dtype'] = args.gte_variance_dtype
    request_file = output / 'pipeline_request.json'
    if request_file.exists() and json.loads(request_file.read_text()) != request:
        raise ValueError('Pipeline inputs/configuration/source changed; use the original source or a new output')
    state = dict(status='running', phase='verify_fit', full_evaluation_complete=False, requested_scope_complete=False,
                 requested_task_count=len(registry['tasks']), expected_shards=registry['shard_count'])
    lock = (output / '.pipeline.lock').open('a')
    acquired = False
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        acquired = True
        write_json(request_file, request)
        def update(**values):
            state.update(values); state['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            write_json(output / 'pipeline_status.json', state)
        update()
        maps, blocked, checks = _fit_inputs(fit_work)
        effective_blocked = blocked if args.exclude_fit_overlap else set()
        write_json(output / 'fit_sources.json', checks)
        write_json(output / 'excluded_fit_text_hashes.json', sorted(blocked))
        if args.stage in ['all', 'prepare']:
            update(phase='prepare_sources')
            suite = prepare_suite(sources, args.cache_dir, tasks=request['tasks'], offline=args.offline)
        else:
            suite = json.loads((sources / 'suite.json').read_text())
            verify(sources)
            if suite['tasks'] != request['tasks']:
                raise ValueError('Prepared suite task selection differs from execution request')
        pool_folder = output / 'inputs'
        update(phase='pool_inputs')
        index = build_pools([sources / s['path'] for s in suite['shards']], pool_folder, page_size=args.page_size)
        update(source_shards_complete=len(index['shards']), original_model_rows=index['original_model_rows'],
               unique_model_rows=index['unique_model_rows'])
        if args.stage == 'prepare':
            update(status='prepared', phase='inputs_planned'); return 0
        if args.stage in ['all', 'extract']:
            extract_pools(pool_folder, index, fit_work, output, args, update)
        if args.stage == 'extract':
            update(status='inputs_complete', phase='inputs_complete'); return 0
        from tools.suite_evaluation import evaluate_shard
        from tools.suite_summary import write_summary
        store = PoolStore(pool_folder, gaussian_dirs={m: fit_work / 'models' / m / 'gaussian'
                                                     for m in ['qwen', 'harrier', 'gte']},
                          gte_variance_dtype=args.gte_variance_dtype)
        metrics = []; complete = 0
        update(phase='evaluate', evaluated_shards=0)
        for number, entry in enumerate(index['shards']):
            for path, expected in checks.items():
                if sha(path) != expected:
                    raise ValueError('Frozen fit source changed during evaluation')
            folder = output / 'evaluation' / f'{number:06d}'
            record = store.task(number)
            overlaps = {role: [r['row_id'] for r in rows if canonical_text_sha256(r['text']) in blocked]
                        for role, rows in record['roles'].items()}
            write_json(output / 'fit_overlap_audits' / f'{number:06d}.json',
                       dict(task=entry['task'], subset=entry['subset'], split=entry['split'],
                            policy=request['evaluation_rows'], overlapping_row_ids=overlaps,
                            overlapping_counts={role: len(ids) for role, ids in overlaps.items()},
                            evaluation_rows_removed=args.exclude_fit_overlap))
            result = evaluate_shard(store, number, maps, effective_blocked, folder, temperature=args.temperature,
                                    beta=args.beta, query_batch=args.query_batch, document_batch=args.document_batch)
            metrics.append(dict(shard=number, task=entry['task'], subset=entry['subset'], split=entry['split'], result=result))
            complete += 1; update(evaluated_shards=complete, current_shard=entry)
            write_json(output / 'results.json', dict(shards=metrics, complete=False))
            write_summary(output, metrics, registry, complete=False)
        write_json(output / 'results.json', dict(shards=metrics, complete=True))
        flags = completion_flags(request['tasks'], complete, exclude_fit_overlap=args.exclude_fit_overlap)
        write_summary(output, metrics, registry, complete=flags['requested_scope_complete'])
        update(status='complete', phase='complete', **flags)
        return 0
    except BaseException as error:
        state.update(status='failed', error_type=type(error).__name__, error=str(error), full_evaluation_complete=False)
        if acquired:
            write_json(output / 'pipeline_status.json', state)
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    raise SystemExit(main())
