"""Bounded, exact-text inference pools without merging evaluation identities."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

from standalone.storage import read_jsonl, seal, sha, verify, write_json
from tools.benchmark_inputs import canonical_text_sha256

MODELS = ('qwen', 'harrier', 'gte')
DIMS = dict(qwen=1024, harrier=640, gte=768)
REFERENCE = Path(__file__).parent / 'benchmark_reference/protocol.json'
REGISTRY = Path(__file__).with_name('suite_registry.json')


def encoding_prompt(record, role, model):
    """Freeze an inference policy before observing evaluation labels."""
    reference = json.loads(REFERENCE.read_text())['tasks']
    legacy = reference.get(record['task'], {}).get('policies', {}).get(role, {}).get(model)
    if legacy is not None:
        return legacy['prompt']
    if model == 'gte' or role == 'corpus':
        return ''
    if record['kind'] == 'Classification':
        instruction = 'Classify user passages.'
    elif record['kind'] == 'STS':
        instruction = 'Retrieve semantically similar text'
    elif record['kind'] == 'Retrieval':
        spec = next((s for s in json.loads(REGISTRY.read_text())['tasks'] if s['name'] == record['task']), {})
        if model == 'qwen':
            official = spec.get('prompt')
            instruction = (official.get('query') if isinstance(official, dict) else official) or spec.get('abstask_prompt', 'Retrieve text based on user query.')
        else:
            instruction = 'Given a web search query, retrieve relevant passages that answer the query'
    else:
        raise ValueError('Unsupported task kind')
    return 'Instruct: ' + instruction + '\nQuery:' + (' ' if model == 'harrier' else '')


def build_pools(task_files, output, *, page_size=8192):
    """Create immutable bounded JSONL pages and mappings for all supplied shards.

    Input order determines row order; a disk index deduplicates exact text only.
    Different prompts have separate pools. Original role IDs remain in task.json.
    """
    if type(page_size) is not int or page_size < 1:
        raise ValueError('page_size must be positive')
    output = Path(output).resolve()
    sources = [Path(p).resolve() for p in task_files]
    if not sources or len(set(sources)) != len(sources):
        raise ValueError('Need distinct task source files')
    request = dict(schema_version=1, page_size=page_size,
                   producer_sha256=sha(__file__), prompt_reference_sha256=sha(REFERENCE),
                   registry_sha256=sha(REGISTRY),
                   sources=[dict(path=str(p), sha256=sha(p)) for p in sources])
    if output.exists():
        verify(output)
        saved = json.loads((output / 'pool_index.json').read_text())
        if saved['request'] != request:
            raise ValueError('Pool request/source changed; use a new output directory')
        return saved
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.' + output.name + '.build-', dir=output.parent))
    database = sqlite3.connect(staging / 'build_index.sqlite')
    database.execute('CREATE TABLE rows (pool TEXT, hash TEXT, idx INTEGER, PRIMARY KEY(pool,hash))')
    groups, shards, handles = {}, [], {}
    original_rows = 0
    try:
        for shard_number, path in enumerate(sources):
            record = json.loads(path.read_text())
            shard = dict(task=record['task'], kind=record['kind'], subset=record.get('subset'),
                         split=record.get('split'), source_path=str(path), source_sha256=sha(path), roles={})
            for role, rows in record['roles'].items():
                ids = [r['row_id'] for r in rows]
                if (not rows or any(not isinstance(i, str) or not i for i in ids)
                        or len(set(ids)) != len(ids)):
                    raise ValueError('Empty or duplicate role IDs')
                if any(not isinstance(r['text'], str) or not r['text'].strip() for r in rows):
                    raise ValueError('Empty or invalid text')
                shard['roles'][role] = {}
                original_rows += len(rows) * len(MODELS)
                for model in MODELS:
                    prompt = encoding_prompt(record, role, model)
                    key = model + '-' + hashlib.sha256(prompt.encode()).hexdigest()[:20]
                    group = groups.setdefault(key, dict(model=model, prompt=prompt, count=0, pages=[]))
                    indices = np.empty(len(rows), dtype=np.int64)
                    for j, row in enumerate(rows):
                        exact = hashlib.sha256(row['text'].encode()).hexdigest()
                        found = database.execute('SELECT idx FROM rows WHERE pool=? AND hash=?', (key, exact)).fetchone()
                        if found:
                            indices[j] = found[0]
                            continue
                        index = group['count']; page_number = index // page_size
                        if index % page_size == 0:
                            relative = f'rows/{key}/{page_number:06d}.jsonl'
                            destination = staging / relative; destination.parent.mkdir(parents=True, exist_ok=True)
                            if key in handles:
                                handles[key].close()
                            handles[key] = destination.open('w')
                            group['pages'].append(dict(page=page_number, rows=relative, count=0,
                                                       output=f'encoded/{key}/{page_number:06d}'))
                        value = dict(row_id='text:' + exact, text=row['text'],
                                     canonical_text_sha256=canonical_text_sha256(row['text']))
                        handles[key].write(json.dumps(value, ensure_ascii=False) + '\n')
                        database.execute('INSERT INTO rows VALUES(?,?,?)', (key, exact, index))
                        group['count'] += 1; group['pages'][-1]['count'] += 1
                        indices[j] = index
                    relative = f'indices/{shard_number:06d}/{role}-{model}.npy'
                    (staging / relative).parent.mkdir(parents=True, exist_ok=True)
                    np.save(staging / relative, indices)
                    shard['roles'][role][model] = dict(group=key, indices=relative)
            shards.append(shard); database.commit()
        for handle in handles.values():
            handle.close()
        handles.clear()
        database.close()
        # This is our own transient build index, not a retained input or cache.
        (staging / 'build_index.sqlite').unlink()
        files = []
        for key, group in groups.items():
            for page in group['pages']:
                page['sha256'] = sha(staging / page['rows']); files.append(page['rows'])
        for shard in shards:
            if sha(shard['source_path']) != shard['source_sha256']:
                raise ValueError('Task source changed during pooling')
            for by_model in shard['roles'].values():
                files.extend(m['indices'] for m in by_model.values())
        if (sha(__file__) != request['producer_sha256'] or sha(REFERENCE) != request['prompt_reference_sha256']
                or sha(REGISTRY) != request['registry_sha256']):
            raise ValueError('Pool producer/prompt reference changed during preparation')
        result = dict(request=request, groups=groups, shards=shards, original_model_rows=original_rows,
                      unique_model_rows=sum(g['count'] for g in groups.values()))
        write_json(staging / 'pool_index.json', result)
        seal(staging, files + ['pool_index.json'], dict(stage='inference_pool', complete=True))
        os.rename(staging, output)
        return result
    finally:
        for handle in handles.values():
            handle.close()
        try:
            database.close()
        except sqlite3.ProgrammingError:
            pass


class PoolStore:
    """Read model-specific native moments in the original evaluation row order."""
    def __init__(self, folder, *, gaussian_dirs=None, gte_variance_dtype=None):
        self.folder = Path(folder).resolve(); verify(self.folder)
        self.index = json.loads((self.folder / 'pool_index.json').read_text())
        self.gaussian_dirs = gaussian_dirs
        self.gte_variance_dtype = gte_variance_dtype
        self.source_stats = {}
        self.arrays = {}; self.records = {}; self.indices = {}
        for shard in self.index['shards']:
            if sha(shard['source_path']) != shard['source_sha256']:
                raise ValueError('Evaluation source changed')
            stat = Path(shard['source_path']).stat()
            self.source_stats[shard['source_path']] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def task(self, shard_number):
        entry = self.index['shards'][shard_number]
        stat = Path(entry['source_path']).stat()
        current = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if current != self.source_stats.get(entry['source_path']):
            if sha(entry['source_path']) != entry['source_sha256']:
                raise ValueError('Evaluation source changed')
            self.source_stats[entry['source_path']] = current
        if shard_number not in self.records:
            self.records[shard_number] = json.loads(Path(entry['source_path']).read_text())
        return self.records[shard_number]

    def page(self, key, page_number):
        token = (key, page_number)
        if token not in self.arrays:
            group = self.index['groups'][key]; page = group['pages'][page_number]
            destination = self.folder / page['output']; verify(destination)
            request = json.loads((destination / 'request.json').read_text())
            from embedding_export.exporter import producer_hashes
            if (request.get('model') != group['model'] or request.get('policy', {}).get('prompt') != group['prompt']
                    or request.get('producer') != producer_hashes() or request.get('smoke_max_rows') is not None
                    or request.get('source_rows') != page['count'] or request.get('selected_rows') != page['count']):
                raise ValueError('Encoded pool request/prompt/producer mismatch')
            if self.gte_variance_dtype is not None and request.get('gte_variance_dtype', 'float64') != self.gte_variance_dtype:
                raise ValueError('Encoded pool GTE variance precision differs from evaluation request')
            inputs = request.get('source_metadata', {}).get('source_files', {})
            if (inputs.get(str(self.folder / 'manifest.json')) != sha(self.folder / 'manifest.json')
                    or inputs.get(str(self.folder / page['rows'])) != page['sha256']):
                raise ValueError('Encoded pool source request mismatch')
            if self.gaussian_dirs is not None:
                expected = Path(self.gaussian_dirs[group['model']]) / 'manifest.json'
                if request.get('gaussian', {}).get('manifest_sha256') != sha(expected):
                    raise ValueError('Encoded pool Gaussian differs from fitted alignment source')
            expected = np.array([r['row_id'] for r in read_jsonl(self.folder / page['rows'])])
            arrays = {name: np.load(destination / (name + '.npy'), mmap_mode='r', allow_pickle=False)
                      for name in ['mean', 'variance', 'mean_ids', 'variance_ids']}
            for name in ['mean_ids', 'variance_ids']:
                if not np.array_equal(arrays[name], expected):
                    raise ValueError('Encoded pool independent row ID mismatch')
            for name in ['mean', 'variance']:
                if arrays[name].shape != (len(expected), DIMS[group['model']]) or arrays[name].dtype != np.float64:
                    raise ValueError('Encoded pool shape/dtype mismatch')
            self.arrays[token] = arrays
        return self.arrays[token]

    def read(self, shard_number, role, positions=None):
        record = self.task(shard_number); rows = record['roles'][role]
        selected = np.arange(len(rows), dtype=np.int64) if positions is None else np.arange(len(rows), dtype=np.int64)[positions]
        selected = np.atleast_1d(selected)
        ids = np.array([rows[int(i)]['row_id'] for i in selected])
        means, variances = {}, {}
        for model in MODELS:
            entry = self.index['shards'][shard_number]['roles'][role][model]
            key = entry['group']; token = (shard_number, role, model)
            if token not in self.indices:
                self.indices[token] = np.load(self.folder / entry['indices'], mmap_mode='r', allow_pickle=False)
            global_indices = self.indices[token][selected]; size = self.index['request']['page_size']
            pages = global_indices // size
            mu = np.empty((len(selected), DIMS[model])); var = np.empty_like(mu)
            for page_number in np.unique(pages):
                take = np.flatnonzero(pages == page_number)
                local = global_indices[take] % size; arrays = self.page(key, int(page_number))
                mu[take] = arrays['mean'][local]; var[take] = arrays['variance'][local]
            if (not np.isfinite(mu).all() or not np.isfinite(var).all() or np.any(var < 0)
                    or (len(mu) and np.max(np.abs(np.linalg.norm(mu, axis=1) - 1)) > 1e-5)):
                raise ValueError('Invalid encoded native moments')
            means[model] = mu; variances[model] = var
        return dict(native_means=means, native_vars=variances,
                    ids_by_model={m: ids.copy() for m in MODELS})
