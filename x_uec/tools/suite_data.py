"""Pinned, resumable sources for all paper Tables 1–3 tasks and medical tests.

Each official task/subset/split is exported independently. The frozen six-task
pilot and standalone curvature producer are deliberately not modified.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import unicodedata
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from standalone.storage import safe_file, seal, sha, verify, write_json

REGISTRY = Path(__file__).with_name('suite_registry.json')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def enumerate_suite(task_names=None):
    """Return the frozen registry without importing MTEB or downloading data."""
    registry = _read(REGISTRY)
    tasks = {item['name']: item for item in registry['tasks']}
    names = list(tasks) if task_names is None else list(task_names)
    if not names or len(set(names)) != len(names) or any(n not in tasks for n in names):
        raise ValueError('Unknown, empty or repeated suite task selection')
    selected = copy.deepcopy(registry)
    selected['tasks'] = [tasks[name] for name in names]
    selected['shard_count'] = sum(t['shard_count'] for t in selected['tasks'])
    selected['registry_sha256'] = sha(REGISTRY)
    return selected


def _row(row_id, text):
    if not isinstance(text, str) or not isinstance(row_id, str) or not row_id:
        raise ValueError('Missing source text or row identity')
    canonical = unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n'))
    return dict(row_id=row_id, text=text,
                exact_hash=hashlib.sha256(text.encode('utf-8')).hexdigest(),
                canonical_text_sha256=hashlib.sha256(canonical.encode('utf-8')).hexdigest())


def classification_protocol(train_labels, test_labels, *, seed=42,
                            samples_per_label=8, n_experiments=10):
    """Replay MTEB's retained-array shuffle and freeze all bootstrap positions."""
    labels = [label.item() if isinstance(label, np.generic) else label for label in train_labels]
    tests = [label.item() if isinstance(label, np.generic) else label for label in test_labels]
    if not labels or not tests or samples_per_label < 1 or n_experiments < 1:
        raise ValueError('Empty or invalid classification protocol')
    indices = np.arange(len(labels))
    trials = []
    for _ in range(n_experiments):
        # Constructing each native evaluator reseeds NumPy before the next
        # undersampling call, while the shuffled index array itself is retained.
        np.random.RandomState(seed).shuffle(indices)
        counts, chosen = {}, []
        for index in indices:
            index = int(index)
            label = labels[index]
            if counts.get(label, 0) < samples_per_label:
                chosen.append(index)
                counts[label] = counts.get(label, 0) + 1
        trials.append(chosen)
    support_indices = sorted({index for trial in trials for index in trial})
    positions = {index: position for position, index in enumerate(support_indices)}
    return dict(support=[labels[index] for index in support_indices], test=tests,
                class_order=sorted(set(labels) | set(tests)),
                support_train_indices=trials,
                support_positions=[[positions[index] for index in trial] for trial in trials],
                probe=dict(class_name='sklearn.linear_model.LogisticRegression',
                           random_state=seed, n_jobs=1, max_iter=100),
                support_rng='fresh RandomState(42).shuffle retained full idx array each trial; native evaluator resets seed',
                samples_per_label=samples_per_label, n_experiments=n_experiments)


def _dataset(task, subset):
    return task.dataset if subset == 'default' else task.dataset[subset]


def extract_shard(task, name, subset, split, kind):
    """Convert loaded official data to the existing performance_core schema."""
    record = dict(task=name, subset=subset, split=split, kind=kind, roles={})
    if kind == 'Retrieval':
        def part(value):
            return value[split] if subset == 'default' else value[subset][split]
        corpus, queries, qrels = part(task.corpus), part(task.queries), part(task.relevant_docs)
        corpus = {str(k): value for k, value in corpus.items()}
        queries = {str(k): value for k, value in queries.items()}
        judged = {}
        for query, documents in qrels.items():
            query = str(query)
            if query not in queries:
                raise ValueError('Relevance judgment references missing query')
            values = {str(document): int(score) for document, score in documents.items()}
            if (not values or any(d not in corpus for d in values) or
                    any(not np.isfinite(s) or s < 0 for s in documents.values())):
                raise ValueError('Invalid relevance judgment or missing document')
            judged[query] = values
        def corpus_text(value):
            return ((value.get('title', '') or '') + ' ' + value['text']).strip() if isinstance(value, dict) else value
        record['roles'] = dict(corpus=[_row(k, corpus_text(v)) for k, v in corpus.items()],
                               queries=[_row(k, text) for k, text in queries.items() if k in judged])
        record['qrels'] = judged
    elif kind == 'Classification':
        dataset = _dataset(task, subset)
        train, test = dataset['train'], dataset[split]
        labels = classification_protocol([r['label'] for r in train], [r['label'] for r in test])
        indices = sorted({i for trial in labels['support_train_indices'] for i in trial})
        record['roles'] = dict(
            support=[_row(f'{name}:{subset}:train:{i}', train[i]['text']) for i in indices],
            test=[_row(f'{name}:{subset}:{split}:{i}', r['text']) for i, r in enumerate(test)])
        labels['dataset_fingerprints'] = {s: getattr(ds, '_fingerprint', None) for s, ds in dataset.items()}
        record['labels'] = labels
    elif kind == 'STS':
        texts, lookup, pairs = [], {}, []
        for index, item in enumerate(_dataset(task, subset)[split]):
            positions = []
            for field in ('sentence1', 'sentence2'):
                text = item[field]
                if text not in lookup:
                    lookup[text] = len(texts)
                    digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
                    texts.append(_row(f'{name}:{subset}:{digest}', text))
                positions.append(lookup[text])
            score = float(item['score'])
            if not np.isfinite(score):
                raise ValueError('Nonfinite STS gold score')
            pairs.append(dict(id=str(item.get('id', f'{name}:{subset}:{split}:{index}')),
                              left_index=positions[0], right_index=positions[1], gold=score))
        record['roles'] = dict(texts=texts)
        record['pairs'] = pairs
    else:
        raise ValueError('Unsupported suite task kind')
    for role, rows in record['roles'].items():
        if not rows or len({row['row_id'] for row in rows}) != len(rows):
            raise ValueError('Empty role or duplicate source row ID: ' + role)
    return record


def _paths(output, cache_dir, offline):
    output, cache = Path(output).resolve(), Path(cache_dir).resolve()
    for path in (output, cache):
        if str(path) == '/home' or str(path).startswith('/home/'):
            raise ValueError('Bulk data and caches must be outside /home')
    paths = dict(HF_HOME=str(cache.parent), HF_HUB_CACHE=str(cache),
                 HUGGINGFACE_HUB_CACHE=str(cache),
                 HF_DATASETS_CACHE=str(output / 'cache/datasets'),
                 HF_MODULES_CACHE=str(output / 'cache/modules'),
                 XDG_CACHE_HOME=str(output / 'cache'),
                 TORCH_HOME=str(output / 'cache/torch'), TMPDIR=str(output / 'tmp'))
    for path in paths.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    os.environ.update(paths, HF_HUB_OFFLINE='1' if offline else '0',
                      HF_DATASETS_OFFLINE='1' if offline else '0',
                      TRANSFORMERS_OFFLINE='1' if offline else '0',
                      HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    return output, cache


def _stable_belebele(task, dataset):
    """Replace upstream set-enumerated query IDs with stable first occurrence IDs."""
    task.corpus, task.queries, task.relevant_docs = {}, {}, {}
    for subset in task.hf_subsets:
        languages = task.metadata.eval_langs[subset]
        corpus_rows, query_rows = (dataset[language.replace('-', '_')] for language in languages)
        links, corpus = {}, {}
        for row in corpus_rows:
            if row['link'] not in links:
                document = f'C{len(links)}'
                links[row['link']] = document
                corpus[document] = dict(title='', text=row['flores_passage'])
        questions, queries, qrels = {}, {}, {}
        for row in query_rows:
            text = row['question']
            if text not in questions:
                questions[text] = f'Q{len(questions)}'
            query = questions[text]
            queries[query] = text
            qrels.setdefault(query, {})[links[row['link']]] = 1
        task.corpus[subset] = {'test': corpus}
        task.queries[subset] = {'test': queries}
        task.relevant_docs[subset] = {'test': qrels}
    task.dataset, task.data_loaded = dataset, True


def checked_task(spec):
    """Instantiate through MTEB's actual API and verify the frozen transform."""
    import mteb
    task = mteb.get_task(spec['name'])
    source = Path(inspect.getfile(type(task)))
    if (sha(source) != spec['task_source_sha256'] or
            task.metadata.dataset != spec['dataset'] or
            list(task.hf_subsets) != spec['subsets'] or
            task.metadata.eval_splits != spec['eval_splits'] or task.seed != 42):
        raise ValueError('Pinned MTEB task metadata or transformation implementation changed')
    return task


def _load_task(spec, output, cache, offline):
    import datasets
    import mteb
    from datasets import DownloadConfig
    if mteb.__version__ != '1.38.9' or datasets.__version__ != '2.21.0':
        raise ValueError('Expanded source preparation requires mteb==1.38.9 and datasets==2.21.0')
    datasets.config.HF_DATASETS_CACHE = output / 'cache/datasets'
    datasets.config.HF_MODULES_CACHE = str(output / 'cache/modules')
    task = checked_task(spec)
    source = Path(inspect.getfile(type(task)))
    dataset = spec['dataset']
    revisions = {dataset['path']: dataset['revision']}
    if spec['name'] == 'WikipediaRetrievalMultilingual':
        for role in ('corpus', 'qrels'):
            revisions[dataset['path'].replace('queries', role)] = dataset['revision_' + role]
    calls = []
    original = datasets.load_dataset
    def pinned_load(*args, **kwargs):
        repository = args[0] if args else kwargs['path']
        if repository not in revisions:
            raise ValueError('Unregistered dataset dependency: ' + str(repository))
        requested = kwargs.get('revision')
        if requested is not None and requested != revisions[repository]:
            raise ValueError('Dataset revision differs from frozen registry')
        kwargs.update(revision=revisions[repository], cache_dir=str(output / 'cache/datasets'),
                      download_config=DownloadConfig(cache_dir=str(output / 'cache/downloads'),
                                                     local_files_only=offline))
        if (spec['kind'] == 'Retrieval' and
                spec['name'] not in ['BelebeleRetrieval', 'WikipediaRetrievalMultilingual'] and
                len(args) < 2 and 'name' not in kwargs):
            # In offline mode datasets cannot infer a repo's default when
            # corpus, queries and default configurations are all cached.
            kwargs['name'] = 'default'
        result = original(*args, **kwargs)
        calls.append(dict(repository=repository, revision=revisions[repository],
                          config=kwargs.get('name', args[1] if len(args) > 1 else None),
                          trust_remote_code=bool(kwargs.get('trust_remote_code', False)),
                          splits={k: dict(rows=len(v), fingerprint=v._fingerprint,
                              download_checksums=v.info.download_checksums) for k, v in result.items()}
                          if isinstance(result, dict) else dict(rows=len(result), fingerprint=result._fingerprint)))
        return result
    # Task classes import load_dataset both directly and through datasets. Pin
    # every already imported MTEB alias so the default retrieval loader cannot
    # accidentally fetch its unpinned default revision.
    aliases = [module for name, module in list(sys.modules.items())
               if name.startswith('mteb.') and getattr(module, 'load_dataset', None) is original]
    with ExitStack() as stack:
        stack.enter_context(patch.object(datasets, 'load_dataset', pinned_load))
        for module in aliases:
            stack.enter_context(patch.object(module, 'load_dataset', pinned_load))
        if spec['name'] == 'BelebeleRetrieval':
            _stable_belebele(task, pinned_load(**dataset))
        else:
            task.load_data()
    notes = ['All upstream dataset loader calls receive the frozen registry revision explicitly.']
    if spec['name'] == 'BelebeleRetrieval':
        notes.append('Upstream enumerate(set(questions)) query IDs are replaced by deterministic first-occurrence IDs; text, corpus and judgments are preserved.')
    return task, dict(mteb_version=mteb.__version__, datasets_version=datasets.__version__,
                      task_source_sha256=sha(source), loads=calls, notes=notes)


def prepare_task(name, output, cache_dir, offline=False):
    """Export and seal one complete task, resuming only checksum-verified work."""
    spec = enumerate_suite([name])['tasks'][0]
    output, cache = _paths(output, cache_dir, offline)
    folder = output / 'tasks' / name
    binding = dict(registry_sha256=sha(REGISTRY), implementation_sha256=sha(__file__), task=name)
    if (folder / 'manifest.json').exists():
        stage = verify(folder)
        if stage['metadata'].get('binding') != binding:
            raise ValueError('Prepared suite task source binding changed')
        return _read(folder / 'task_part.json')
    task, provenance = _load_task(spec, output, cache, offline)
    shards, files = [], []
    for subset in spec['subsets']:
        for split in spec['eval_splits']:
            record = extract_shard(task, name, subset, split, spec['kind'])
            record['source'] = dict(dataset=spec['dataset'], mteb_version='1.38.9',
                                   task_source_sha256=spec['task_source_sha256'],
                                   subset=subset, split=split, seed=42)
            path = folder / subset / split / 'task.json'
            write_json(path, record)
            relative = path.relative_to(output).as_posix()
            shards.append(dict(task=name, subset=subset, split=split, kind=spec['kind'],
                               path=relative, sha256=sha(path),
                               role_counts={role: len(rows) for role, rows in record['roles'].items()},
                               pair_count=len(record.get('pairs', []))))
            files.append(path.relative_to(folder).as_posix())
    part = dict(schema_version=1, task=name, registry=spec, shards=shards,
                binding=binding, source_protocol=provenance)
    write_json(folder / 'task_part.json', part)
    seal(folder, files + ['task_part.json'], dict(binding=binding, shard_count=len(shards)))
    print('PREPARED', name, len(shards), 'shards', flush=True)
    return part


def prepare_suite(output, cache_dir, *, tasks=None, offline=False):
    """Prepare all requested official units and publish a complete suite index."""
    registry = enumerate_suite(tasks)
    output, cache = _paths(output, cache_dir, offline)
    binding = dict(registry_sha256=sha(REGISTRY), implementation_sha256=sha(__file__),
                   tasks=[spec['name'] for spec in registry['tasks']])
    if (output / 'manifest.json').exists():
        stage = verify(output)
        if stage['metadata'].get('binding') != binding:
            raise ValueError('Suite source selection or implementation changed')
        return _read(output / 'suite.json')
    parts = [prepare_task(spec['name'], output, cache, offline) for spec in registry['tasks']]
    result = dict(schema_version=1, tasks=binding['tasks'], registry=registry,
                  shards=[shard for part in parts for shard in part['shards']],
                  binding=binding,
                  reducer='Each task reports each official evaluation split; within a split use an unweighted mean over language subsets. Split aggregates are explicitly named and never substituted for test results.')
    write_json(output / 'suite.json', result)
    files = ['suite.json']
    for part in parts:
        folder = output / 'tasks' / part['task']
        manifest = verify(folder)
        files.extend((folder / name).relative_to(output).as_posix() for name in manifest['files'])
        files.append((folder / 'manifest.json').relative_to(output).as_posix())
    seal(output, files, dict(binding=binding, shard_count=len(result['shards'])))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args(argv)
    if args.list:
        print(json.dumps(enumerate_suite(args.tasks), indent=2, ensure_ascii=False))
    else:
        if args.output is None or args.cache_dir is None:
            parser.error('--output and --cache-dir are required for source preparation')
        prepare_suite(args.output, args.cache_dir, tasks=args.tasks, offline=args.offline)


if __name__ == '__main__':
    main()
