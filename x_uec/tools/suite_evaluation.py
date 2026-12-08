"""Bounded, sealed evaluation of the thirteen frozen alignment conditions.

No model inference, uncertainty fitting, label-based tuning, or support
resampling occurs here. Native producer pages are checked before evaluation
and on resume. All pair scores and features remain float64. Each condition is
sealed independently; a shard is complete only when every requested condition
has a verified seal. Incomplete conditions can be recomputed under the same
immutable request, while completed conditions are reused without rewriting.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

import covariance_ops as ops
from standalone.storage import safe_file, seal, sha, verify, write_json
from tools import performance_core as deterministic
from tools import uec_bridge as bridge


MODELS = ops.MODEL_ORDER
ARMS = ('gpa', 'caia')
CONDITIONS = deterministic.CONDITIONS + ('uec_gpa', 'uec_caia')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def _jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')


def _signature(path):
    value = Path(path).stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _verified_file(store, path, expected):
    """Reuse a verified immutable file while its filesystem identity is stable."""
    cache = store.__dict__.setdefault('_evaluation_verified_files', {})
    signature = _signature(path)
    token = str(Path(path).resolve())
    if cache.get(token) != (expected, signature):
        if sha(path) != expected:
            raise ValueError('Input checksum changed: ' + token)
        cache[token] = expected, signature


def _verified_producer(store, destination):
    manifest = _read(destination / 'manifest.json')
    signature = tuple((name, _signature(safe_file(destination, name))) for name in sorted(manifest['files']))
    manifest_hash = sha(destination / 'manifest.json')
    token = str(destination.resolve())
    cache = store.__dict__.setdefault('_evaluation_verified_producers', {})
    if cache.get(token) != (manifest_hash, signature):
        verify(destination)
        cache[token] = manifest_hash, signature
    return manifest, manifest_hash


def _protocol(data, blocked_hashes):
    """Retain original row/pair/support identities while excluding fit texts."""
    kind = data.get('kind')
    required = {'STS': {'texts'}, 'Retrieval': {'queries', 'corpus'},
                'Classification': {'support', 'test'}}
    if kind not in required or set(data.get('roles', {})) != required[kind]:
        raise ValueError('Unsupported kind or mismatched source roles')
    if not isinstance(data.get('task'), str) or not data['task']:
        raise ValueError('Missing task name')
    blocked = set(blocked_hashes)
    if any(not isinstance(h, str) or len(h) != 64 or any(c not in '0123456789abcdef' for c in h)
           for h in blocked):
        raise ValueError('Blocked fit endpoint hashes must be SHA256 strings')
    keep, audit_roles = {}, {}
    for role, rows in data['roles'].items():
        if not isinstance(rows, list) or not rows:
            raise ValueError('Empty source role: ' + role)
        identities, hashes = [], []
        for row in rows:
            identity = row.get('row_id')
            if not isinstance(identity, str) or not identity:
                raise ValueError('Invalid source row ID')
            identities.append(identity)
            hashed = deterministic.canonical_text_sha256(row.get('text'))
            if row.get('canonical_text_sha256') != hashed:
                raise ValueError('Canonical source text hash mismatch')
            hashes.append(hashed)
        if len(set(identities)) != len(identities):
            raise ValueError('Duplicate source row IDs')
        indices = [i for i, h in enumerate(hashes) if h not in blocked]
        removed = [i for i, h in enumerate(hashes) if h in blocked]
        keep[role] = indices
        audit_roles[role] = dict(count_before=len(rows), count_after=len(indices),
            blocked_count=len(removed), blocked_original_indices=removed,
            blocked_row_ids=[identities[i] for i in removed],
            blocked_text_hashes=[hashes[i] for i in removed],
            kept_original_indices=indices, row_ids_after=[identities[i] for i in indices])
    audit = dict(blocked_hash_count=len(blocked), roles=audit_roles,
        policy='Exclude only explicitly supplied hashes; an empty set retains every official evaluation item; NFC and newline canonicalization only')
    if kind == 'STS':
        pairs = data.get('pairs')
        if not isinstance(pairs, list) or not pairs:
            raise ValueError('Missing STS pairs')
        identities = [p.get('id') for p in pairs]
        if any(not isinstance(i, str) or not i for i in identities) or len(set(identities)) != len(identities):
            raise ValueError('Invalid STS pair IDs')
        retained = set(keep['texts'])
        kept, dropped = [], []
        for pair in pairs:
            left, right = pair.get('left_index'), pair.get('right_index')
            if (type(left) is not int or type(right) is not int or min(left, right) < 0 or
                    max(left, right) >= len(data['roles']['texts']) or
                    not isinstance(pair.get('gold'), (int, float)) or not np.isfinite(pair['gold'])):
                raise ValueError('Invalid STS pair indices/gold')
            if left in retained and right in retained:
                kept.append(pair)
            else:
                dropped.append(dict(pair_id=pair['id'], left_index=left, right_index=right,
                    reason='blocked_fit_endpoint', blocked_left=left not in retained,
                    blocked_right=right not in retained))
        if len(kept) < 2 or np.ptp([p['gold'] for p in kept]) == 0:
            raise ValueError('STS needs at least two surviving pairs with nonconstant gold')
        protocol = dict(pairs=kept, gold=np.array([p['gold'] for p in kept], dtype=np.float64))
        audit.update(pair_count_before=len(pairs), pair_count_after=len(kept),
                     excluded_pair_ids=[p['pair_id'] for p in dropped], excluded_pairs=dropped,
                     pair_ids_after=[p['id'] for p in kept])
    elif kind == 'Retrieval':
        qrels = data.get('qrels')
        if not isinstance(qrels, dict):
            raise ValueError('Missing retrieval qrels')
        all_q = {r['row_id'] for r in data['roles']['queries']}
        all_c = {r['row_id'] for r in data['roles']['corpus']}
        if set(qrels) - all_q:
            raise ValueError('Qrels reference an unknown query')
        for judgments in qrels.values():
            if not isinstance(judgments, dict) or set(judgments) - all_c:
                raise ValueError('Qrels reference an unknown document')
            grades = np.array(list(judgments.values()), dtype=np.float64)
            if not np.isfinite(grades).all() or np.any(grades < 0):
                raise ValueError('Invalid relevance grades')
        corpus_ids = [data['roles']['corpus'][i]['row_id'] for i in keep['corpus']]
        remaining = set(corpus_ids)
        kept_q, judged, unjudged, lost, zero = [], {}, [], [], []
        for position in keep['queries']:
            identity = data['roles']['queries'][position]['row_id']
            if identity not in qrels:
                unjudged.append(identity)
                continue
            if not any(g > 0 for g in qrels[identity].values()):
                zero.append(identity)
                continue
            filtered = {d: g for d, g in qrels[identity].items() if d in remaining}
            if not any(g > 0 for g in filtered.values()):
                lost.append(identity)
                continue
            kept_q.append(position)
            judged[identity] = filtered
        keep['queries'] = kept_q
        query_ids = [data['roles']['queries'][i]['row_id'] for i in kept_q]
        if not corpus_ids or not query_ids:
            raise ValueError('No judged queries with surviving positives')
        audit_roles['queries'].update(count_after=len(kept_q), kept_original_indices=kept_q,
                                      row_ids_after=query_ids)
        protocol = dict(qrels=judged, query_ids=query_ids, corpus_ids=corpus_ids)
        audit.update(query_ids_after=query_ids, corpus_ids_after=corpus_ids,
            unjudged_query_ids=unjudged, queries_losing_all_positives=lost,
            queries_without_original_positives=zero,
            qrel_count_before=sum(map(len, qrels.values())), qrel_count_after=sum(map(len, judged.values())))
    else:
        labels = data.get('labels', {})
        for role in ('support', 'test'):
            if len(labels.get(role, [])) != len(data['roles'][role]) or not keep[role]:
                raise ValueError('Invalid or empty classification labels: ' + role)
        classes = labels.get('class_order', [])
        if not classes or len(set(classes)) != len(classes) or not set(labels['support'] + labels['test']).issubset(classes):
            raise ValueError('Invalid classification class_order')
        trials = labels.get('support_positions', [])
        if len(trials) != 10:
            raise ValueError('Exactly ten original support trials are required')
        remap = {old: new for new, old in enumerate(keep['support'])}
        filtered, removed = [], []
        for trial in trials:
            if (not isinstance(trial, list) or any(type(i) is not int or i < 0 or
                    i >= len(data['roles']['support']) for i in trial)):
                raise ValueError('Invalid original support positions')
            after = [remap[i] for i in trial if i in remap]
            if len({labels['support'][i] for i in trial if i in remap}) < 2:
                raise ValueError('Fewer than two classes survive in a fixed support trial; no resampling allowed')
            filtered.append(after)
            removed.append([i for i in trial if i not in remap])
        protocol = dict(y=np.asarray(labels['support'])[keep['support']],
            gold=np.asarray(labels['test'])[keep['test']], trials=filtered, class_order=classes)
        audit.update(class_order=classes, support_positions_before=trials,
            support_positions_after=filtered, support_positions_removed_by_trial=removed,
            support_trial_count_before=10, support_trial_count_after=10)
    return keep, protocol, audit


def _input_identity(store, shard_number):
    """Bind source, pool mapping, page producer seals and native array bytes."""
    folder = Path(store.folder).resolve()
    manifest = _read(folder / 'manifest.json')
    _verified_file(store, folder / 'pool_index.json', manifest['files']['pool_index.json'])
    disk_index = _read(folder / 'pool_index.json')
    if disk_index != store.index:
        raise ValueError('Loaded pool index differs from immutable pool source')
    if type(shard_number) is not int or not 0 <= shard_number < len(store.index['shards']):
        raise ValueError('Invalid shard_number')
    entry = store.index['shards'][shard_number]
    path = Path(entry['source_path'])
    _verified_file(store, path, entry['source_sha256'])
    data = _read(path)
    if store.task(shard_number) != data:
        raise ValueError('Cached task differs from source')
    pages, mappings = {}, {}
    size = store.index['request']['page_size']
    for role, by_model in entry['roles'].items():
        expected_pool_ids = np.array(['text:' + hashlib.sha256(row['text'].encode('utf8')).hexdigest()
                                      for row in data['roles'][role]])
        for model, mapping in by_model.items():
            name = mapping['indices']; file = safe_file(folder, name)
            _verified_file(store, file, manifest['files'][name])
            indices = np.load(file, mmap_mode='r', allow_pickle=False)
            group = store.index['groups'][mapping['group']]
            if (indices.shape != (len(data['roles'][role]),) or indices.dtype.kind not in 'iu' or
                    np.any(indices < 0) or np.any(indices >= group['count'])):
                raise ValueError('Invalid pool row mapping')
            mappings[role + '/' + model] = manifest['files'][name]
            for page_number in np.unique(indices // size):
                page = group['pages'][int(page_number)]
                token = page['output']
                destination = safe_file(folder, token)
                selected = np.flatnonzero(indices // size == page_number)
                local = indices[selected] % size
                for side in ('mean_ids', 'variance_ids'):
                    independent = np.load(destination / (side + '.npy'), mmap_mode='r', allow_pickle=False)
                    if (independent.shape != (page['count'],) or independent.dtype.kind != 'U' or
                            not np.array_equal(independent[local], expected_pool_ids[selected])):
                        raise ValueError('Native producer row mapping differs from original source text')
                if token in pages:
                    continue
                _verified_file(store, safe_file(folder, page['rows']), page['sha256'])
                producer, manifest_hash = _verified_producer(store, destination)
                required = {'request.json', 'mean.npy', 'variance.npy', 'mean_ids.npy', 'variance_ids.npy'}
                if not required.issubset(producer['files']):
                    raise ValueError('Native producer seal does not bind independent mean/variance arrays and IDs')
                from embedding_export.exporter import producer_hashes
                encoded_request = _read(destination / 'request.json')
                if (encoded_request.get('producer') != producer_hashes() or encoded_request.get('model') != model
                        or encoded_request.get('policy', {}).get('prompt') != group['prompt']
                        or encoded_request.get('smoke_max_rows') is not None
                        or encoded_request.get('source_rows') != page['count']
                        or encoded_request.get('selected_rows') != page['count']):
                    raise ValueError('Native producer source/prompt/coverage changed')
                expected_precision = getattr(store, 'gte_variance_dtype', None)
                if expected_precision is not None and encoded_request.get('gte_variance_dtype', 'float64') != expected_precision:
                    raise ValueError('Native producer variance precision differs from evaluation request')
                source_files = encoded_request.get('source_metadata', {}).get('source_files', {})
                if (source_files.get(str(folder / 'manifest.json')) != sha(folder / 'manifest.json')
                        or source_files.get(str(folder / page['rows'])) != page['sha256']):
                    raise ValueError('Native producer source binding changed')
                gaussian_dirs = getattr(store, 'gaussian_dirs', None)
                if gaussian_dirs is not None:
                    gaussian_manifest = Path(gaussian_dirs[model]) / 'manifest.json'
                    if encoded_request.get('gaussian', {}).get('manifest_sha256') != sha(gaussian_manifest):
                        raise ValueError('Native producer Gaussian binding changed')
                pages[token] = dict(manifest_sha256=manifest_hash,
                    rows_sha256=page['sha256'], producer_metadata=producer.get('metadata', {}))
    return dict(source=dict(path=str(path.resolve()), sha256=entry['source_sha256']),
        pool_path=str(folder), pool_manifest_sha256=sha(folder / 'manifest.json'),
        pool_index_sha256=sha(folder / 'pool_index.json'), mappings=mappings, native_pages=pages), data


def _map_identity(maps_by_arm):
    if set(maps_by_arm) != set(ARMS):
        raise ValueError('Both gpa and caia maps are required')
    result = {arm: ops.map_metadata(maps_by_arm[arm]) for arm in ARMS}
    for meta in result.values():
        if meta['dtype'] != 'float64':
            raise ValueError('Suite evaluation requires explicit float64 maps')
    if result['gpa']['dimensions'] != result['caia']['dimensions'] or result['gpa']['common_dimension'] != result['caia']['common_dimension']:
        raise ValueError('Map arm dimensions differ')
    return result


def _native(store, shard_number, role, positions, data):
    value = store.read(shard_number, role, positions)
    expected = np.array([data['roles'][role][int(i)]['row_id'] for i in positions])
    if any(not np.array_equal(np.asarray(value['ids_by_model'][m]), expected) for m in MODELS):
        raise ValueError('Pool read changed original evaluation identities')
    for model in MODELS:
        mu, var = value['native_means'][model], value['native_vars'][model]
        if (mu.dtype != np.float64 or var.dtype != np.float64 or mu.ndim != 2 or mu.shape != var.shape or
                len(mu) != len(expected) or not np.isfinite(mu).all() or not np.isfinite(var).all() or np.any(var < 0)):
            raise ValueError('Invalid float64 native moments')
    return value


def _features(value, condition, maps_by_arm, temperature):
    prefix, name = condition.split('_', 1)
    if prefix == 'uec':
        return bridge.prepare_role(**value, maps=maps_by_arm[name], temperature=temperature)
    mu = {m: deterministic.normalize_rows(value['native_means'][m]) for m in MODELS}
    if prefix == 'native':
        return mu[name]
    if prefix in ARMS:
        return deterministic.normalize_rows(mu[name] @ maps_by_arm[prefix][name])
    return deterministic.normalize_rows(sum(mu[m] @ maps_by_arm[name][m] for m in MODELS) / 3)


def _unit_features(prepared):
    return prepared['fused_mean'] if isinstance(prepared, dict) else prepared


def retrieval_query_metrics(judgments, ranking):
    """TREC linear-gain NDCG; map_cut divides by all relevant documents."""
    positive = {d for d, grade in judgments.items() if grade > 0}
    if not positive:
        raise ValueError('Retrieval metric requires a positive judgment')
    identities = [r[0] for r in ranking]
    if len(set(identities)) != len(identities):
        raise ValueError('Duplicate ranked document')
    relevance = np.array([d in positive for d in identities[:10]], dtype=np.int64)
    grades = np.array([judgments.get(d, 0) for d in identities[:10]], dtype=np.float64)
    ideal = np.array(sorted(judgments.values(), reverse=True)[:10], dtype=np.float64)
    ndcg = np.sum(grades / np.log2(np.arange(len(grades)) + 2)) / np.sum(ideal / np.log2(np.arange(len(ideal)) + 2))
    precision = np.cumsum(relevance) / (np.arange(len(relevance)) + 1)
    first = np.flatnonzero(relevance)
    auc = None
    if len(np.unique(relevance)) == 2:
        auc = float(roc_auc_score(relevance, [float(r[1]) for r in ranking[:10]]))
    return dict(ndcg_at_10=float(ndcg), recall_at_10=float(relevance.sum() / len(positive)),
        recall_at_100=sum(d in positive for d in identities[:100]) / len(positive),
        map_at_10=float(np.sum(precision * relevance) / len(positive)),
        mrr_at_10=float(1 / (first[0] + 1)) if len(first) else 0., auroc_at_10=auc)


def _progress(folder, condition, **values):
    write_json(folder / 'progress.json', dict(condition=condition, status='running', **values))


def _retrieval(store, shard, data, keep, protocol, condition, maps, overlap, folder,
               temperature, beta, query_batch, document_batch):
    ordered_docs = sorted(keep['corpus'], key=lambda i: data['roles']['corpus'][i]['row_id'], reverse=True)
    k = min(100, len(ordered_docs))
    totals, count, auc_count, files = {}, 0, 0, []
    uec = condition.startswith('uec_')
    for offset in range(0, len(keep['queries']), query_batch):
        positions = keep['queries'][offset:offset + query_batch]
        q = _features(_native(store, shard, 'queries', positions, data), condition, maps, temperature)
        cache = bridge.prepare_query_cache(q, overlap) if uec else None
        scores, doc_positions = np.empty((len(positions), 0)), np.empty((len(positions), 0), dtype=np.int64)
        for start in range(0, len(ordered_docs), document_batch):
            chosen = ordered_docs[start:start + document_batch]
            d = _features(_native(store, shard, 'corpus', chosen, data), condition, maps, temperature)
            block = bridge.score_block(q, d, overlap, beta=beta, query_cache=cache)['score'] if uec else q @ d.T
            combined = np.concatenate([scores, block], axis=1)
            candidates = np.concatenate([doc_positions, np.broadcast_to(chosen, (len(positions), len(chosen)))], axis=1)
            # Chunks arrive in reverse ID order, so stable score sorts preserve
            # that exact tie order through every top-k merge.
            selected = np.argsort(-combined, axis=1, kind='stable')[:, :k]
            scores = np.take_along_axis(combined, selected, axis=1)
            doc_positions = np.take_along_axis(candidates, selected, axis=1)
        records = []
        for i, position in enumerate(positions):
            identity = data['roles']['queries'][position]['row_id']
            ranking = [(data['roles']['corpus'][int(j)]['row_id'], float(s))
                       for j, s in zip(doc_positions[i], scores[i])]
            metric = retrieval_query_metrics(protocol['qrels'][identity], ranking)
            for name, number in metric.items():
                if number is not None:
                    totals[name] = totals.get(name, 0.) + number
            auc_count += metric['auroc_at_10'] is not None
            count += 1
            records.append(dict(query_id=identity, original_query_index=position,
                                ranking=ranking, metrics=metric))
        relative = f'predictions/{offset // query_batch:06d}.jsonl'
        _jsonl(folder / relative, records); files.append(relative)
        _progress(folder, condition, queries_complete=count, query_count=len(keep['queries']),
                  corpus_count=len(ordered_docs))
    metric = {name: value / (auc_count if name == 'auroc_at_10' else count) for name, value in totals.items()}
    metric.setdefault('auroc_at_10', None)
    metric.update(query_count=count, corpus_count=len(ordered_docs), auroc_at_10_defined_queries=auc_count,
                  primary_metric='ndcg_at_10', score100=100 * metric['ndcg_at_10'])
    return metric, dict(tie_policy='descending score; reverse lexicographic document ID for exact ties',
        retrieval_auroc_policy='top-10 retrieved positives versus nonpositives; macro only over queries with both classes',
        map_policy='TREC map_cut.10; precision sum divided by total surviving relevant documents'), files


def _sts(store, shard, data, protocol, condition, maps, overlap, folder,
         temperature, beta, chunk_size):
    predictions = np.empty(len(protocol['pairs']), dtype=np.float64)
    files = []
    for offset in range(0, len(predictions), chunk_size):
        pairs = protocol['pairs'][offset:offset + chunk_size]
        selected = sorted({p[k] for p in pairs for k in ('left_index', 'right_index')})
        local = {original: i for i, original in enumerate(selected)}
        features = _features(_native(store, shard, 'texts', selected, data), condition, maps, temperature)
        left = np.array([local[p['left_index']] for p in pairs])
        right = np.array([local[p['right_index']] for p in pairs])
        score = (bridge.score_pairs(features, left, right, overlap, beta=beta, chunk_size=chunk_size)['score']
                 if condition.startswith('uec_') else np.einsum('ij,ij->i', features[left], features[right]))
        predictions[offset:offset + len(pairs)] = score
        relative = f'predictions/{offset // chunk_size:06d}.jsonl'
        _jsonl(folder / relative, [dict(pair_id=p['id'], left_index=p['left_index'], right_index=p['right_index'],
                    score=float(s), gold=p['gold']) for p, s in zip(pairs, score)])
        files.append(relative)
        _progress(folder, condition, pairs_complete=offset + len(pairs), pair_count=len(predictions))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        spearman = float(spearmanr(predictions, protocol['gold']).statistic)
        pearson = float(pearsonr(predictions, protocol['gold']).statistic)
    spearman = spearman if np.isfinite(spearman) else None
    pearson = pearson if np.isfinite(pearson) else None
    return dict(spearman=spearman, pearson=pearson, pair_count=len(predictions), primary_metric='spearman',
                score100=100 * spearman if spearman is not None else None), dict(
                warnings=[str(w.message) for w in caught], undefined_metric_policy='null with recorded warnings'), files


def _classification_auc(gold, probability, classes):
    if len(classes) < 2 or set(np.unique(gold)) != set(classes):
        return None
    if len(classes) == 2:
        return float(roc_auc_score(gold == classes[1], probability[:, 1]))
    return float(np.mean([roc_auc_score(gold == cls, probability[:, i]) for i, cls in enumerate(classes)]))


def _classification(store, shard, data, keep, protocol, condition, maps, folder,
                    temperature, document_batch):
    support = []
    for start in range(0, len(keep['support']), document_batch):
        selected = keep['support'][start:start + document_batch]
        support.append(_unit_features(_features(_native(store, shard, 'support', selected, data), condition, maps, temperature)))
    support = np.concatenate(support)
    estimators, trials, probabilities, files = [], [], [], []
    probability_folder = folder / 'probabilities'; probability_folder.mkdir(exist_ok=True)
    for index, positions in enumerate(protocol['trials']):
        clf = LogisticRegression(random_state=42, n_jobs=1, max_iter=100)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            clf.fit(support[positions], protocol['y'][positions])
        estimators.append(clf)
        relative = f'probabilities/{index:02d}.npy'
        probabilities.append(np.lib.format.open_memmap(folder / relative, mode='w+', dtype=np.float64,
            shape=(len(keep['test']), len(clf.classes_))))
        files.append(relative)
        missing = [cls for cls in protocol['class_order'] if cls not in clf.classes_]
        trials.append(dict(trial_index=index, support_positions=positions,
            support_original_indices=[keep['support'][i] for i in positions], classes=clf.classes_.tolist(),
            support_class_counts={str(cls): int(np.count_nonzero(protocol['y'][positions] == cls)) for cls in clf.classes_},
            missing_support_classes=missing, n_iter=clf.n_iter_.tolist(),
            converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught),
            warnings=[str(w.message) for w in caught], parameters=clf.get_params(),
            coefficients=clf.coef_.tolist(), intercept=clf.intercept_.tolist()))
    prediction_arrays = [np.empty(len(keep['test']), dtype=protocol['gold'].dtype) for _ in estimators]
    for offset in range(0, len(keep['test']), document_batch):
        selected = keep['test'][offset:offset + document_batch]
        features = _unit_features(_features(_native(store, shard, 'test', selected, data), condition, maps, temperature))
        chunk_predictions = []
        for i, clf in enumerate(estimators):
            p = clf.predict_proba(features)
            predictions = clf.classes_[np.argmax(p, axis=1)]
            prediction_arrays[i][offset:offset + len(selected)] = predictions
            probabilities[i][offset:offset + len(selected)] = p
            chunk_predictions.append(predictions.tolist())
        relative = f'predictions/{offset // document_batch:06d}.jsonl'
        _jsonl(folder / relative, [dict(row_id=data['roles']['test'][position]['row_id'],
            original_test_index=position, gold=protocol['gold'][offset + j].item(),
            predictions=[p[j] for p in chunk_predictions]) for j, position in enumerate(selected)])
        files.append(relative)
        _progress(folder, condition, test_rows_complete=offset + len(selected), test_count=len(keep['test']), trial_count=10)
    for i, (predictions, probability, clf) in enumerate(zip(prediction_arrays, probabilities, estimators)):
        probability.flush()
        auc = _classification_auc(protocol['gold'], probability, clf.classes_)
        trials[i].update(accuracy=float(accuracy_score(protocol['gold'], predictions)),
            macro_f1=float(f1_score(protocol['gold'], predictions, average='macro', zero_division=0)), auroc=auc)
        if auc is None:
            trials[i]['warnings'].append('AUROC undefined: test classes differ from trained classes or fewer than two classes')
    aucs = [t['auroc'] for t in trials if t['auroc'] is not None]
    metric = dict(accuracy=float(np.mean([t['accuracy'] for t in trials])),
        macro_f1=float(np.mean([t['macro_f1'] for t in trials])),
        auroc=float(np.mean(aucs)) if aucs else None, auroc_defined_trials=len(aucs),
        trial_count=10, test_count=len(keep['test']), primary_metric='accuracy')
    metric['score100'] = 100 * metric['accuracy']
    return metric, dict(trials=trials, classification_protocol=dict(random_state=42, n_jobs=1,
        max_iter=100, trial_count=10, support_resampled=False, class_order=protocol['class_order'],
        pairwise_penalty_applied=False,
        uncertainty_usage='row trace weights in unit fused means' if condition.startswith('uec_') else 'none',
        auroc_policy='binary positive class clf.classes_[1]; multiclass macro one-versus-rest; null when class coverage differs')), files


def evaluate_shard(store, shard_number, maps_by_arm, blocked_hashes, output, *,
                   temperature=1.8, beta=.01, query_batch=128, document_batch=2048, conditions=None):
    """Evaluate and seal one official task/subset/split using pooled native rows.

    ``conditions=None`` runs all thirteen frozen conditions. Explicit subsets
    use the same fixed order and are recorded as partial condition coverage.
    A changed source, producer, map, block size, condition set, code, package
    version, or fit-exclusion set requires a fresh output directory.

    Retrieval prepares one document chunk at a time and caches WqB per query
    block. No full query-by-corpus array or per-document dense covariance is
    allocated. Classification keeps only its fixed support features in memory;
    probabilities are written to memmaps and test predictions to JSONL chunks.
    """
    if type(query_batch) is not int or type(document_batch) is not int or min(query_batch, document_batch) < 1:
        raise ValueError('Positive integer query/document batches required')
    temperature = bridge._scalar(temperature, 'temperature', positive=True)
    beta = bridge._scalar(beta, 'beta')
    selected = list(CONDITIONS) if conditions is None else list(conditions)
    if not selected or len(set(selected)) != len(selected) or any(c not in CONDITIONS for c in selected):
        raise ValueError('Unknown, repeated or empty condition selection')
    selected = [c for c in CONDITIONS if c in selected]
    blocked_hashes = set(blocked_hashes)
    identity, data = _input_identity(store, shard_number)
    map_identity = _map_identity(maps_by_arm)
    keep, protocol, audit = _protocol(data, blocked_hashes)
    producer_files = [Path(__file__), Path(bridge.__file__), Path(ops.__file__),
                      Path(deterministic.__file__), Path(__file__).with_name('suite_pools.py')]
    request = dict(schema_version=1, shard_number=shard_number, task=data['task'], kind=data['kind'],
        subset=data.get('subset'), split=data.get('split'), inputs=identity, maps=map_identity,
        temperature=temperature, beta=beta, query_batch=query_batch, document_batch=document_batch,
        conditions=selected, full_condition_set=selected == list(CONDITIONS),
        blocked_endpoint_hash_count=len(blocked_hashes), blocked_endpoint_hashes_sha256=_digest(sorted(blocked_hashes)),
        producer_sha256={p.name: sha(p) for p in producer_files},
        package_versions={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-learn')},
        score_definition='mu_dot / sqrt(1 + pi * beta * full_covariance_dot_variance / 8)',
        coefficient_definition='softmax(-sum(native_variance)/temperature)',
        normalization=bridge.NORMALIZATION_STAGE)
    # Metadata from the raw core includes tuples. Compare the canonical JSON
    # representation on both the first run and resume.
    request = json.loads(json.dumps(request, ensure_ascii=False, allow_nan=False))
    request_hash = _digest(request)
    output = Path(output).resolve()
    if output.is_relative_to(Path('/home')):
        raise ValueError('Evaluation outputs must live on /data, not /home')
    if output.exists():
        if not (output / 'request.json').exists():
            if any(output.iterdir()):
                raise ValueError('Unknown evaluation output; refusing to overwrite')
        elif _read(output / 'request.json') != request:
            raise ValueError('Evaluation request/source/producer changed; use a fresh output directory')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'request.json', request)
    if (output / 'manifest.json').exists():
        verify(output)
        for condition in selected:
            verify(output / 'conditions' / condition)
        return dict(_read(output / 'receipt.json'), manifest=verify(output))
    write_json(output / 'status.json', dict(status='running', request_sha256=request_hash, conditions_complete=[]))
    write_json(output / 'exclusion_audit.json', audit)
    metrics, completed = [], []
    overlaps = {}
    for condition in selected:
        folder = output / 'conditions' / condition
        condition_request = dict(request_sha256=request_hash, condition=condition)
        if (folder / 'manifest.json').exists():
            verified = verify(folder)
            if verified['metadata'].get('request_sha256') != request_hash or _read(folder / 'request.json') != condition_request:
                raise ValueError('Condition producer/request changed')
            metric = _read(folder / 'metrics.json')
        else:
            if folder.exists() and any(folder.iterdir()) and not (folder / 'request.json').exists():
                raise ValueError('Unknown partial condition output')
            if (folder / 'request.json').exists() and _read(folder / 'request.json') != condition_request:
                raise ValueError('Partial condition request changed')
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / 'request.json', condition_request)
            overlap = None
            if condition.startswith('uec_'):
                arm = condition.split('_', 1)[1]
                if arm not in overlaps:
                    overlaps[arm] = ops.build_overlap_blocks(maps_by_arm[arm])
                overlap = overlaps[arm]
            if data['kind'] == 'Retrieval':
                values, diagnostics, files = _retrieval(store, shard_number, data, keep, protocol, condition,
                    maps_by_arm, overlap, folder, temperature, beta, query_batch, document_batch)
            elif data['kind'] == 'STS':
                values, diagnostics, files = _sts(store, shard_number, data, protocol, condition,
                    maps_by_arm, overlap, folder, temperature, beta, query_batch)
            else:
                values, diagnostics, files = _classification(store, shard_number, data, keep, protocol,
                    condition, maps_by_arm, folder, temperature, document_batch)
            metric = dict(task=data['task'], subset=data.get('subset'), split=data.get('split'),
                          kind=data['kind'], condition=condition, **values)
            diagnostics.update(condition=condition, request_sha256=request_hash,
                evaluation_dtype='float64', coefficient_policy='paper_trace' if condition.startswith('uec_') else
                ('uniform' if condition.startswith('uniform_') else 'single_model'), temperature=temperature, beta=beta,
                pairwise_penalty_applied=condition.startswith('uec_') and data['kind'] != 'Classification')
            write_json(folder / 'metrics.json', metric)
            write_json(folder / 'diagnostics.json', diagnostics)
            write_json(folder / 'progress.json', dict(status='complete', condition=condition))
            seal(folder, ['request.json', 'metrics.json', 'diagnostics.json', 'progress.json', *files],
                 dict(stage='suite_condition', complete=True, condition=condition, request_sha256=request_hash))
        metrics.append(metric); completed.append(condition)
        write_json(output / 'status.json', dict(status='running', request_sha256=request_hash,
                                               conditions_complete=completed))
    # Recheck all source/producer bytes before publishing the final shard seal.
    final_identity, final_data = _input_identity(store, shard_number)
    if final_identity != identity or final_data != data or _map_identity(maps_by_arm) != map_identity or any(sha(p) != request['producer_sha256'][p.name] for p in producer_files):
        raise ValueError('Evaluation source/producer/map changed during scoring')
    write_json(output / 'metrics.json', metrics)
    keys = list(dict.fromkeys(key for row in metrics for key in row))
    with (output / 'metrics.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys); writer.writeheader(); writer.writerows(metrics)
    receipt = dict(status='complete', shard_number=shard_number, task=data['task'], kind=data['kind'],
        subset=data.get('subset'), split=data.get('split'), conditions=selected,
        full_condition_set=selected == list(CONDITIONS), request_sha256=request_hash,
        output=str(output), metrics=metrics)
    write_json(output / 'receipt.json', receipt)
    write_json(output / 'status.json', dict(status='complete', request_sha256=request_hash,
                                           conditions_complete=completed))
    manifest = seal(output, ['request.json', 'status.json', 'exclusion_audit.json', 'metrics.json', 'metrics.csv', 'receipt.json',
                  *(f'conditions/{c}/manifest.json' for c in selected)],
         dict(stage='suite_shard_evaluation', complete=True, request_sha256=request_hash))
    return dict(receipt, manifest=manifest)
