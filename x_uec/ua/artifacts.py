"""Read-only native Gaussian artifacts and portable content checksums."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np


SCHEMA = 'x_uec_native_gaussians_v1'
MOMENT_STAGE = 'encoder_pooling_l2_native_diagonal'
UNIT_TOLERANCE = 1e-5
VALIDATION_ROWS = 1024


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def read_json(path):
    def reject(value):
        raise ValueError('nonfinite JSON value: ' + value)
    return json.loads(Path(path).read_text(), parse_constant=reject)


def _checked_file(root, record):
    path = (root / record['path']).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('artifact path must resolve inside its portable bundle')
    if sha256(path) != record['sha256']:
        raise ValueError('artifact checksum mismatch: ' + record['path'])
    return path


def _validate(means, variances, mean_ids, variance_ids, models, purpose, occurrences):
    order = tuple(models)
    if (len(order) < 2 or any(not isinstance(m, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', m) for m in order)
            or any(set(value) != set(order) for value in (means, variances, mean_ids, variance_ids))):
        raise ValueError('unique model aliases must match all four native array groups')
    if purpose not in ('alignment_fit', 'evaluation'):
        raise ValueError('purpose must be alignment_fit or evaluation')
    first = np.asarray(means[order[0]])
    if first.ndim != 2 or min(first.shape) <= 0:
        raise ValueError('nonempty native mean matrices required')
    n, common = first.shape
    shared_ids = np.asarray(mean_ids[order[0]])
    if (shared_ids.dtype.kind != 'U' or shared_ids.shape != (n,)
            or np.any(shared_ids == '') or len(np.unique(shared_ids)) != n):
        raise ValueError('unique Unicode row IDs required before occurrence expansion')
    for model in order:
        info = models[model]
        for key in ('model_id', 'revision', 'adapter_id', 'tokenizer_id', 'tokenizer_revision'):
            if not isinstance(info.get(key), str) or not info[key]:
                raise ValueError('explicit model identity required: ' + key)
        for key in ('encoder_state_sha256', 'posterior_sha256', 'producer_sha256', 'tokenizer_state_sha256'):
            if not isinstance(info.get(key), str) or not re.fullmatch(r'[a-f0-9]{64}', info[key]):
                raise ValueError('explicit source checksum required: ' + key)
        mu, var = np.asarray(means[model]), np.asarray(variances[model])
        if (mu.ndim != 2 or mu.shape[0] != n or not 0 < mu.shape[1] <= common
                or var.shape != mu.shape or mu.dtype not in (np.dtype('float32'), np.dtype('float64'))
                or var.dtype != mu.dtype):
            raise ValueError('invalid native Gaussian or nonmaximal first reference: ' + model)
        for start in range(0, n, VALIDATION_ROWS):
            x, v = mu[start:start+VALIDATION_ROWS], var[start:start+VALIDATION_ROWS]
            if not np.isfinite(x).all() or not np.isfinite(v).all() or np.any(v < 0):
                raise ValueError('nonfinite native Gaussian or negative variance: ' + model)
            if np.max(np.abs(np.linalg.norm(x, axis=1) - 1)) > UNIT_TOLERANCE:
                raise ValueError('means must already be normalized after native pooling and L2')
        for values in (mean_ids, variance_ids):
            candidate = np.asarray(values[model])
            if candidate.dtype.kind != 'U' or not np.array_equal(candidate, shared_ids):
                raise ValueError('independent mean/variance row ID or order mismatch: ' + model)
    if purpose == 'alignment_fit':
        indices = np.asarray(occurrences)
        if (indices.ndim != 1 or not len(indices) or indices.dtype.kind not in 'iu'
                or np.any(indices < 0) or np.any(indices >= n)):
            raise ValueError('explicit fitting occurrence indices required; duplicates are preserved')
    elif occurrences is not None:
        raise ValueError('evaluation bundles must not declare fitting occurrences')
    return order


def _context(context, order, purpose):
    if not isinstance(context, dict):
        raise ValueError('explicit role/task/subset/split/source context required')
    for key in ('task', 'subset', 'split', 'dataset_revision'):
        if not isinstance(context.get(key), str) or not context[key]:
            raise ValueError('explicit benchmark context required: ' + key)
    roles = ('alignment',) if purpose == 'alignment_fit' else ('query', 'document', 'sentences')
    if context.get('role') not in roles:
        raise ValueError('role does not match native bundle purpose')
    if not isinstance(context.get('source_sha256'), str) or not re.fullmatch(r'[a-f0-9]{64}', context['source_sha256']):
        raise ValueError('input data source SHA256 required')
    encoding = context.get('encoding')
    if not isinstance(encoding, dict) or set(encoding) != set(order):
        raise ValueError('explicit per-model encoding context required')
    for record in encoding.values():
        if not isinstance(record, dict):
            raise ValueError('encoding context must be a mapping')
        for key in ('pooling', 'actual_dtype'):
            if not isinstance(record.get(key), str) or not record[key]:
                raise ValueError('encoding context requires ' + key)
        if (isinstance(record.get('max_length'), bool) or not isinstance(record.get('max_length'), int)
                or record['max_length'] <= 0):
            raise ValueError('encoding max_length must be a positive integer')
        if not isinstance(record.get('prompt_sha256'), str) or not re.fullmatch(r'[a-f0-9]{64}', record['prompt_sha256']):
            raise ValueError('encoding prompt SHA256 required')
    return context


def write_native_bundle(folder, means, variances, mean_ids, variance_ids, models, *,
                        purpose, context=None, occurrence_indices=None):
    """Export already-produced Stage1 arrays. This does not fit a posterior.

    ``models`` insertion order explicitly sets the maximal-dimension reference.
    State hashes include task adapters; producer metadata is the caller's
    responsibility. Mean and covariance must describe the same final output.
    """
    order = _validate(means, variances, mean_ids, variance_ids, models, purpose, occurrence_indices)
    context = _context(context, order, purpose)
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    arrays = {}
    for model in order:
        arrays[model] = {}
        for key, values in [('mean', means), ('variance', variances), ('mean_ids', mean_ids), ('variance_ids', variance_ids)]:
            path = folder / (model + '__' + key + '.npy')
            np.save(path, np.asarray(values[model]), allow_pickle=False)
            arrays[model][key] = dict(path=path.name, sha256=sha256(path))
    occurrence = None
    if occurrence_indices is not None:
        path = folder / 'occurrences.npy'
        np.save(path, np.asarray(occurrence_indices), allow_pickle=False)
        occurrence = dict(path=path.name, sha256=sha256(path))
    manifest = dict(schema=SCHEMA, state='complete', purpose=purpose, moment_stage=MOMENT_STAGE,
                    model_order=list(order), models=models, arrays=arrays, occurrences=occurrence,
                    unit_norm_tolerance=UNIT_TOLERANCE, context=context)
    path = folder / 'manifest.json'
    write_json(path, manifest)
    return path


def load_native_bundle(path, *, purpose=None):
    path = Path(path).resolve()
    before = sha256(path)
    manifest = read_json(path)
    if (manifest.get('schema') != SCHEMA or manifest.get('state') != 'complete'
            or manifest.get('moment_stage') != MOMENT_STAGE
            or manifest.get('unit_norm_tolerance') != UNIT_TOLERANCE):
        raise ValueError('complete same-stage native Gaussian manifest required')
    if purpose is not None and manifest['purpose'] != purpose:
        raise ValueError('input purpose must be ' + purpose)
    order = tuple(manifest['model_order'])
    if len(set(order)) != len(order) or set(order) != set(manifest['models']):
        raise ValueError('explicit model order differs from model identity records')
    groups = {name: {} for name in ('mean', 'variance', 'mean_ids', 'variance_ids')}
    for model in order:
        for key in groups:
            file = _checked_file(path.parent, manifest['arrays'][model][key])
            groups[key][model] = np.load(file, mmap_mode='r', allow_pickle=False)
    occurrence = manifest.get('occurrences')
    indices = None if occurrence is None else np.load(_checked_file(path.parent, occurrence), mmap_mode='r', allow_pickle=False)
    models = {m: manifest['models'][m] for m in order}
    context = _context(manifest.get('context'), order, manifest['purpose'])
    _validate(groups['mean'], groups['variance'], groups['mean_ids'], groups['variance_ids'],
              models, manifest['purpose'], indices)
    if sha256(path) != before:
        raise ValueError('native manifest changed during verification')
    return dict(manifest=manifest, manifest_path=path, manifest_sha256=before,
                means=groups['mean'], variances=groups['variance'], ids=groups['mean_ids'],
                occurrence_indices=indices, models=models, model_order=order, context=context)
