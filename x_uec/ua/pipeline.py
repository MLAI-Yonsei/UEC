"""Fit/load Notion maps, then reuse the exact Gaussian moment/scoring core."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import covariance_ops as ops
from ..tools import uec_bridge as bridge
from .artifacts import (UNIT_TOLERANCE, _checked_file, load_native_bundle,
                        read_json, sha256, write_json, write_native_bundle)


PROFILES = {
    'main': dict(temperature=10., beta=0., coefficient_policy='main_native_precision', score_policy='main_linear'),
    'paper': dict(temperature=1.8, beta=.01, coefficient_policy='paper_trace', score_policy='paper_sqrt'),
}

SOLVER_DEFAULTS = {
    'mean_gpa': dict(max_sweeps=100, relative_improvement_tolerance=1e-7, patience=5),
    'uncertainty': dict(max_steps=2000, microbatch_size=256, relative_improvement_tolerance=1e-7,
                        tangent_gradient_norm_tolerance=1e-6, patience=5, eta_init=1.,
                        max_backtracks=20, armijo_c=1e-4, backtrack_shrink=.5),
}


def _solver(settings):
    settings = {} if settings is None else settings
    if not isinstance(settings, dict) or set(settings) - set(SOLVER_DEFAULTS):
        raise ValueError('solver must contain only mean_gpa and uncertainty sections')
    result = {}
    for section, defaults in SOLVER_DEFAULTS.items():
        overrides = settings.get(section, {})
        if not isinstance(overrides, dict) or set(overrides) - set(defaults):
            raise ValueError('unknown solver setting in ' + section + '; UA has no beta')
        result[section] = dict(defaults, **overrides)
    return result


def _profile(name, temperature=None, beta=None):
    if name not in PROFILES:
        raise ValueError('profile must be main or paper')
    result = dict(PROFILES[name])
    if temperature is not None:
        result['temperature'] = bridge._scalar(temperature, 'temperature', positive=True)
    if beta is not None:
        result['beta'] = bridge._scalar(beta, 'beta')
    return result


def _producer_hashes():
    from . import alignment
    return {name: sha256(path) for name, path in {
        'ua/alignment.py': alignment.__file__, 'ua/pipeline.py': __file__,
        'ua/artifacts.py': Path(__file__).with_name('artifacts.py'),
        'covariance_ops.py': ops.__file__, 'tools/uec_bridge.py': bridge.__file__,
    }.items()}


def load_alignment(folder):
    folder = Path(folder).resolve()
    manifest_path = folder / 'manifest.json'
    manifest_digest = sha256(manifest_path)
    manifest = read_json(manifest_path)
    if manifest.get('schema') != 'notion_ua_alignment_v1' or manifest.get('state') != 'complete':
        raise ValueError('accepted Notion UA alignment required')
    if manifest['producer_sha256'] != _producer_hashes():
        raise ValueError('alignment producer source changed; use the producing code revision')
    order = tuple(manifest['model_order'])
    maps = {model: np.load(_checked_file(folder, manifest['maps'][model]), mmap_mode='r', allow_pickle=False)
            for model in order}
    if ops.map_metadata(maps, order)['map_checksum'] != manifest['map_checksum']:
        raise ValueError('map checksum differs from the accepted alignment')
    for name in ('gpa', 'ua'):
        if manifest[name + '_termination'].get('converged') is not True:
            raise ValueError('nonconverged alignment cannot be accepted')
        _checked_file(folder, manifest[name + '_log'])
    initial = {m: np.load(_checked_file(folder, manifest['initial_maps'][m]), mmap_mode='r', allow_pickle=False)
               for m in order}
    ops.map_metadata(initial, order)
    if sha256(manifest_path) != manifest_digest:
        raise ValueError('alignment manifest changed during verification')
    return dict(manifest=manifest, manifest_sha256=manifest_digest, maps=maps, model_order=order, folder=folder)


def fit_alignment(input_manifest, output, *, solver=None, device='cpu'):
    """Fit only on a declared alignment_fit bundle, never on evaluation data.

    The portable producer is responsible for genuine fitting-data selection.
    Occurrences restore original frequency; there is no train/eval resampling.
    Nonconvergence saves its real logs but creates no accepted manifest.
    """
    from .alignment import gpa_fit, ua_fit
    data = load_native_bundle(input_manifest, purpose='alignment_fit')
    output = Path(output).resolve()
    solver = _solver(solver)
    if (output / 'manifest.json').exists():
        accepted = load_alignment(output)
        if (accepted['manifest']['input_manifest_sha256'] != data['manifest_sha256']
                or accepted['manifest']['solver'] != solver):
            raise ValueError('existing alignment belongs to different inputs or solver')
        return accepted
    output.mkdir(parents=True, exist_ok=False)
    order, indices = data['model_order'], data['occurrence_indices']
    means = [data['means'][m][indices] for m in order]
    variances = [data['variances'][m][indices] for m in order]
    source_hashes = _producer_hashes()
    gpa, gpa_log = gpa_fit(means, 0, solver, device=device)
    write_json(output / 'gpa_log.json', gpa_log)
    if not gpa_log[-1]['converged']:
        write_json(output / 'status.json', dict(state='failed', stage='GPA', reason=gpa_log[-1]['termination_reason']))
        raise RuntimeError('GPA did not converge; no accepted UA maps were created')
    maps, ua_log = ua_fit(means, variances, gpa, 0, solver, device=device)
    write_json(output / 'ua_log.json', ua_log)
    if not ua_log[-1]['converged']:
        write_json(output / 'status.json', dict(state='failed', stage='UA', reason=ua_log[-1]['termination_reason']))
        raise RuntimeError('UA did not converge; no accepted maps were created')
    # Recheck the producer and every native input after fitting before accepting.
    checked = load_native_bundle(input_manifest, purpose='alignment_fit')
    if checked['manifest_sha256'] != data['manifest_sha256'] or source_hashes != _producer_hashes():
        raise ValueError('alignment inputs/source changed while fitting')
    files, initial_files = {}, {}
    (output / 'ua').mkdir()
    (output / 'gpa').mkdir()
    for model, value, initial in zip(order, maps, gpa, strict=True):
        path = output / 'ua' / (model + '.npy')
        initial_path = output / 'gpa' / (model + '.npy')
        np.save(path, value.cpu().numpy(), allow_pickle=False)
        np.save(initial_path, initial.cpu().numpy(), allow_pickle=False)
        files[model] = dict(path=str(path.relative_to(output)), sha256=sha256(path))
        initial_files[model] = dict(path=str(initial_path.relative_to(output)), sha256=sha256(initial_path))
    meta = ops.map_metadata({m: r.cpu().numpy() for m, r in zip(order, maps)}, order)
    manifest = dict(schema='notion_ua_alignment_v1', state='complete', model_order=list(order),
                    models=data['models'], fit_context=data['context'], input_manifest_sha256=data['manifest_sha256'],
                    fit_occurrences=len(indices), reference_model=order[0], solver=solver,
                    objective='(2/M) sum_i sum_m<n [1-t/sqrt(1+pi*v/8)]', objective_has_beta=False,
                    producer_sha256=source_hashes, maps=files, initial_maps=initial_files,
                    gpa_log=dict(path='gpa_log.json', sha256=sha256(output/'gpa_log.json')),
                    ua_log=dict(path='ua_log.json', sha256=sha256(output/'ua_log.json')),
                    gpa_termination=gpa_log[-1], ua_termination=ua_log[-1],
                    map_checksum=meta['map_checksum'], fitting_seed='none; deterministic initialization, fixed reference')
    for record in [*files.values(), *initial_files.values(), manifest['gpa_log'], manifest['ua_log']]:
        _checked_file(output, record)
    write_json(output / 'status.json', dict(state='complete'))
    write_json(output / 'manifest.json', manifest)
    return load_alignment(output)


def _validate_identity(data, alignment):
    if data['model_order'] != alignment['model_order'] or data['models'] != alignment['manifest']['models']:
        raise ValueError('model/adapter/posterior identity differs from the fitted alignment')
    for model in data['model_order']:
        original = alignment['manifest']['fit_context']['encoding'][model]
        current = data['context']['encoding'][model]
        if any(original[key] != current[key] for key in ('pooling', 'actual_dtype')):
            raise ValueError('native pooling/dtype differs from the fitting Gaussian producer')


def prepare_bundle(data, alignment, *, rows=None, profile='main', temperature=None):
    """Prepare one bounded role chunk for fusion or scoring; no encoder calls."""
    _validate_identity(data, alignment)
    policy = _profile(profile, temperature)
    rows = slice(None) if rows is None else rows
    order = data['model_order']
    means = {m: np.asarray(data['means'][m][rows], dtype=np.float64) for m in order}
    variances = {m: np.asarray(data['variances'][m][rows], dtype=np.float64) for m in order}
    ids = {m: np.asarray(data['ids'][m][rows]) for m in order}
    return bridge.prepare_role(means, variances, ids, alignment['maps'], model_order=order,
                               coefficient_policy=policy['coefficient_policy'], temperature=policy['temperature'],
                               native_unit_tolerance=UNIT_TOLERANCE)


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(name + ' must be a positive integer')
    return int(value)


def iter_score_blocks(query, document, alignment, *, profile='main', temperature=None,
                      beta=None, query_block=8, document_block=128,
                      memory_budget_bytes=ops.DEFAULT_BUDGET):
    """Visit every query/document pair with bounded pair and covariance storage.

    Native benchmark evaluators consume the yielded scores/rankings. This
    generator does not average languages, change splits or compute metrics.
    """
    query_block = _positive_integer(query_block, 'query_block')
    document_block = _positive_integer(document_block, 'document_block')
    policy = _profile(profile, temperature, beta)
    if (query['manifest']['purpose'] != 'evaluation' or document['manifest']['purpose'] != 'evaluation'
            or query['context']['role'] != 'query' or document['context']['role'] != 'document'):
        raise ValueError('retrieval requires explicit evaluation query and document roles')
    for key in ('task', 'subset', 'split', 'dataset_revision'):
        if query['context'][key] != document['context'][key]:
            raise ValueError('query/document benchmark context differs: ' + key)
    _validate_identity(query, alignment)
    _validate_identity(document, alignment)
    order = alignment['model_order']
    overlap = ops.build_overlap_blocks(alignment['maps'], order)
    for qi in range(0, len(query['means'][order[0]]), query_block):
        qs = slice(qi, qi + query_block)
        q = prepare_bundle(query, alignment, rows=qs, profile=profile, temperature=temperature)
        cache = bridge.prepare_query_cache(q, overlap)
        for di in range(0, len(document['means'][order[0]]), document_block):
            ds = slice(di, di + document_block)
            d = prepare_bundle(document, alignment, rows=ds, profile=profile, temperature=temperature)
            yield qs, ds, bridge.score_block(q, d, overlap, query_cache=cache,
                                             beta=policy['beta'], score_policy=policy['score_policy'],
                                             memory_budget_bytes=memory_budget_bytes)


def score_native_pairs(input_manifest, alignment_folder, left, right, *, profile='main',
                       temperature=None, beta=None, chunk_size=128):
    """Score requested STS pairs in their original order, including repeats."""
    data = load_native_bundle(input_manifest, purpose='evaluation')
    if data['context']['role'] != 'sentences':
        raise ValueError('paired scoring requires an evaluation sentences role')
    accepted = load_alignment(alignment_folder)
    _validate_identity(data, accepted)
    left, right = np.asarray(left), np.asarray(right)
    n = len(data['means'][data['model_order'][0]])
    if (left.ndim != 1 or right.shape != left.shape or
            (len(left) and (left.dtype.kind not in 'iu' or right.dtype.kind not in 'iu'))
            or np.any(left < 0) or np.any(right < 0) or np.any(left >= n) or np.any(right >= n)):
        raise ValueError('valid matching integer pair indices required')
    chunk_size = _positive_integer(chunk_size, 'chunk_size')
    policy = _profile(profile, temperature, beta)
    overlap = ops.build_overlap_blocks(accepted['maps'], accepted['model_order'])
    result = {k: np.empty(len(left), dtype=np.float64) for k in ('score', 'dot_mean', 'dot_variance')}
    for start in range(0, len(left), chunk_size):
        li, ri = left[start:start+chunk_size], right[start:start+chunk_size]
        unique, inverse = np.unique(np.concatenate([li, ri]), return_inverse=True)
        prepared = prepare_bundle(data, accepted, rows=unique, profile=profile, temperature=temperature)
        values = bridge.score_pairs(prepared, inverse[:len(li)], inverse[len(li):], overlap,
                                     beta=policy['beta'], score_policy=policy['score_policy'], chunk_size=chunk_size)
        for key in result:
            result[key][start:start+len(li)] = values[key]
    return result
