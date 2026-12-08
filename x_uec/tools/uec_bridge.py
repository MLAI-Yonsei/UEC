"""Published UEC coefficients and score for transported Gaussian embeddings.

Native means and diagonal variances must describe the SAME final, L2-normalized
embedding stage.  Maps are row-isometries.  The covariance after transport is
full, and every off-diagonal contribution is retained implicitly by the raw
moment core; no inverse or per-document common-dimension covariance is formed.

For each row, paper Eq. (4) gives alpha = softmax(-sum(native_variance) / T).
The linear Gaussian fusion is then divided by its deterministic mean norm:
mu' = f / ||f|| and Sigma' = Sigma / ||f||**2.  This is constant scaling of a
Gaussian, not nonlinear normalization of Gaussian samples.  Eq. (5)-(6) gives
score = dot_mean / sqrt(1 + pi * beta * dot_variance / 8).

Defaults T=1.8 and beta=.01 are fixed from the paper's experimental settings.
The legacy exp_mteb/run_uec.py inverse-coordinate-variance coefficients and
linear score denominator differ; this module does not claim to reproduce it.
Unit fused means are usable as classification features.  Such a classifier
uses uncertainty through alpha only; it does not apply the pairwise penalty.
The pairwise score is not asserted to be a positive-semidefinite kernel.
"""
from __future__ import annotations

import numpy as np

try:  # Support both PYTHONPATH=x_uec and import x_uec.tools.uec_bridge.
    from .. import covariance_ops as ops
except ImportError:
    import covariance_ops as ops


MODEL_ORDER = ops.MODEL_ORDER
DEFAULT_TEMPERATURE = 1.8
DEFAULT_BETA = .01
NORMALIZATION_STAGE = 'deterministic_fused_mean_norm_gaussian_scaling'
_MAP_KEYS = ('model_order', 'dimensions', 'common_dimension', 'map_checksum', 'dtype')


def _scalar(value, name, positive=False):
    try:
        valid = np.ndim(value) == 0 and not isinstance(value, (bool, np.bool_))
        number = float(value) if valid else float('nan')
    except (TypeError, ValueError, OverflowError):
        number = float('nan')
    if not np.isfinite(number) or (number <= 0 if positive else number < 0):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')
    return number


def _readonly(array):
    array.setflags(write=False)
    return array


def prepare_role(native_means, native_vars, ids_by_model, maps, *,
                 temperature=DEFAULT_TEMPERATURE, coefficient_policy='paper_trace',
                 model_order=MODEL_ORDER, native_unit_tolerance=None):
    """Prepare one role or one document chunk, without mutating inputs.

    All inputs use the same explicit float32/float64 dtype. ``ids_by_model``
    supplies the shared mean/variance row IDs and must agree across all models;
    the caller must check separate on-disk mean/variance IDs before calling.
    The returned ``fused_mean`` is unit length and suitable for classification.
    Returned arrays are read-only; treat the prepared mapping as immutable.

    Policies ``uniform`` and ``onehot_{qwen,harrier,gte}`` support controlled
    ablations. ``paper_trace`` is the adaptive default. Total variance, rather
    than average coordinate variance, implements the paper's trace objective
    for unequal native dimensions, including singular transported covariances.
    """
    temperature = _scalar(temperature, 'temperature', positive=True)
    # The raw-bundle boundary below validates each map once. Do not repeat
    # the cubic row-isometry check for every prepared document block.
    model_order = tuple(model_order)
    if (len(model_order) < 2 or len(set(model_order)) != len(model_order)
            or set(maps) != set(model_order)):
        raise ValueError('explicit model order must match all maps')
    policies = ('paper_trace', 'main_native_precision', 'uniform', *(f'onehot_{m}' for m in model_order))
    if coefficient_policy not in policies:
        raise ValueError('unknown coefficient_policy')
    if any(set(values) != set(model_order) for values in
           (native_means, native_vars, ids_by_model, maps)):
        raise ValueError('model keys must match the explicit model order')
    means = {m: np.asarray(native_means[m]) for m in model_order}
    variances = {m: np.asarray(native_vars[m]) for m in model_order}
    first = means[model_order[0]]
    if first.ndim != 2 or not len(first):
        raise ValueError('nonempty two-dimensional native means required')
    dtype, n = first.dtype, len(first)
    if dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('explicit float32/float64 inputs required')
    unit_tolerance = 1e-5 if dtype == np.float32 else 1e-8
    if native_unit_tolerance is not None:
        unit_tolerance = _scalar(native_unit_tolerance, 'native_unit_tolerance', positive=True)
        if unit_tolerance > 1e-5:
            raise ValueError('native unit tolerance cannot exceed the FP32 producer tolerance 1e-5')
    for model in model_order:
        mu, var = means[model], variances[model]
        if (mu.ndim != 2 or mu.shape[0] != n or var.shape != mu.shape or
                mu.dtype != dtype or var.dtype != dtype or
                not np.isfinite(mu).all() or not np.isfinite(var).all() or np.any(var < 0)):
            raise ValueError('invalid native mean/variance shape, dtype or value: ' + model)
        norm = np.linalg.norm(mu, axis=1)
        if np.any(np.abs(norm - 1) > unit_tolerance):
            raise ValueError('native means must already be L2-normalized: ' + model)
    ids = np.asarray(ids_by_model[model_order[0]])
    if ids.dtype.kind != 'U' or ids.shape != (n,) or len(np.unique(ids)) != n:
        raise ValueError('unique Unicode row IDs required')
    with np.errstate(over='ignore', invalid='ignore'):
        traces = np.column_stack([variances[m].sum(axis=1) for m in model_order])
    if not np.isfinite(traces).all():
        raise ValueError('nonfinite total native variance')
    if coefficient_policy in ('paper_trace', 'main_native_precision'):
        # Subtracting the minimum cost gives an exponent of zero in every row.
        # Overflow to -inf for other costs correctly represents zero mass.
        with np.errstate(over='ignore', under='ignore'):
            costs = (-traces if coefficient_policy == 'paper_trace' else
                     np.column_stack([(1 / (variances[m] + 1e-30)).sum(axis=1) for m in model_order]))
            if not np.isfinite(costs).all():
                raise ValueError('nonfinite native precision logits')
            mass = np.exp((costs - costs.max(axis=1, keepdims=True)) / temperature)
        alpha = mass / mass.sum(axis=1, keepdims=True)
    elif coefficient_policy == 'uniform':
        alpha = np.full((n, len(model_order)), 1 / len(model_order), dtype=dtype)
    else:
        alpha = np.zeros((n, len(model_order)), dtype=dtype)
        alpha[:, model_order.index(coefficient_policy.removeprefix('onehot_'))] = 1
    raw = ops.prepare_raw_bundle(means, variances, maps, alpha,
        ids_by_model, ids_by_model, ids, role='query', model_order=model_order)
    norms = np.linalg.norm(raw['fused_mean'], axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError('zero or nonfinite fused mean norm')
    raw['fused_mean'] /= norms[:, None]
    raw['weighted_native_variance'] /= norms[:, None] ** 2
    raw['projected_mean_squared'] /= norms[:, None] ** 2
    raw.update(role='prepared', moment_stage=NORMALIZATION_STAGE,
               fusion_norm=norms, alpha=alpha, native_trace=traces,
               coefficient_policy=coefficient_policy, temperature=temperature)
    for value in raw.values():
        if isinstance(value, np.ndarray):
            if value.dtype.kind == 'f' and not np.isfinite(value).all():
                raise ValueError('nonfinite prepared Gaussian')
            _readonly(value)
    return raw


def _compatible(query, document, overlap):
    for bundle in (query, document):
        if bundle.get('moment_stage') != NORMALIZATION_STAGE:
            raise ValueError('a normalized UEC bridge bundle is required')
    for key in _MAP_KEYS:
        if query[key] != document[key] or query[key] != overlap[key]:
            raise ValueError('incompatible ' + key)
    for key in ('coefficient_policy', 'temperature'):
        if query[key] != document[key]:
            raise ValueError('incompatible ' + key)


def prepare_query_cache(bundle, overlap):
    """Cache query WqB once, reusing shared native covariance overlap blocks.

    Cache this for a query block and score any number of separately prepared
    document chunks. Storage is query_count * sum(native_dimensions), with no
    per-document D-by-D covariance and no query-by-corpus matrix.
    """
    _compatible(bundle, bundle, overlap)
    w = bundle['weighted_native_variance']
    wb = np.zeros_like(w)
    spans, offset = {}, 0
    for model in bundle['model_order']:
        dim = bundle['dimensions'][model]
        spans[model] = slice(offset, offset + dim)
        offset += dim
    for model in bundle['model_order']:
        for other in bundle['model_order']:
            wb[:, spans[other]] += w[:, spans[model]] @ overlap['blocks'][model, other]
    return dict(weighted_overlap_variance=_readonly(wb), source_bundle=bundle,
                map_checksum=overlap['map_checksum'])


def _cache(bundle, overlap, query_cache):
    if query_cache is None:
        return prepare_query_cache(bundle, overlap)
    if (query_cache.get('source_bundle') is not bundle or
            query_cache.get('map_checksum') != overlap['map_checksum']):
        raise ValueError('query cache belongs to a different prepared query bundle/map')
    return query_cache


def _scores(mean, variance, beta, score_policy='paper_sqrt'):
    if not np.isfinite(mean).all() or not np.isfinite(variance).all() or np.any(variance < 0):
        raise ValueError('nonfinite mean or invalid dot variance')
    with np.errstate(over='ignore', invalid='ignore'):
        if score_policy == 'paper_sqrt':
            score = mean / np.sqrt(1 + (np.pi / 8 * beta) * variance)
        elif score_policy == 'main_linear':
            score = mean / (1 + beta * np.abs(variance) / np.pi)
        else:
            raise ValueError('unknown score_policy')
    if not np.isfinite(score).all():
        raise ValueError('nonfinite UEC score')
    return dict(score=score, dot_mean=mean, dot_variance=variance)


def score_block(query_bundle, doc_bundle, overlap, *, beta=DEFAULT_BETA,
                query_cache=None, memory_budget_bytes=ops.DEFAULT_BUDGET,
                score_policy='paper_sqrt'):
    """Return exact full-covariance scores/moments for one bounded Q-by-D block.

    The caller iterates query/document chunks and retains only the desired
    rankings. ``query_cache`` from ``prepare_query_cache`` avoids repeating WqB
    for every document chunk. The budget conservatively allows six pair arrays,
    including transient arithmetic; prepared inputs and shared B are separate.
    """
    beta = _scalar(beta, 'beta')
    _compatible(query_bundle, doc_bundle, overlap)
    q, d = query_bundle, doc_bundle
    nq, nd = len(q['row_ids']), len(d['row_ids'])
    if nq * nd * np.dtype(q['dtype']).itemsize * 6 > memory_budget_bytes:
        raise MemoryError('pair block exceeds budget; use smaller query/document chunks')
    cache = _cache(q, overlap, query_cache)
    mean = q['fused_mean'] @ d['fused_mean'].T
    variance = q['projected_mean_squared'] @ d['weighted_native_variance'].T
    variance += q['weighted_native_variance'] @ d['projected_mean_squared'].T
    variance += cache['weighted_overlap_variance'] @ d['weighted_native_variance'].T
    return _scores(mean, variance, beta, score_policy)


def score_pairs(bundle, left, right, overlap, *, beta=DEFAULT_BETA, chunk_size=128,
                score_policy='paper_sqrt'):
    """Score only requested STS pairs, retaining pair order and repeated indices.

    The endpoints use the same independent-Gaussian moment convention as
    query/document scoring, including when both indices refer to the same row.
    Work is bounded by ``chunk_size * sum(native_dimensions)`` plus shared B;
    no square pair-score matrix is created.
    """
    beta = _scalar(beta, 'beta')
    if not isinstance(chunk_size, (int, np.integer)) or chunk_size <= 0:
        raise ValueError('chunk_size must be a positive integer')
    _compatible(bundle, bundle, overlap)
    left, right = np.asarray(left), np.asarray(right)
    if (left.ndim != 1 or right.shape != left.shape or
            (len(left) and (left.dtype.kind not in 'iu' or right.dtype.kind not in 'iu')) or
            np.any(left < 0) or np.any(right < 0) or
            np.any(left >= len(bundle['row_ids'])) or np.any(right >= len(bundle['row_ids']))):
        raise ValueError('paired row indices must be matching valid integer vectors')
    result = {key: np.empty(len(left), dtype=bundle['dtype'])
              for key in ('score', 'dot_mean', 'dot_variance')}
    for start in range(0, len(left), chunk_size):
        li, ri = left[start:start + chunk_size], right[start:start + chunk_size]
        query = ops.slice_bundle(bundle, li)
        cache = prepare_query_cache(query, overlap)
        document = ops.slice_bundle(bundle, ri)
        dot = lambda a, b: np.einsum('ij,ij->i', a, b)
        mean = dot(query['fused_mean'], document['fused_mean'])
        variance = dot(query['projected_mean_squared'], document['weighted_native_variance'])
        variance += dot(query['weighted_native_variance'], document['projected_mean_squared'])
        variance += dot(cache['weighted_overlap_variance'], document['weighted_native_variance'])
        for key, values in _scores(mean, variance, beta, score_policy).items():
            result[key][start:start + len(li)] = values
    return result
