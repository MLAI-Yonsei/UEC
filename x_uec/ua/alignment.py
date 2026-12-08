"""Notion UEC-score row-isometric alignment, adapted from the verified UA source.

UA_ALIGN minimizes the UEC-score objective from the supplied Notion. It is distinct
from covariance-root CAIA. Fitting uses fixed native outputs and float64 Torch;
retrieval retains every rotated covariance term without storing N x d x d
matrices. No fitting or retrieval function samples candidate documents.
"""
from itertools import combinations
import math
from numbers import Integral

import numpy as np
import torch


_DTYPE = torch.float64
_UEC_FACTOR = math.pi / 8


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(name + ' must be an integer >= ' + str(minimum))
    return int(value)


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError(name + ' must be a finite number')
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(name + ' must be a finite number') from None
    if not math.isfinite(number):
        raise ValueError(name + ' must be a finite number')
    return number


def pair_moments(mu_m, var_m, R_m, mu_n, var_n, R_n):
    """Return differentiable (mean, variance) for matching input rows.

    Means/variances have shapes (N, d_m)/(N, d_n); row-isometries have
    shapes (d_m, d)/(d_n, d). Neither maps nor their cross-product detach.
    Inputs are Torch tensors and their dtype/device are preserved.
    """
    return _moments_with_transform(mu_m, var_m, mu_n, var_n, R_m @ R_n.T)


def _moments_with_transform(mu_m, var_m, mu_n, var_n, transform):
    left_in_right = mu_m @ transform
    right_in_left = mu_n @ transform.T
    t = (left_in_right * mu_n).sum(dim=1)
    v = (var_n * left_in_right.square()).sum(dim=1)
    v = v + (var_m * right_in_left.square()).sum(dim=1)
    v = v + ((var_m @ transform.square()) * var_n).sum(dim=1)
    return t, v


def alignment_objective(means, variances, maps):
    """Return (raw Notion loss, pair-and-sample mean loss), as tensors.

    This low-level differentiable function preserves the caller's computation
    graph. Solvers below separately freeze means/variances and use float64.
    """
    if len(means) < 2 or len(means) != len(variances) or len(means) != len(maps):
        raise ValueError('alignment requires at least two matching model lists')
    if len(means[0]) == 0:
        raise ValueError('alignment requires at least one input row')
    terms = []
    for m, n in combinations(range(len(means)), 2):
        t, v = pair_moments(means[m], variances[m], maps[m], means[n], variances[n], maps[n])
        terms.append((1 - t / torch.sqrt(1 + _UEC_FACTOR * v)).sum())
    raw = (2 / len(means)) * torch.stack(terms).sum()
    return raw, raw / (len(means[0]) * (len(means) - 1))


def _settings(config, section):
    config = config or {}
    alignment = config.get('alignment', config)
    return alignment.get(section, alignment)


def _tensor(value, device):
    is_complex = value.is_complex() if isinstance(value, torch.Tensor) else np.iscomplexobj(value)
    if is_complex:
        raise ValueError('Gaussian means, variances, and maps must be real')
    return torch.as_tensor(value, dtype=_DTYPE, device=device).detach().clone()


def _prepare_means(means, reference, device):
    means = [_tensor(x, device) for x in means]
    if len(means) < 2:
        raise ValueError('alignment requires at least two models')
    if not 0 <= reference < len(means):
        raise ValueError('reference model index is out of range')
    if any(x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0 for x in means):
        raise ValueError('native means must be nonempty N x native_dim matrices')
    if len({x.shape[0] for x in means}) != 1:
        raise ValueError('native means must have the same input row count')
    if any(not torch.isfinite(x).all().item() for x in means):
        raise ValueError('native means must be finite')
    if any(torch.max(torch.abs(torch.linalg.vector_norm(x, dim=1) - 1)).item() > 1e-5 for x in means):
        raise ValueError('native means must be unit normalized after pooling and L2')
    common_dim = max(x.shape[1] for x in means)
    if means[reference].shape[1] != common_dim:
        raise ValueError('reference model must have maximal native dimension')
    return means, common_dim


def _prepare_variances(means, variances, device):
    if len(means) != len(variances):
        raise ValueError('means and variances must have the same model count')
    variances = [_tensor(x, device) for x in variances]
    if any(v.shape != x.shape for v, x in zip(variances, means)):
        raise ValueError('native variance shapes must match native means')
    if any(not torch.isfinite(v).all().item() or (v < 0).any().item() for v in variances):
        raise ValueError('native variances must be finite and nonnegative')
    return variances


def _isometry_error(mapping):
    identity = torch.eye(mapping.shape[0], dtype=mapping.dtype, device=mapping.device)
    return float(torch.linalg.matrix_norm(mapping @ mapping.T - identity) / max(1, math.sqrt(len(mapping))))


def _prepare_maps(means, maps, common_dim, reference, device):
    if len(means) != len(maps):
        raise ValueError('maps and means must have the same model count')
    maps = [_tensor(r, device) for r in maps]
    if any(r.shape != (x.shape[1], common_dim) for x, r in zip(means, maps)):
        raise ValueError('map shapes must be native_dim x max_native_dim')
    if any(not torch.isfinite(r).all().item() or _isometry_error(r) >= 1e-6 for r in maps):
        raise ValueError('maps must be finite row-isometries')
    identity = torch.eye(common_dim, dtype=_DTYPE, device=device)
    if not torch.allclose(maps[reference], identity, atol=1e-12, rtol=1e-12):
        raise ValueError('the reference map must be the fixed identity')
    return maps


def _polar_rows(matrix):
    left, _, right = torch.linalg.svd(matrix, full_matrices=False)
    return left @ right


def _gpa_loss(means, maps):
    aligned = [x @ r for x, r in zip(means, maps)]
    centroid = torch.stack(aligned).mean(dim=0)
    return float(sum((x - centroid).square().sum() for x in aligned))


def gpa_fit(means, reference, config=None, *, device='cpu'):
    """Cyclic generalized Procrustes with one maximal-dimension identity fixed.

    ``config`` accepts the full experiment config, ``alignment``, ``mean_gpa``,
    or a direct solver dictionary. Returns detached float64 maps and per-sweep
    JSON-safe logs, including an initial log and final termination status.
    """
    means, common_dim = _prepare_means(means, reference, device)
    settings = _settings(config, 'mean_gpa')
    max_sweeps = _integer(settings.get('max_sweeps', 100), 'max_sweeps')
    tolerance = _finite(settings.get('relative_improvement_tolerance', 1e-7), 'relative_improvement_tolerance')
    patience = _integer(settings.get('patience', 5), 'patience', 1)
    if max_sweeps < 0 or tolerance < 0 or patience < 1:
        raise ValueError('invalid GPA iteration, tolerance, or patience setting')
    maps = [torch.eye(common_dim, dtype=_DTYPE, device=device)[:x.shape[1]].clone() for x in means]
    loss = _gpa_loss(means, maps)
    denominator = len(means[0]) * (len(means) - 1)
    logs = [dict(alignment_id='GPA', iteration=0, raw_loss=loss, normalized_loss=loss / denominator,
                 converged=False, termination_reason=None)]
    stagnant = 0
    for sweep in range(1, max_sweeps + 1):
        previous = loss
        for m in range(len(means)):
            if m == reference:
                continue
            other_sum = sum(x @ r for n, (x, r) in enumerate(zip(means, maps)) if n != m)
            maps[m] = _polar_rows(means[m].T @ other_sum)
        loss = _gpa_loss(means, maps)
        if loss > previous + 1e-10 * max(1., abs(previous)):
            raise RuntimeError('GPA objective increased beyond floating-point roundoff')
        relative = max(0., previous - loss) / max(abs(previous), torch.finfo(_DTYPE).eps)
        stagnant = stagnant + 1 if relative < tolerance else 0
        logs.append(dict(alignment_id='GPA', iteration=sweep, raw_loss=loss,
                         normalized_loss=loss / denominator, relative_improvement=relative,
                         isometry_relative_error=max(_isometry_error(r) for r in maps),
                         converged=False, termination_reason=None))
        if stagnant >= patience:
            logs[-1].update(converged=True, termination_reason='relative_improvement')
            break
    if logs[-1]['termination_reason'] is None:
        logs[-1]['termination_reason'] = 'max_sweeps'
    return [r.detach() for r in maps], logs


def _microbatch_size(config, settings, samples):
    config = config or {}
    size = settings.get('microbatch_size', settings.get('compute_microbatch_size',
             config.get('runtime', {}).get('compute_microbatch_size', min(256, samples))))
    return _integer(size, 'alignment microbatch size', 1)


def _loss_stats(means, variances, maps, microbatch):
    samples, models = len(means[0]), len(means)
    count = samples * models * (models - 1) // 2
    loss_sum = t_sum = v_sum = score_sum = factor_sum = negative_count = 0.
    with torch.no_grad():
        current_transforms = [(m, n, maps[m] @ maps[n].T) for m, n in combinations(range(models), 2)]
        for start in range(0, samples, microbatch):
            stop = start + microbatch
            for m, n, transform in current_transforms:
                t, v = _moments_with_transform(means[m][start:stop], variances[m][start:stop],
                                              means[n][start:stop], variances[n][start:stop], transform)
                factor = torch.rsqrt(1 + _UEC_FACTOR * v)
                score = t * factor
                loss_sum += float((1 - score).sum())
                t_sum += float(t.sum())
                v_sum += float(v.sum())
                score_sum += float(score.sum())
                factor_sum += float(factor.sum())
                negative_count += int((t < 0).sum())
    result = dict(raw_loss=2 * loss_sum / models, normalized_loss=loss_sum / count,
                  negative_t_fraction=negative_count / count, mean_t=t_sum / count,
                  mean_v=v_sum / count, mean_score=score_sum / count,
                  mean_score_attenuation=(t_sum - score_sum) / count,
                  mean_attenuation_factor=factor_sum / count)
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError('nonfinite alignment objective or diagnostics')
    return result


def _full_map_gradient(means, variances, variables, microbatch):
    """Exact full-data Euclidean gradients, with one map-chain backward.

    ``variables`` are this step's fresh leaf maps (the reference has
    requires_grad=False). Each microbatch differentiates only as far as the
    CURRENT LIVE T_mn = R_m R_n.T tensors. The chain rule then applies the sum
    of those dL/dT tensors jointly, once, to form the map gradients. No
    transform is detached or retained across optimizer steps.
    """
    denominator = len(means[0]) * len(means) * (len(means) - 1) / 2
    current_transforms = [(m, n, variables[m] @ variables[n].T)
                          for m, n in combinations(range(len(means)), 2)]
    transforms = tuple(transform for _, _, transform in current_transforms)
    accumulated_gradients = [torch.zeros_like(transform) for transform in transforms]
    for start in range(0, len(means[0]), microbatch):
        stop = start + microbatch
        # Use the global sample/pair denominator even for the tail. Gradients
        # stop at T here, so its large map-chain matmuls are not repeated.
        terms = []
        for m, n, transform in current_transforms:
            t, v = _moments_with_transform(means[m][start:stop], variances[m][start:stop],
                                          means[n][start:stop], variances[n][start:stop], transform)
            terms.append((1 - t / torch.sqrt(1 + _UEC_FACTOR * v)).sum() / denominator)
        gradients = torch.autograd.grad(torch.stack(terms).sum(), transforms, retain_graph=True)
        for accumulated, gradient in zip(accumulated_gradients, gradients):
            accumulated.add_(gradient)
    torch.autograd.backward(transforms, accumulated_gradients)
    return [variable.grad.detach() if variable.requires_grad else torch.zeros_like(variable) for variable in variables]


def _full_tangent_gradient(means, variances, maps, reference, microbatch):
    variables = [r.detach().clone().requires_grad_(m != reference) for m, r in enumerate(maps)]
    gradients = _full_map_gradient(means, variances, variables, microbatch)
    tangent = []
    for m, (r, grad) in enumerate(zip(maps, gradients)):
        if m == reference:
            tangent.append(torch.zeros_like(r))
            continue
        product = grad @ r.T
        tangent.append(grad - ((product + product.T) / 2) @ r)
    squared_norm = float(sum(g.square().sum() for g in tangent))
    if not math.isfinite(squared_norm):
        raise ValueError('nonfinite alignment tangent gradient')
    return tangent, squared_norm


def ua_fit(means, variances, maps, reference, config=None, validation=None, *, device='cpu'):
    """Fit UA_ALIGN with full-gradient row-Stiefel Armijo polar retractions.

    ``validation`` is an optional ``(means, variances)`` pair and only supplies
    diagnostic losses. It never selects a step or stopping iteration. Initial
    maps must use the maximal-dimension identity reference returned by GPA.
    A line-search failure returns unchanged maps for that step and explicitly
    reports ``converged=False, termination_reason='line_search_failed'``.
    """
    means, common_dim = _prepare_means(means, reference, device)
    variances = _prepare_variances(means, variances, device)
    maps = _prepare_maps(means, maps, common_dim, reference, device)
    initial = [r.clone() for r in maps]
    settings = _settings(config, 'uncertainty')
    microbatch = _microbatch_size(config, settings, len(means[0]))
    max_steps = _integer(settings.get('max_steps', 2000), 'max_steps')
    max_backtracks = _integer(settings.get('max_backtracks', 20), 'max_backtracks')
    eta = _finite(settings.get('eta_init', 1.), 'eta_init')
    armijo = _finite(settings.get('armijo_c', 1e-4), 'armijo_c')
    shrink = _finite(settings.get('backtrack_shrink', .5), 'backtrack_shrink')
    tolerance = _finite(settings.get('relative_improvement_tolerance', 1e-7), 'relative_improvement_tolerance')
    gradient_tolerance = _finite(settings.get('tangent_gradient_norm_tolerance', 1e-6), 'tangent_gradient_norm_tolerance')
    patience = _integer(settings.get('patience', 5), 'patience', 1)
    if (max_steps < 0 or max_backtracks < 0 or eta <= 0 or not math.isfinite(eta)
            or not 0 < armijo < 1 or not 0 < shrink < 1 or tolerance < 0
            or gradient_tolerance < 0 or patience < 1):
        raise ValueError('invalid UA_ALIGN solver setting')
    validation_data = None
    if validation is not None:
        val_means, val_dim = _prepare_means(validation[0], reference, device)
        if val_dim != common_dim or any(a.shape[1] != b.shape[1] for a, b in zip(means, val_means)) or len(means) != len(val_means):
            raise ValueError('validation model dimensions must match align_train')
        validation_data = (val_means, _prepare_variances(val_means, validation[1], device))

    def record(iteration, current_maps, **fields):
        row = dict(alignment_id='UA_ALIGN', iteration=iteration,
                   **_loss_stats(means, variances, current_maps, microbatch),
                   map_change_from_gpa=[float(torch.linalg.matrix_norm(r - start)) for r, start in zip(current_maps, initial)],
                   isometry_relative_error=max(_isometry_error(r) for r in current_maps),
                   converged=False, termination_reason=None)
        if validation_data is not None:
            val = _loss_stats(*validation_data, current_maps, microbatch)
            row.update(validation_raw_loss=val['raw_loss'], validation_normalized_loss=val['normalized_loss'])
        row.update(fields)
        return row

    logs = [record(0, maps)]
    stagnant = 0
    for step in range(1, max_steps + 1):
        tangent, squared_norm = _full_tangent_gradient(means, variances, maps, reference, microbatch)
        norm = math.sqrt(squared_norm)
        logs[-1]['tangent_gradient_norm'] = norm
        if norm <= gradient_tolerance:
            logs[-1].update(converged=True, termination_reason='tangent_gradient_norm')
            break
        old_loss = logs[-1]['normalized_loss']
        accepted = False
        trial_eta = eta
        for backtracks in range(max_backtracks + 1):
            candidate = [r if m == reference else _polar_rows(r - trial_eta * g)
                         for m, (r, g) in enumerate(zip(maps, tangent))]
            new_loss = _loss_stats(means, variances, candidate, microbatch)['normalized_loss']
            if new_loss <= old_loss - armijo * trial_eta * squared_norm:
                accepted = True
                break
            if backtracks < max_backtracks:
                trial_eta *= shrink
        if not accepted:
            logs.append(record(step, maps, accepted=False, eta=trial_eta, backtracks=backtracks,
                               tangent_gradient_norm=norm, termination_reason='line_search_failed'))
            break
        relative = max(0., old_loss - new_loss) / max(abs(old_loss), torch.finfo(_DTYPE).eps)
        maps = candidate
        logs.append(record(step, maps, accepted=True, eta=trial_eta, backtracks=backtracks,
                           relative_improvement=relative))
        stagnant = stagnant + 1 if relative < tolerance else 0
        if stagnant >= patience:
            logs[-1].update(converged=True, termination_reason='relative_improvement')
            break
        eta = min(1., 2 * trial_eta)
    if logs[-1]['termination_reason'] is None:
        logs[-1]['termination_reason'] = 'max_steps'
    # Report the final map's gradient, including when iteration budget is zero.
    if 'tangent_gradient_norm' not in logs[-1]:
        _, squared_norm = _full_tangent_gradient(means, variances, maps, reference, microbatch)
        logs[-1]['tangent_gradient_norm'] = math.sqrt(squared_norm)
    return [r.detach() for r in maps], logs
