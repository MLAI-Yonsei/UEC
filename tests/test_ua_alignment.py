import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


SOURCE = Path(__file__).resolve().parents[1] / 'x_uec/ua/alignment.py'


def implementation():
    assert SOURCE.exists(), 'Notion UA implementation is missing'
    spec = importlib.util.spec_from_file_location('notion_ua_test', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs():
    rng = np.random.default_rng(314)
    means = [torch.tensor(rng.normal(size=(12, d)), dtype=torch.float64) for d in (4, 3, 2)]
    means = [m / m.norm(dim=1, keepdim=True) for m in means]
    variances = [torch.tensor(rng.uniform(.1, 2, size=m.shape)) for m in means]
    maps = [torch.eye(4, dtype=torch.float64)] + [torch.linalg.qr(torch.randn(4, d, dtype=torch.float64), mode='reduced').Q.T for d in (3, 2)]
    return means, variances, maps


def test_pair_moments_and_objective_use_literal_transported_full_covariance():
    module = implementation()
    means, variances, maps = inputs()
    t, v = module.pair_moments(means[0], variances[0], maps[0], means[1], variances[1], maps[1])
    dense = []
    for i in range(12):
        a, b = means[0][i] @ maps[0], means[1][i] @ maps[1]
        c = maps[0].T @ torch.diag(variances[0][i]) @ maps[0]
        d = maps[1].T @ torch.diag(variances[1][i]) @ maps[1]
        dense.append(a @ d @ a + b @ c @ b + torch.trace(c @ d))
    torch.testing.assert_close(v, torch.stack(dense))
    raw, normalized = module.alignment_objective(means[:2], variances[:2], maps[:2])
    torch.testing.assert_close(raw, (1 - t / torch.sqrt(1 + torch.pi*v/8)).sum())
    torch.testing.assert_close(normalized, raw/12)


def test_ua_map_gradient_matches_finite_differences_and_does_not_detach():
    module = implementation()
    means, variances, maps = inputs()
    moving = maps[1].clone().requires_grad_()
    objective = lambda r: module.alignment_objective(means[:2], variances[:2], [maps[0], r])[1]
    assert torch.autograd.gradcheck(objective, (moving,), atol=1e-5, rtol=1e-4)


def test_solver_preserves_inputs_reference_and_row_isometry_and_decreases_loss():
    module = implementation()
    means, variances, _ = inputs()
    old_means = [m.clone() for m in means]
    old_vars = [v.clone() for v in variances]
    gpa, _ = module.gpa_fit(means, 0)
    maps, logs = module.ua_fit(means, variances, gpa, 0, {'max_steps': 8, 'microbatch_size': 5})
    assert logs[-1]['normalized_loss'] <= logs[0]['normalized_loss']
    assert logs[-1]['termination_reason'] in ('max_steps', 'relative_improvement', 'tangent_gradient_norm')
    torch.testing.assert_close(maps[0], torch.eye(4, dtype=torch.float64), rtol=0, atol=0)
    for r in maps:
        torch.testing.assert_close(r @ r.T, torch.eye(len(r), dtype=torch.float64), atol=1e-12, rtol=1e-12)
    for now, old in zip(means + variances, old_means + old_vars):
        torch.testing.assert_close(now, old, rtol=0, atol=0)


def test_microbatch_gradient_is_same_full_objective_including_tail():
    module = implementation()
    means, variances, _ = inputs()
    gpa, _ = module.gpa_fit(means, 0)
    a, alog = module.ua_fit(means, variances, gpa, 0, {'max_steps': 1, 'microbatch_size': 12})
    b, blog = module.ua_fit(means, variances, gpa, 0, {'max_steps': 1, 'microbatch_size': 5})
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)
    assert abs(alog[-1]['normalized_loss']-blog[-1]['normalized_loss']) < 1e-14


def test_unrun_solver_does_not_claim_convergence():
    module = implementation()
    means, variances, maps = inputs()
    _, logs = module.ua_fit(means, variances, maps, 0, {'max_steps': 0})
    assert logs[-1]['converged'] is False
    assert logs[-1]['termination_reason'] == 'max_steps'


@pytest.mark.parametrize('bad', [{'relative_improvement_tolerance': float('nan')},
                               {'tangent_gradient_norm_tolerance': float('inf')},
                               {'max_steps': 1.5}])
def test_solver_rejects_nonfinite_or_fractional_settings(bad):
    module = implementation()
    means, variances, maps = inputs()
    with pytest.raises(ValueError):
        module.ua_fit(means, variances, maps, 0, bad)


def test_solver_rejects_means_from_an_unnormalized_stage():
    module = implementation()
    means, _, _ = inputs()
    means[0] = 2 * means[0]
    with pytest.raises(ValueError, match='unit|normal'):
        module.gpa_fit(means, 0)


def test_zero_covariance_reduces_to_mean_gpa_without_a_variance_floor():
    module = implementation()
    means, _, maps = inputs()
    variances = [torch.zeros_like(m) for m in means]
    loss, _ = module.alignment_objective(means, variances, maps)
    expected = sum(((means[m]@maps[m])-(means[n]@maps[n])).square().sum()
                   for m in range(3) for n in range(m+1,3))/3
    torch.testing.assert_close(loss, expected, rtol=1e-12, atol=1e-12)
