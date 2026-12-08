"""New model identities must preserve literal full Gaussian transport."""
import numpy as np
import pytest

from x_uec import covariance_ops as ops
from x_uec.tools import uec_bridge as bridge


ORDER = ('anchor', 'harrier_270m', 'jina_nano')


def example(n=4):
    rng = np.random.default_rng(21)
    maps = {'anchor': np.eye(5)}
    for name, dim in zip(ORDER[1:], (2, 3)):
        maps[name] = np.linalg.qr(rng.normal(size=(5, dim)))[0].T
    means, variances, ids = {}, {}, {}
    for name in ORDER:
        values = rng.normal(size=(n, len(maps[name])))
        means[name] = values / np.linalg.norm(values, axis=1, keepdims=True)
        variances[name] = rng.uniform(.01, .2, size=values.shape)
        ids[name] = np.array([f'row-{i}' for i in range(n)])
    return maps, means, variances, ids


def test_new_model_order_full_covariance_matches_literal_dense_transport():
    maps, means, variances, ids = example()
    alpha = np.full((4, 3), 1/3)
    bundle = ops.prepare_raw_bundle(means, variances, maps, alpha, ids, ids,
                                    ids[ORDER[0]], 'query', model_order=ORDER)
    overlap = ops.build_overlap_blocks(maps, model_order=ORDER)
    doc = dict(bundle, role='document')
    got = ops.pair_moments_implicit(bundle, doc, overlap)
    fused = sum(means[m] @ maps[m] / 3 for m in ORDER)
    cov = np.array([sum(maps[m].T @ np.diag(variances[m][i]) @ maps[m] / 9
                            for m in ORDER) for i in range(4)])
    expected = (np.einsum('qi,dij,qj->qd', fused, cov, fused)
                + np.einsum('di,qij,dj->qd', fused, cov, fused)
                + np.einsum('qij,dji->qd', cov, cov))
    np.testing.assert_allclose(got['dot_variance'], expected, rtol=1e-12, atol=1e-14)
    assert bundle['model_order'] == ORDER


@pytest.mark.parametrize('policy,temperature', [('paper_trace', 1.8), ('main_native_precision', 10.)])
def test_generic_fusion_weights_and_main_or_paper_scores(policy, temperature):
    maps, means, variances, ids = example()
    bundle = bridge.prepare_role(means, variances, ids, maps, model_order=ORDER,
                                  coefficient_policy=policy, temperature=temperature)
    costs = np.column_stack([(-variances[m].sum(axis=1) if policy == 'paper_trace'
                             else (1/(variances[m]+1e-30)).sum(axis=1)) for m in ORDER])
    logits = costs / temperature
    mass = np.exp(logits - logits.max(axis=1, keepdims=True))
    np.testing.assert_allclose(bundle['alpha'], mass/mass.sum(axis=1, keepdims=True))
    overlap = ops.build_overlap_blocks(maps, model_order=ORDER)
    for score_policy in ['paper_sqrt', 'main_linear']:
        result = bridge.score_block(bundle, bundle, overlap, beta=.3, score_policy=score_policy)
        denominator = (np.sqrt(1+np.pi*.3*result['dot_variance']/8) if score_policy == 'paper_sqrt'
                       else 1+.3*np.abs(result['dot_variance'])/np.pi)
        np.testing.assert_allclose(result['score'], result['dot_mean']/denominator)


def test_reference_model_must_have_maximal_dimension_and_identity_map():
    maps, *_ = example()
    with pytest.raises(ValueError, match='identity|reference'):
        ops.map_metadata(maps, model_order=ORDER[::-1])


def test_preparing_a_role_does_not_repeat_cubic_map_validation(monkeypatch):
    maps, means, variances, ids = example()
    original = ops.map_metadata
    calls = []
    def observed(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(ops, 'map_metadata', observed)
    bridge.prepare_role(means, variances, ids, maps, model_order=ORDER)
    assert len(calls) == 1
