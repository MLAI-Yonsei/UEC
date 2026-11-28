"""Independent dense checks for the published UEC score after alignment."""
import copy
import importlib
import importlib.util
import unittest

import numpy as np

import covariance_ops as ops


ORDER = ('qwen', 'harrier', 'gte')


def fixture(seed=21, dtype=np.float64):
    rng = np.random.default_rng(seed)
    maps = {'qwen': np.eye(8, dtype=dtype)}
    for model, dim in [('harrier', 5), ('gte', 6)]:
        maps[model] = np.linalg.qr(rng.normal(size=(8, dim)))[0].T.astype(dtype)

    def side(n, prefix):
        means, variances = {}, {}
        for i, model in enumerate(ORDER):
            x = rng.normal(size=(n, maps[model].shape[0]))
            means[model] = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(dtype)
            # Different rows have different best models and non-isotropic noise.
            variances[model] = (rng.uniform(.03, 1.2, x.shape) *
                                (np.arange(n)[:, None] + i + 1) / 3).astype(dtype)
        ids = np.array([f'{prefix}:{i}' for i in range(n)])
        return means, variances, {m: ids.copy() for m in ORDER}

    return maps, side(4, 'q'), side(7, 'd')


def dense_oracle(side, maps, temperature=1.8, policy='paper_trace'):
    """Literal small covariance transport, independent of the implicit core."""
    means, variances, _ = side
    n, dim = len(means['qwen']), maps['qwen'].shape[1]
    alpha = np.zeros((n, 3), dtype=means['qwen'].dtype)
    for row in range(n):
        if policy == 'paper_trace':
            costs = np.array([sum(variances[m][row]) for m in ORDER])
            mass = np.exp(-(costs - min(costs)) / temperature)
            alpha[row] = mass / sum(mass)
        elif policy == 'uniform':
            alpha[row] = 1 / 3
        else:
            alpha[row, ORDER.index(policy.removeprefix('onehot_'))] = 1
    f, covariance, norms = [], [], []
    for row in range(n):
        mu, cov = np.zeros(dim), np.zeros((dim, dim))
        for i, model in enumerate(ORDER):
            r = maps[model]
            mu += alpha[row, i] * (means[model][row] @ r)
            cov += alpha[row, i] ** 2 * r.T @ np.diag(variances[model][row]) @ r
        norm = np.linalg.norm(mu)
        f.append(mu / norm)
        covariance.append(cov / norm ** 2)
        norms.append(norm)
    return np.array(f), np.array(covariance), alpha, np.array(norms)


def dense_scores(q, d, beta=.01):
    mean = q[0] @ d[0].T
    variance = np.empty_like(mean)
    for i, mu in enumerate(q[0]):
        for j, nu in enumerate(d[0]):
            variance[i, j] = (mu @ d[1][j] @ mu + nu @ q[1][i] @ nu +
                              np.trace(q[1][i] @ d[1][j]))
    return dict(score=mean / np.sqrt(1 + np.pi * beta * variance / 8),
                dot_mean=mean, dot_variance=variance)


class UECBridgeTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.uec_bridge'),
                             'published full-covariance UEC bridge is missing')
        self.bridge = importlib.import_module('tools.uec_bridge')

    def prepare(self, side, maps, **kwargs):
        return self.bridge.prepare_role(*side, maps, **kwargs)

    def assert_scores(self, got, expected, dtype=np.float64):
        tolerance = dict(atol=2e-6, rtol=2e-5) if dtype == np.float32 else dict(atol=1e-11, rtol=1e-10)
        self.assertEqual(set(got), {'score', 'dot_mean', 'dot_variance'})
        for key in expected:
            np.testing.assert_allclose(got[key], expected[key], err_msg=key, **tolerance)

    def test_row_trace_weights_and_deterministic_gaussian_normalization(self):
        maps, side, _ = fixture()
        before = copy.deepcopy(side)
        bundle = self.prepare(side, maps)
        mu, covariance, alpha, norms = dense_oracle(side, maps)
        np.testing.assert_allclose(bundle['alpha'], alpha, atol=1e-15)
        self.assertGreater(np.max(np.ptp(alpha, axis=0)), .05)
        np.testing.assert_allclose(bundle['fused_mean'], mu, atol=1e-15)
        np.testing.assert_allclose(bundle['fusion_norm'], norms, atol=1e-15)
        expected_variance = np.concatenate([
            alpha[:, i:i+1] ** 2 * side[1][m] / norms[:, None] ** 2
            for i, m in enumerate(ORDER)], axis=1)
        np.testing.assert_allclose(bundle['weighted_native_variance'], expected_variance, atol=1e-15)
        np.testing.assert_allclose(np.linalg.norm(bundle['fused_mean'], axis=1), 1, atol=1e-15)
        for section, saved in zip(side, before):
            for key in section:
                np.testing.assert_array_equal(section[key], saved[key])
        # Transport preserves trace even though covariance has off-diagonal entries.
        for row in range(len(mu)):
            self.assertAlmostEqual(np.trace(covariance[row]), sum(expected_variance[row]))

    def test_final_score_matches_literal_dense_with_distinct_query_document_rows(self):
        for dtype in (np.float64, np.float32):
            maps, q, d = fixture(dtype=dtype)
            result = self.bridge.score_block(self.prepare(q, maps), self.prepare(d, maps),
                                             ops.build_overlap_blocks(maps))
            self.assert_scores(result, dense_scores(dense_oracle(q, maps), dense_oracle(d, maps)), dtype)

    def test_explicit_temperature_beta_and_uniform_or_onehot_policies_match_dense(self):
        maps, q, d = fixture()
        overlap = ops.build_overlap_blocks(maps)
        for policy in ('paper_trace', 'uniform', *(f'onehot_{m}' for m in ORDER)):
            qb = self.prepare(q, maps, temperature=.7, coefficient_policy=policy)
            db = self.prepare(d, maps, temperature=.7, coefficient_policy=policy)
            self.assert_scores(self.bridge.score_block(qb, db, overlap, beta=.4),
                dense_scores(dense_oracle(q, maps, .7, policy), dense_oracle(d, maps, .7, policy), .4))

    def test_trace_weights_preserve_native_rotation_and_singular_map_trace(self):
        maps, q, _ = fixture()
        # Isotropic native covariance remains diagonal under this native rotation.
        for model in ORDER:
            q[1][model][:] = np.mean(q[1][model], axis=1, keepdims=True)
        original = self.prepare(q, maps)
        rng = np.random.default_rng(17)
        rotated = copy.deepcopy(q)
        for model in ORDER:
            r = np.linalg.qr(rng.normal(size=(maps[model].shape[0],) * 2))[0]
            rotated[0][model] = q[0][model] @ r
        after = self.prepare(rotated, maps)
        np.testing.assert_array_equal(original['alpha'], after['alpha'])
        for model in ORDER:
            for row in range(len(q[0][model])):
                cov = maps[model].T @ np.diag(q[1][model][row]) @ maps[model]
                self.assertAlmostEqual(np.trace(cov), np.sum(q[1][model][row]))

    def test_query_cache_and_document_chunks_preserve_exact_pair_scores(self):
        maps, q, d = fixture()
        overlap = ops.build_overlap_blocks(maps)
        qb = self.prepare(q, maps)
        cache = self.bridge.prepare_query_cache(qb, overlap)
        expected = dense_scores(dense_oracle(q, maps), dense_oracle(d, maps))
        got = {k: np.empty((4, 7)) for k in expected}
        for start, stop in ((0, 2), (2, 5), (5, 7)):
            part = tuple({m: a[start:stop] for m, a in section.items()} for section in d)
            scores = self.bridge.score_block(qb, self.prepare(part, maps), overlap, query_cache=cache)
            for key in got:
                got[key][:, start:stop] = scores[key]
        self.assert_scores(got, expected)
        # Cache association catches reuse for a different query block with equal IDs.
        with self.assertRaises(ValueError):
            self.bridge.score_block(self.prepare(q, maps), self.prepare(d, maps), overlap,
                                     query_cache=cache)

    def test_sts_pairs_return_only_requested_scores_in_input_order(self):
        maps, _, texts = fixture()
        bundle = self.prepare(texts, maps)
        overlap = ops.build_overlap_blocks(maps)
        left, right = np.array([6, 0, 3, 3, 4]), np.array([1, 5, 3, 1, 0])
        expected = dense_scores(dense_oracle(texts, maps), dense_oracle(texts, maps))
        expected = {k: a[left, right] for k, a in expected.items()}
        for chunk_size in (1, 2, 128):
            self.assert_scores(self.bridge.score_pairs(bundle, left, right, overlap,
                                                       chunk_size=chunk_size), expected)
        result = self.bridge.score_pairs(bundle, [], [], overlap)
        self.assertEqual(result['score'].shape, (0,))

    def test_zero_uncertainty_score_and_beta_zero_reduce_to_unit_mean_dot(self):
        maps, q, d = fixture()
        for side in (q, d):
            for a in side[1].values():
                a.fill(0)
        qb, db = self.prepare(q, maps), self.prepare(d, maps)
        got = self.bridge.score_block(qb, db, ops.build_overlap_blocks(maps))
        np.testing.assert_array_equal(got['dot_variance'], 0)
        np.testing.assert_allclose(got['score'], qb['fused_mean'] @ db['fused_mean'].T)
        maps, q, d = fixture()
        qb, db = self.prepare(q, maps), self.prepare(d, maps)
        got = self.bridge.score_block(qb, db, ops.build_overlap_blocks(maps), beta=0)
        np.testing.assert_array_equal(got['score'], got['dot_mean'])

    def test_invalid_native_values_ids_dtype_and_nonunit_means_fail(self):
        maps, q, _ = fixture()
        changes = [lambda s: s[0]['qwen'].__imul__(2),
                   lambda s: s[1]['gte'].__setitem__((0, 0), -1),
                   lambda s: s[1]['gte'].__setitem__((0, 0), np.nan),
                   lambda s: s[1].__setitem__('gte', s[1]['gte'].astype(np.float32)),
                   lambda s: s[2].__setitem__('harrier', s[2]['harrier'][::-1]),
                   lambda s: s[2]['qwen'].__setitem__(1, s[2]['qwen'][0]),
                   lambda s: s[2].__setitem__('qwen', np.arange(4))]
        for change in changes:
            side = copy.deepcopy(q)
            change(side)
            with self.subTest(change=changes.index(change)), self.assertRaises(ValueError):
                self.prepare(side, maps)
        for kwargs in ({'temperature': 0}, {'temperature': np.nan}, {'coefficient_policy': 'inverse_variance'}):
            with self.assertRaises(ValueError):
                self.prepare(q, maps, **kwargs)

    def test_zero_fusion_mean_is_rejected(self):
        maps, q, _ = fixture()
        for model in ORDER:
            maps[model] = np.eye(8)[:maps[model].shape[0]]
            q[0][model][:] = 0
        q[0]['qwen'][:, 0] = 1
        q[0]['harrier'][:, :2] = [-.5, np.sqrt(.75)]
        q[0]['gte'][:, :2] = [-.5, -np.sqrt(.75)]
        with self.assertRaises(ValueError):
            self.prepare(q, maps, coefficient_policy='uniform')

    def test_score_rejects_incompatible_maps_settings_bad_beta_budget_and_pair_indices(self):
        maps, q, d = fixture()
        qb, db = self.prepare(q, maps), self.prepare(d, maps)
        overlap = ops.build_overlap_blocks(maps)
        for beta in (-1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                self.bridge.score_block(qb, db, overlap, beta=beta)
        with self.assertRaises(MemoryError):
            self.bridge.score_block(qb, db, overlap, memory_budget_bytes=1)
        with self.assertRaises(ValueError):
            self.bridge.score_block(qb, db, ops.build_overlap_blocks(fixture(22)[0]))
        with self.assertRaises(ValueError):
            self.bridge.score_block(qb, self.prepare(d, maps, temperature=.7), overlap)
        for left, right in [([0], [7]), ([-1], [0]), ([0.5], [1]), ([0], [1, 2])]:
            with self.assertRaises(ValueError):
                self.bridge.score_pairs(db, left, right, overlap)


if __name__ == '__main__':
    unittest.main()
