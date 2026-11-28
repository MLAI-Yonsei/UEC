"""Small real pooled arrays exercise complete held-out evaluation and sealing."""
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from standalone.storage import seal, sha, write_json
from tools import suite_pools
from tools.performance_core import canonical_text_sha256
from test_uec_bridge import dense_oracle, dense_scores


MODELS = ('qwen', 'harrier', 'gte')
DIMS = dict(qwen=8, harrier=5, gte=6)


def row(identity, text=None):
    text = identity if text is None else text
    return dict(row_id=identity, text=text, canonical_text_sha256=canonical_text_sha256(text))


class SuiteEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.suite_evaluation'),
                             'bounded suite evaluator is missing')
        self.mod = importlib.import_module('tools.suite_evaluation')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.addCleanup(patch.stopall)
        patch.dict(suite_pools.DIMS, DIMS).start()
        rng = np.random.default_rng(72)
        self.maps = {arm: {'qwen': np.eye(8)} for arm in ('gpa', 'caia')}
        for arm in self.maps:
            for model in MODELS[1:]:
                self.maps[arm][model] = np.linalg.qr(rng.normal(size=(8, DIMS[model])))[0].T

    def store(self, data, means=None, variance_scale=1):
        path = self.root / 'task.json'
        write_json(path, data)
        pool = self.root / 'pool'
        index = suite_pools.build_pools([path], pool, page_size=2)
        rng = np.random.default_rng(93)
        # Exact-text pooling, page boundaries and producer IDs are all real.
        for key, group in index['groups'].items():
            model = group['model']
            for page in group['pages']:
                records = [json.loads(line) for line in (pool / page['rows']).read_text().splitlines()]
                destination = pool / page['output']; destination.mkdir(parents=True)
                x = np.array([means[model][r['text']] if means else rng.normal(size=DIMS[model]) for r in records])
                x /= np.linalg.norm(x, axis=1, keepdims=True)
                var = rng.uniform(.05, 1.2, x.shape) * variance_scale
                ids = np.array([r['row_id'] for r in records])
                for name, array in [('mean', x), ('variance', var), ('mean_ids', ids), ('variance_ids', ids)]:
                    np.save(destination / (name + '.npy'), array)
                from embedding_export.exporter import producer_hashes
                write_json(destination / 'request.json', dict(model=model, policy=dict(prompt=group['prompt']),
                    producer=producer_hashes(), smoke_max_rows=None, source_rows=page['count'], selected_rows=page['count'],
                    source_metadata=dict(source_files={str(pool / 'manifest.json'): sha(pool / 'manifest.json'),
                        str(pool / page['rows']): page['sha256']})))
                seal(destination, ['request.json', *[name + '.npy' for name in ('mean', 'variance', 'mean_ids', 'variance_ids')]],
                     dict(producer='tiny-real-pool'))
        return suite_pools.PoolStore(pool)

    def evaluate(self, store, conditions=None, blocked=None, **kwargs):
        return self.mod.evaluate_shard(store, 0, self.maps, blocked or set(), self.root / 'evaluation',
                                       conditions=conditions, query_batch=2, document_batch=2, **kwargs)

    def predictions(self, condition):
        folder = self.root / 'evaluation' / 'conditions' / condition / 'predictions'
        return [json.loads(line) for file in sorted(folder.glob('*.jsonl')) for line in file.read_text().splitlines()]

    def test_sts_all_thirteen_conditions_use_dense_gaussian_scores_and_preserve_exclusions(self):
        data = dict(task='tiny-sts', kind='STS', roles={'texts': [row(f't{i}') for i in range(5)]},
                    pairs=[dict(id=f'p{i}', left_index=a, right_index=b, gold=g)
                           for i, (a, b, g) in enumerate([(0, 1, .2), (1, 2, .7), (2, 3, .1), (3, 4, .9)])])
        store = self.store(data)
        result = self.evaluate(store, blocked={data['roles']['texts'][0]['canonical_text_sha256']})
        self.assertEqual(result['status'], 'complete')
        metrics = {m['condition']: m for m in result['metrics']}
        self.assertEqual(len(metrics), 13)
        native = store.read(0, 'texts', [1, 2, 3, 4])
        dense = dense_oracle((native['native_means'], native['native_vars'], native['ids_by_model']), self.maps['caia'])
        score = dense_scores(dense, dense)['score'][[0, 1, 2], [1, 2, 3]]
        predicted = self.predictions('uec_caia')
        np.testing.assert_allclose([p['score'] for p in predicted], score, atol=1e-12)
        self.assertEqual([p['pair_id'] for p in predicted], ['p1', 'p2', 'p3'])
        self.assertEqual([p['left_index'] for p in predicted], [1, 2, 3])
        self.assertAlmostEqual(metrics['uec_caia']['spearman'], spearmanr(score, [.7, .1, .9]).statistic)
        self.assertAlmostEqual(metrics['uec_caia']['pearson'], pearsonr(score, [.7, .1, .9]).statistic)
        audit = json.loads((self.root / 'evaluation/exclusion_audit.json').read_text())
        self.assertEqual(audit['excluded_pair_ids'], ['p0'])
        # Actual single-model geometry must be recomputed and match its native baseline.
        for model in MODELS:
            np.testing.assert_allclose([p['score'] for p in self.predictions('native_' + model)],
                                       [p['score'] for p in self.predictions('caia_' + model)], atol=1e-12)

    def test_retrieval_chunked_uec_ranking_equals_dense_and_ties_reverse_document_ids(self):
        data = dict(task='tiny-retrieval', kind='Retrieval',
                    roles={'queries': [row('q0'), row('q1'), row('lost'), row('unjudged')],
                           'corpus': [row('a'), row('z'), row('m'), row('blocked')]},
                    qrels={'q0': {'a': 3, 'z': 1}, 'q1': {'m': 1}, 'lost': {'blocked': 1}})
        store = self.store(data)
        result = self.evaluate(store, ['native_qwen', 'uec_caia'],
                               blocked={data['roles']['corpus'][3]['canonical_text_sha256']})
        query = store.read(0, 'queries', [0, 1]); document = store.read(0, 'corpus', [0, 1, 2])
        oracle = lambda x: dense_oracle((x['native_means'], x['native_vars'], x['ids_by_model']), self.maps['caia'])
        score = dense_scores(oracle(query), oracle(document))['score']
        predicted = self.predictions('uec_caia')
        for i, entry in enumerate(predicted):
            order = sorted(range(3), key=lambda j: ['a', 'z', 'm'][j], reverse=True)
            order.sort(key=lambda j: -score[i, j])
            self.assertEqual([r[0] for r in entry['ranking']], [['a', 'z', 'm'][j] for j in order])
            np.testing.assert_allclose([r[1] for r in entry['ranking']], score[i, order], atol=1e-12)
        metric = next(m for m in result['metrics'] if m['condition'] == 'uec_caia')
        self.assertEqual(metric['recall_at_10'], 1)
        self.assertEqual(metric['recall_at_100'], 1)
        self.assertIn('map_at_10', metric)
        self.assertIn('mrr_at_10', metric)
        audit = json.loads((self.root / 'evaluation/exclusion_audit.json').read_text())
        self.assertEqual(audit['queries_losing_all_positives'], ['lost'])
        self.assertEqual(audit['unjudged_query_ids'], ['unjudged'])
        ties = self.mod.retrieval_query_metrics({'a': 1, 'z': 1}, [('z', 1.), ('a', 1.), ('m', 0.)])
        self.assertEqual(ties['ndcg_at_10'], 1)

    def test_retrieval_ties_and_map_denominator_match_trec_with_more_than_ten_positives(self):
        judgments = {f'd{i:02}': 1 for i in range(20)}
        ranking = [(f'd{i:02}', 20 - i) for i in range(10)]
        metric = self.mod.retrieval_query_metrics(judgments, ranking)
        self.assertEqual(metric['map_at_10'], .5)
        self.assertEqual(metric['recall_at_10'], .5)
        import pytrec_eval
        actual = pytrec_eval.RelevanceEvaluator({'q': judgments}, {'map_cut.10', 'ndcg_cut.10', 'recall.10'}).evaluate({'q': dict(ranking)})['q']
        self.assertEqual(metric['map_at_10'], actual['map_cut_10'])
        # All query/document vectors tie; chunks must retain reverse-lexical IDs.
        data = dict(task='ties', kind='Retrieval', roles={'queries': [row('query')],
                    'corpus': [row(i) for i in ['a', 'z', 'm']]}, qrels={'query': {'a': 1}})
        means = {m: {r['text']: np.eye(DIMS[m])[0] for rs in data['roles'].values() for r in rs} for m in MODELS}
        store = self.store(data, means)
        self.evaluate(store, ['native_qwen'])
        self.assertEqual([r[0] for r in self.predictions('native_qwen')[0]['ranking']], ['z', 'm', 'a'])

    def test_classification_preserves_ten_support_trials_and_dense_uec_features(self):
        data = dict(task='tiny-class', kind='Classification',
                    roles={'support': [row(f's{i}') for i in range(5)], 'test': [row(f't{i}') for i in range(4)]},
                    labels=dict(support=[0, 1, 0, 1, 0], test=[0, 1, 0, 1], class_order=[1, 0],
                                support_positions=[[4, 1, 3, 0, 2], [1, 0, 2, 3, 4]] * 5))
        store = self.store(data)
        blocked = {data['roles']['support'][4]['canonical_text_sha256']}
        result = self.evaluate(store, ['uec_caia'], blocked)
        support, test = store.read(0, 'support', [0, 1, 2, 3]), store.read(0, 'test')
        oracle = lambda x: dense_oracle((x['native_means'], x['native_vars'], x['ids_by_model']), self.maps['caia'])[0]
        xs, xt = oracle(support), oracle(test)
        expected = []
        for original in data['labels']['support_positions']:
            positions = [i for i in original if i != 4]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', FutureWarning)
                clf = LogisticRegression(random_state=42, n_jobs=1, max_iter=100).fit(xs[positions], np.array([0, 1, 0, 1])[positions])
            expected.append(clf.predict(xt))
        predicted = self.predictions('uec_caia')
        actual = np.array([p['predictions'] for p in predicted]).T
        np.testing.assert_array_equal(actual, expected)
        metric = result['metrics'][0]
        self.assertAlmostEqual(metric['accuracy'], np.mean([accuracy_score([0, 1, 0, 1], p) for p in expected]))
        self.assertAlmostEqual(metric['macro_f1'], np.mean([f1_score([0, 1, 0, 1], p, average='macro') for p in expected]))
        diagnostics = json.loads((self.root / 'evaluation/conditions/uec_caia/diagnostics.json').read_text())
        self.assertFalse(diagnostics['classification_protocol']['pairwise_penalty_applied'])
        self.assertEqual(len(diagnostics['trials']), 10)
        self.assertEqual(diagnostics['trials'][0]['support_positions'], [1, 3, 0, 2])
        self.assertIn('auroc', metric)

    def test_completed_resume_rejects_changed_request_source_maps_and_tampered_predictions(self):
        data = dict(task='resume', kind='STS', roles={'texts': [row(f't{i}') for i in range(3)]},
                    pairs=[dict(id='a', left_index=0, right_index=1, gold=0), dict(id='b', left_index=1, right_index=2, gold=1)])
        store = self.store(data)
        first = self.evaluate(store, ['native_qwen'])
        self.assertEqual(first, self.evaluate(store, ['native_qwen']))
        with self.assertRaises(ValueError):
            self.evaluate(store, ['native_qwen'], beta=.2)
        saved = self.maps['caia']['harrier'].copy()
        self.maps['caia']['harrier'] *= -1
        with self.assertRaises(ValueError):
            self.evaluate(store, ['native_qwen'])
        self.maps['caia']['harrier'] = saved
        file = next((self.root / 'evaluation/conditions/native_qwen/predictions').glob('*.jsonl'))
        file.write_text(file.read_text() + '\n')
        with self.assertRaises(ValueError):
            self.evaluate(store, ['native_qwen'])

    def test_native_pool_tampering_and_changed_source_fail_before_resume(self):
        data = dict(task='tamper', kind='STS', roles={'texts': [row(f't{i}') for i in range(3)]},
                    pairs=[dict(id='a', left_index=0, right_index=1, gold=0), dict(id='b', left_index=1, right_index=2, gold=1)])
        store = self.store(data)
        self.evaluate(store, ['native_qwen'])
        source = self.root / 'task.json'; original = source.read_text()
        source.write_text(original + '\n')
        with self.assertRaises(ValueError):
            self.evaluate(store, ['native_qwen'])
        source.write_text(original)
        page = next((self.root / 'pool/encoded').rglob('mean.npy'))
        with page.open('r+b') as handle:
            handle.seek(-8, 2); handle.write(b'12345678')
        with self.assertRaises(ValueError):
            self.evaluate(store, ['native_qwen'])

    def test_interrupted_shard_resumes_verified_conditions_without_rewriting_them(self):
        data = dict(task='interrupted', kind='STS', roles={'texts': [row(f't{i}') for i in range(3)]},
                    pairs=[dict(id='a', left_index=0, right_index=1, gold=0), dict(id='b', left_index=1, right_index=2, gold=1)])
        store = self.store(data)
        original = store.read
        reads = 0

        def interrupted(*args, **kwargs):
            nonlocal reads
            reads += 1
            if reads == 2:
                raise OSError('simulated transient input I/O interruption')
            return original(*args, **kwargs)

        store.read = interrupted
        with self.assertRaises(OSError):
            self.evaluate(store, ['native_qwen', 'native_harrier'])
        condition = self.root / 'evaluation/conditions/native_qwen/manifest.json'
        self.assertTrue(condition.exists())
        before = condition.stat().st_mtime_ns
        self.assertFalse((self.root / 'evaluation/manifest.json').exists())
        store.read = original
        result = self.evaluate(store, ['native_qwen', 'native_harrier'])
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(condition.stat().st_mtime_ns, before)

    def test_independent_producer_ids_must_match_original_text_through_pool_mapping(self):
        data = dict(task='mapping-binding', kind='STS', roles={'texts': [row(f't{i}') for i in range(3)]},
                    pairs=[dict(id='p0', left_index=0, right_index=1, gold=.2),
                           dict(id='p1', left_index=1, right_index=2, gold=.8)])
        original = suite_pools.build_pools
        def incorrect_builder(*args, **kwargs):
            index = original(*args, **kwargs)
            folder = Path(args[1])
            name = index['shards'][0]['roles']['texts']['qwen']['indices']
            array = np.load(folder / name); np.save(folder / name, array[::-1])
            manifest = json.loads((folder / 'manifest.json').read_text())
            manifest['files'][name] = sha(folder / name)
            write_json(folder / 'manifest.json', manifest)
            return index
        with patch.object(suite_pools, 'build_pools', side_effect=incorrect_builder):
            store = self.store(data)
        with self.assertRaisesRegex(ValueError, 'mapping'):
            self.evaluate(store, conditions=['native_qwen'])

    def test_completed_resume_checks_requested_variance_precision(self):
        data = dict(task='precision-binding', kind='STS', roles={'texts': [row(f't{i}') for i in range(3)]},
                    pairs=[dict(id='p0', left_index=0, right_index=1, gold=.2),
                           dict(id='p1', left_index=1, right_index=2, gold=.8)])
        store = self.store(data)
        self.evaluate(store, conditions=['native_qwen'])
        store.gte_variance_dtype = 'float32'
        with self.assertRaisesRegex(ValueError, 'precision'):
            self.evaluate(store, conditions=['native_qwen'])

    def test_completed_resume_checks_gaussian_binding_even_with_cached_native_pages(self):
        data = dict(task='gaussian-binding', kind='STS', roles={'texts': [row(f't{i}') for i in range(3)]},
                    pairs=[dict(id='a', left_index=0, right_index=1, gold=0), dict(id='b', left_index=1, right_index=2, gold=1)])
        store = self.store(data)
        self.evaluate(store, ['native_qwen'])
        store.gaussian_dirs = {}
        for model in MODELS:
            folder = self.root / ('changed-gaussian-' + model)
            folder.mkdir()
            write_json(folder / 'manifest.json', dict(files={}, metadata=dict(source='different-gaussian')))
            store.gaussian_dirs[model] = folder
        with self.assertRaises(ValueError):
            self.evaluate(store, ['native_qwen'])


if __name__ == '__main__':
    unittest.main()
