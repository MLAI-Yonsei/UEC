import importlib
import unittest


class SummaryTests(unittest.TestCase):
    def module(self):
        try:
            return importlib.import_module('tools.suite_summary')
        except ImportError:
            self.fail('suite_summary must reduce official subsets without changing split weights')

    def test_equal_subset_weight_separate_splits_and_pending_coverage(self):
        mod = self.module()
        registry = dict(tasks=[dict(name='X', subsets=['a', 'b'], eval_splits=['validation', 'test'])])
        def shard(subset, split, score, count):
            return dict(task='X', subset=subset, split=split, result=dict(metrics=[dict(
                task='X', subset=subset, split=split, kind='STS', condition='uec_caia',
                primary_metric='spearman', score100=score, spearman=score / 100, pair_count=count)]))
        rows = [shard('a', 'test', 20, 10), shard('b', 'test', 80, 1000), shard('a', 'validation', 100, 40)]
        result = mod.aggregate_metrics(rows, registry)
        test = next(r for r in result if r['split'] == 'test')
        validation = next(r for r in result if r['split'] == 'validation')
        self.assertEqual(test['score100'], 50)
        self.assertTrue(test['subsets_complete'])
        self.assertFalse(validation['subsets_complete'])
        self.assertEqual(validation['score100'], 100)

    def test_duplicate_or_unknown_subsets_are_rejected(self):
        mod = self.module()
        registry = dict(tasks=[dict(name='X', subsets=['a'], eval_splits=['test'])])
        row = dict(task='X', subset='a', split='test', result=dict(metrics=[dict(
            task='X', subset='a', split='test', condition='native_qwen', primary_metric='spearman', score100=10)]))
        with self.assertRaisesRegex(ValueError, 'duplicate|Duplicate'):
            mod.aggregate_metrics([row, row], registry)

    def test_undefined_official_subset_does_not_become_defined_only_primary_mean(self):
        mod = self.module()
        registry = dict(tasks=[dict(name='X', subsets=['a', 'b'], eval_splits=['test'])])
        shards = [dict(task='X', subset=subset, split='test', result=dict(metrics=[dict(
            task='X', subset=subset, split='test', condition='uec_caia', primary_metric='spearman',
            score100=value, spearman=None if value is None else value / 100)]))
            for subset, value in [('a', 20), ('b', None)]]
        result = mod.aggregate_metrics(shards, registry)[0]
        self.assertTrue(result['subsets_complete'])
        self.assertIsNone(result.get('score100'))
        self.assertIsNone(result.get('spearman'))


if __name__ == '__main__':
    unittest.main()
