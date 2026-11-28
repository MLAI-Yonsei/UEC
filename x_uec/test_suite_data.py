"""Expanded source preparation preserves evaluation units and frozen identities."""
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def module():
    return importlib.import_module('tools.suite_data')


class SuiteDataTests(unittest.TestCase):
    def test_full_registry_exposes_every_official_subset_and_split(self):
        result = module().enumerate_suite()
        tasks = {entry['name']: entry for entry in result['tasks']}
        self.assertEqual(len(tasks), 23)
        self.assertEqual(len(tasks['BelebeleRetrieval']['subsets']), 376)
        self.assertEqual(len(tasks['WikipediaRetrievalMultilingual']['subsets']), 16)
        self.assertEqual(len(tasks['MassiveIntentClassification']['subsets']), 51)
        self.assertEqual(tasks['FinParaSTS']['eval_splits'], ['validation', 'test'])
        self.assertEqual(tasks['FinancialPhrasebankClassification']['eval_splits'], ['train'])
        with self.assertRaises(ValueError):
            module().enumerate_suite(['Unknown'])
        with self.assertRaises(ValueError):
            module().enumerate_suite(['BIOSSES', 'BIOSSES'])

    def test_classification_trials_reuse_shuffled_index_array(self):
        # A fresh permutation each trial would select different second-trial rows.
        result = module().classification_protocol(
            [0, 1, 0, 1], [0, 1], samples_per_label=1, n_experiments=2)
        self.assertEqual(result['support_train_indices'], [[1, 0], [3, 2]])
        third = module().classification_protocol(
            [0, 1, 0, 1], [0, 1], samples_per_label=1, n_experiments=3)
        self.assertEqual(third['support_train_indices'], [[1, 0], [3, 2], [2, 3]])
        self.assertEqual(result['support_positions'], [[1, 0], [3, 2]])
        self.assertEqual(result['support'], [0, 1, 0, 1])
        self.assertEqual(result['test'], [0, 1])

    def test_sts_deduplicates_exact_text_and_keeps_pair_order(self):
        task = SimpleNamespace(dataset={'test': [
            {'sentence1': 'é', 'sentence2': 'e\u0301', 'score': 2.5, 'id': 'p0'},
            {'sentence1': 'é', 'sentence2': 'last', 'score': 1.0, 'id': 'p1'}]})
        result = module().extract_shard(task, 'BIOSSES', 'default', 'test', 'STS')
        self.assertEqual([r['text'] for r in result['roles']['texts']], ['é', 'e\u0301', 'last'])
        self.assertEqual(result['pairs'], [
            {'id': 'p0', 'left_index': 0, 'right_index': 1, 'gold': 2.5},
            {'id': 'p1', 'left_index': 0, 'right_index': 2, 'gold': 1.0}])
        rows = result['roles']['texts']
        self.assertEqual(rows[0]['canonical_text_sha256'], rows[1]['canonical_text_sha256'])
        self.assertNotEqual(rows[0]['exact_hash'], rows[1]['exact_hash'])

    def test_retrieval_filters_unjudged_queries_and_preserves_grades(self):
        task = SimpleNamespace(
            corpus={'test': {'d': {'title': 'Title', 'text': 'Body'}, 'e': ' Other '}},
            queries={'test': {'q': 'question', 'unused': 'unjudged'}},
            relevant_docs={'test': {'q': {'d': 2, 'e': 0}}})
        result = module().extract_shard(task, 'SCIDOCS', 'default', 'test', 'Retrieval')
        self.assertEqual([r['text'] for r in result['roles']['corpus']], ['Title Body', ' Other '])
        self.assertEqual([r['row_id'] for r in result['roles']['queries']], ['q'])
        self.assertEqual(result['qrels'], {'q': {'d': 2, 'e': 0}})
        task.relevant_docs['test']['q']['missing'] = 1
        with self.assertRaises(ValueError):
            module().extract_shard(task, 'SCIDOCS', 'default', 'test', 'Retrieval')

    def test_incremental_task_seal_detects_changed_source_text(self):
        task = SimpleNamespace(
            corpus={'test': {'d': 'document'}}, queries={'test': {'q': 'query'}},
            relevant_docs={'test': {'q': {'d': 1}}})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(module(), '_load_task', return_value=(task, {'fixture': True})):
                result = module().prepare_task('SCIDOCS', root / 'suite', root / 'cache')
                self.assertEqual(result['shards'][0]['role_counts'], {'corpus': 1, 'queries': 1})
                path = root / 'suite' / result['shards'][0]['path']
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), result['shards'][0]['sha256'])
                self.assertEqual(module().prepare_task('SCIDOCS', root / 'suite', root / 'cache'), result)
                data = json.loads(path.read_text())
                data['roles']['corpus'][0]['text'] = 'changed'
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    module().prepare_task('SCIDOCS', root / 'suite', root / 'cache')

    def test_bulk_paths_in_home_rejected_before_creation(self):
        with self.assertRaises(ValueError):
            module().prepare_task('BIOSSES', '/home/forbidden/suite', '/tmp/cache')

    def test_pinned_task_instantiation_matches_installed_mteb_api(self):
        spec = module().enumerate_suite(['BIOSSES'])['tasks'][0]
        task = module().checked_task(spec)
        self.assertEqual(task.seed, 42)
        self.assertEqual(task.metadata.dataset['revision'], 'd3fb88f8f02e40887cd149695127462bbcf29b4a')

    def test_bootstrap_matches_native_evaluator_reseeding(self):
        # Compare the actual official algorithm on a nontrivial balanced fixture.
        import mteb
        import numpy as np
        from mteb.evaluation.evaluators import logRegClassificationEvaluator
        labels = [i % 4 for i in range(100)]
        task = mteb.get_task('PoemSentimentClassification')
        positions = None
        native = []
        for _ in range(10):
            sampled, _, positions = task._undersample_data(list(range(100)), labels, 8, positions)
            native.append([int(i) for i in sampled])
            logRegClassificationEvaluator(['a', 'b'], [0, 1], ['c'], [0], task_name='fixture')
        actual = module().classification_protocol(labels, [0])
        self.assertEqual(actual['support_train_indices'], native)

    def test_corpus_text_matches_native_mteb_for_strings_and_dicts(self):
        from mteb.evaluation.evaluators.RetrievalEvaluator import corpus_to_str
        examples = [
            [' body', 'Title body', ' surrounding whitespace '],
            [{'title': '', 'text': ' body '}, {'title': 'Title', 'text': 'body'},
             {'text': ' surrounding whitespace '}]]
        for values in examples:
            ids = [f'd{i}' for i in range(len(values))]
            task = SimpleNamespace(corpus={'test': dict(zip(ids, values))},
                queries={'test': {'q': 'query'}}, relevant_docs={'test': {'q': {'d0': 1}}})
            record = module().extract_shard(task, 'SCIDOCS', 'default', 'test', 'Retrieval')
            self.assertEqual([row['text'] for row in record['roles']['corpus']], corpus_to_str(values))

    def test_classification_preserves_native_string_labels(self):
        result = module().classification_protocol(
            ['alarm_set', 'alarm_remove', 'alarm_set', 'alarm_remove'],
            ['alarm_set'], samples_per_label=1, n_experiments=2)
        self.assertEqual(result['support'], ['alarm_set', 'alarm_remove', 'alarm_set', 'alarm_remove'])
        self.assertEqual(result['test'], ['alarm_set'])
        self.assertEqual(result['class_order'], ['alarm_remove', 'alarm_set'])


if __name__ == '__main__':
    unittest.main()
