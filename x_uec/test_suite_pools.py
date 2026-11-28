import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def module(self):
        try:
            from tools import suite_pools
        except ImportError:
            self.fail('suite_pools must implement identity-preserving inference pooling')
        return suite_pools

    def task(self, name, roles, kind='Retrieval'):
        path = self.root / (name + '.json')
        record = dict(task=name, kind=kind, roles={role: [dict(row_id=i, text=t) for i, t in values]
                                                 for role, values in roles.items()})
        path.write_text(json.dumps(record))
        return path

    def test_duplicate_text_keeps_original_ids_and_reuses_pool_rows(self):
        mod = self.module()
        a = self.task('A', {'queries': [('q1', 'same'), ('q2', 'same')], 'corpus': [('d1', 'same')]})
        b = self.task('B', {'queries': [('q3', 'same')], 'corpus': [('d2', 'other')]})
        result = mod.build_pools([a, b], self.root / 'pools', page_size=1)
        # One corpus pool and one query pool for Qwen/Harrier; GTE uses no prompt.
        self.assertEqual(sum(p['count'] for p in result['groups'].values()), 8)
        self.assertEqual(result['original_model_rows'], 15)
        index = np.load(self.root / 'pools' / result['shards'][0]['roles']['queries']['qwen']['indices'])
        np.testing.assert_array_equal(index, [0, 0])
        self.assertEqual(json.loads(a.read_text())['roles']['queries'][1]['row_id'], 'q2')
        self.assertTrue(all(page['count'] <= 1 for group in result['groups'].values() for page in group['pages']))

    def test_resume_requires_identical_source_and_page_size(self):
        mod = self.module()
        a = self.task('A', {'queries': [('q1', 'one')], 'corpus': [('d1', 'two')]})
        target = self.root / 'pools'
        first = mod.build_pools([a], target, page_size=2)
        self.assertEqual(first, mod.build_pools([a], target, page_size=2))
        with self.assertRaisesRegex(ValueError, 'request|source|changed'):
            mod.build_pools([a], target, page_size=3)
        value = json.loads(a.read_text()); value['roles']['queries'][0]['text'] = 'changed'
        a.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'request|source|changed'):
            mod.build_pools([a], target, page_size=2)

    def test_reject_duplicate_ids_and_empty_text_before_completion(self):
        mod = self.module()
        a = self.task('A', {'queries': [('q1', 'one'), ('q1', 'two')], 'corpus': [('d1', 'three')]})
        with self.assertRaisesRegex(ValueError, 'ID|duplicate'):
            mod.build_pools([a], self.root / 'pools')
        self.assertFalse((self.root / 'pools' / 'manifest.json').exists())

    def test_exact_text_not_canonical_text_and_prompt_separation(self):
        mod = self.module()
        a = self.task('A', {'texts': [('t1', 'a\nb'), ('t2', 'a\r\nb')]}, 'STS')
        result = mod.build_pools([a], self.root / 'pools')
        self.assertEqual(sum(p['count'] for p in result['groups'].values()), 6)
        self.assertEqual(len({p['prompt'] for p in result['groups'].values()}), 3)

    def test_reader_rejects_wrong_encoder_prompt_even_when_array_ids_match(self):
        mod = self.module()
        from standalone.storage import seal, write_json
        a = self.task('A', {'queries': [('q1', 'one')], 'corpus': [('d1', 'two')]})
        folder = self.root / 'pools'; result = mod.build_pools([a], folder)
        key, group = next(iter(result['groups'].items())); page = group['pages'][0]
        target = folder / page['output']; target.mkdir(parents=True)
        rows = [json.loads(line) for line in (folder / page['rows']).read_text().splitlines()]
        x = np.zeros((len(rows), mod.DIMS[group['model']])); x[:, 0] = 1
        for name, value in [('mean', x), ('variance', np.ones_like(x)),
                            ('mean_ids', np.array([r['row_id'] for r in rows])),
                            ('variance_ids', np.array([r['row_id'] for r in rows]))]:
            np.save(target / (name + '.npy'), value)
        write_json(target / 'request.json', dict(model=group['model'], policy=dict(prompt='WRONG')))
        seal(target, ['mean.npy', 'variance.npy', 'mean_ids.npy', 'variance_ids.npy', 'request.json'], {})
        with self.assertRaisesRegex(ValueError, 'prompt|request|producer'):
            mod.PoolStore(folder).page(key, 0)

    def test_source_changed_after_reader_creation_is_rejected(self):
        mod = self.module()
        a = self.task('A', {'queries': [('q1', 'one')], 'corpus': [('d1', 'two')]})
        folder = self.root / 'pools'; mod.build_pools([a], folder)
        store = mod.PoolStore(folder)
        a.write_text(a.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'source|changed'):
            store.task(0)

    def test_new_retrieval_qwen_uses_official_task_prompt(self):
        mod = self.module()
        prompt = mod.encoding_prompt(dict(task='NFCorpus', kind='Retrieval'), 'queries', 'qwen')
        self.assertEqual(prompt, 'Instruct: Given a question, retrieve relevant documents that best answer the question\nQuery:')


if __name__ == '__main__':
    unittest.main()
