import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent


class SuiteCliTests(unittest.TestCase):
    def module(self):
        try:
            return importlib.import_module('tools.run_uec_suite')
        except ImportError:
            self.fail('full UEC suite command must exist')

    def test_list_has_all_23_names_and_full_official_shard_count(self):
        self.module()
        result = subprocess.run([sys.executable, str(ROOT / 'tools/run_uec_suite.py'), '--list'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        listing = json.loads(result.stdout)
        self.assertEqual(len(listing['tasks']), 23)
        self.assertEqual(listing['shard_count'], 556)

    def test_original_uec_entry_dispatches_new_path_before_legacy_imports(self):
        result = subprocess.run([sys.executable, str(ROOT.parent / 'exp_mteb/run_uec.py'), '--x-uec', '--help'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--fit-work', result.stdout)
        self.assertIn('--gpus', result.stdout)

    def test_gpu_and_batch_contract_rejects_duplicate_negative_and_zero(self):
        mod = self.module()
        for gpu in [['1', '1'], ['-1']]:
            with self.subTest(gpus=gpu), self.assertRaises(SystemExit):
                mod.parse_cli(['--fit-work', '/data2/fit', '--output', '/data2/out', '--gpus', *gpu])
        with self.assertRaises(SystemExit):
            mod.parse_cli(['--fit-work', '/data2/fit', '--output', '/data2/out', '--physical-batch', '0'])

    def test_data_directory_contract_blocks_home_and_descendant_output(self):
        mod = self.module()
        for path in ['/home/claire/out', '/data2/fit', '/data2/fit/new-output']:
            with self.subTest(output=path), self.assertRaises(ValueError):
                mod.check_output_paths(Path('/data2/fit'), Path(path))

    def test_primary_matches_uec_official_rows_with_optional_separate_clean_run(self):
        mod = self.module()
        base = ['--fit-work', '/data2/fit', '--output', '/data2/out']
        args = mod.parse_cli(base)
        self.assertFalse(getattr(args, 'exclude_fit_overlap', True))
        clean = mod.parse_cli(base + ['--exclude-fit-overlap'])
        self.assertTrue(clean.exclude_fit_overlap)

    def test_denied_lock_does_not_overwrite_active_pipeline_status(self):
        mod = self.module()
        with tempfile.TemporaryDirectory(dir='/data1/claire/tmp') as temporary:
            target = Path(temporary)
            status = target / 'pipeline_status.json'
            expected = dict(status='running', phase='extract', pages_complete=4)
            status.write_text(json.dumps(expected))
            with patch.object(mod.fcntl, 'flock', side_effect=BlockingIOError('owned by another process')):
                with self.assertRaises(BlockingIOError):
                    mod.main(['--fit-work', '/data2/fit', '--output', str(target), '--cache-dir', '/data2/cache'])
            self.assertEqual(json.loads(status.read_text()), expected)

    def test_task_subset_completion_never_claims_full_23_task_completion(self):
        mod = self.module()
        self.assertTrue(hasattr(mod, 'completion_flags'), 'completion_flags must distinguish requested versus full scope')
        flags = mod.completion_flags(['BIOSSES'], 1)
        self.assertTrue(flags['requested_scope_complete'])
        self.assertFalse(flags['full_evaluation_complete'])
        names = [t['name'] for t in mod.enumerate_suite()['tasks']]
        self.assertTrue(mod.completion_flags(names, 556)['full_evaluation_complete'])
        self.assertFalse(mod.completion_flags(names, 555)['requested_scope_complete'])

    def test_gaussian_model_stage_must_be_the_one_bound_to_alignment_inputs(self):
        mod = self.module()
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            (work / 'inputs').mkdir(); (work / 'data').mkdir(); (work / 'alignment').mkdir()
            (work / 'alignment/handoff_manifest.json').write_text('{}')
            (work / 'data/pairs.jsonl').write_text('')
            (work / 'inputs/uec_input_provenance.json').write_text(json.dumps(dict(stages={m:'STALE' for m in ['qwen','harrier','gte']})))
            for model in ['qwen','harrier','gte']:
                folder = work / 'models' / model; (folder / 'gaussian').mkdir(parents=True)
                (folder / 'manifest.json').write_text('{}'); (folder / 'gaussian/manifest.json').write_text('{}')
            status = dict(alignment_ready_for_handoff=True, mode='full')
            with patch.object(mod, 'verify'), patch.object(mod, 'load_approved_maps', return_value=({}, status, {})), \
                    patch.object(mod, 'verify_alignment_input_binding'):
                with self.assertRaisesRegex(ValueError, 'Gaussian|stage|fitted|provenance'):
                    mod._fit_inputs(work)


if __name__ == '__main__':
    unittest.main()
