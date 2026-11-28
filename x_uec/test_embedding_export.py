"""Behavioral export tests: frozen numerical path, identities, and crash recovery."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


class ToyEncoder:
    """A tiny real linear/L2 model replaces downloading a transformer in unit tests."""
    name = 'gte'
    initial_hash = 'frozen-encoder'
    asset_hashes = {}
    device = torch.device('cpu')

    def __init__(self, fail_after=None):
        self.weight = torch.tensor([[3., 0.], [4., 0.], [0., 5.]], dtype=torch.float64)
        self.spec = dict(dimension=3, prompt='FIT:')
        self.policy = dict(model_id='toy', revision='fixed', tokenizer_revision='fixed', native_dim=3,
                           max_seq_length=512, prompt='FIT:', actual_dtype='torch.float64',
                           actual_attention_backend='sdpa', padding_side='right', truncation_side='right',
                           pooling='masked_mean', versions={'torch': 'test'}, final_output='FP64 final L2')
        self.captured = 0
        self.fail_after = fail_after

    def capture(self, texts):
        if self.fail_after is not None and self.captured >= self.fail_after:
            raise RuntimeError('simulated interruption')
        self.captured += len(texts)
        h = torch.tensor([1., 0.] if self.spec['prompt'] == 'FIT:' else [0., 1.], dtype=torch.float64)
        features = [h.clone() for _ in texts]
        return features, torch.stack([self.forward(h)[1] for h in features])

    def forward(self, feature):
        raw = self.weight @ feature
        return raw, raw / raw.norm()

    def diagonal(self, feature, variance):
        raw, unit = self.forward(feature)
        j = (torch.eye(3, dtype=torch.float64) - torch.outer(unit, unit)) / raw.norm()
        return ((j * (variance @ feature.square())[None, :]) @ j.T).diag().clone()

    def verify_unchanged(self):
        if self.parameter_hash() != self.initial_hash:
            raise ValueError('encoder changed')

    def parameter_hash(self):
        return self.initial_hash


class ExportFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir='/data1/claire/tmp')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.gaussian = self.root / 'gaussian'
        self.gaussian.mkdir()
        self.output = self.root / 'export'
        self.rows = [dict(row_id='source:z', text='first'), dict(row_id='source:a', text='second'),
                     dict(row_id='source:q', text='third')]
        self.model = ToyEncoder()
        self.write_gaussian()

    def write_gaussian(self):
        from standalone.storage import seal, write_json
        np.save(self.gaussian / 'mean_weight.npy', self.model.weight.numpy())
        np.save(self.gaussian / 'variance_teacher.npy', np.ones((3, 2), dtype=np.float64))
        write_json(self.gaussian / 'summary.json', dict(method='accepted v3 frozen teacher',
                                                       parameter_gaussian_fitted_here=True,
                                                       policy=self.model.policy))
        seal(self.gaussian, ['mean_weight.npy', 'variance_teacher.npy', 'summary.json'],
             dict(encoder_hash=self.model.initial_hash, policy=self.model.policy, asset_hashes={}))

    def exporter(self):
        self.assertIsNotNone(importlib.util.find_spec("embedding_export"), "embedding_export CLI/package is missing")
        from embedding_export import exporter
        return exporter

    def export(self, model=None, **kwargs):
        return self.exporter().export_rows(model or self.model, self.gaussian, self.rows, self.output,
                           physical_batch=1, chunk_size=2, **kwargs)



class ExportTests(ExportFixture):
    def test_native_mean_variance_independent_ids_are_ordered_and_sealed(self):
        # Catches exporting raw output, guessed variances, sorting IDs, or omitting stage seals.
        from standalone.storage import verify
        record = self.export()
        mean = np.load(self.output / 'mean.npy', allow_pickle=False)
        variance = np.load(self.output / 'variance.npy', allow_pickle=False)
        self.assertEqual(mean.dtype, np.float64)
        self.assertEqual(variance.dtype, np.float64)
        np.testing.assert_allclose(mean, [[.6, .8, 0.]] * 3, atol=1e-15)
        np.testing.assert_allclose(variance, [[.0256, .0144, .04]] * 3, atol=1e-15)
        for name in ['mean_ids.npy', 'variance_ids.npy']:
            self.assertEqual(np.load(self.output / name, allow_pickle=False).tolist(),
                             ['source:z', 'source:a', 'source:q'])
        self.assertEqual(verify(self.output), record)
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertTrue(summary['mean_variance_same_final_stage'])
        self.assertFalse(summary['parameter_gaussian_refitted'])
        self.assertEqual(summary['observations'], 3)
        self.assertEqual(summary['center_checks'], 3)

    def test_resume_reuses_verified_chunks_and_completed_export(self):
        # Catches a restart re-encoding rows already sealed before the interruption.
        with self.assertRaisesRegex(RuntimeError, 'interruption'):
            self.export(ToyEncoder(fail_after=2))
        resumed = ToyEncoder()
        self.export(resumed)
        self.assertEqual(resumed.captured, 1)
        finished = ToyEncoder()
        self.export(finished)
        self.assertEqual(finished.captured, 0)
        np.testing.assert_allclose(np.load(self.output / 'mean.npy'), [[.6, .8, 0.]] * 3)

    def test_resume_rejects_changed_input_prompt_config_and_corrupt_chunk(self):
        # Catches incorrectly trusting a previous request or a changed native chunk.
        with self.assertRaisesRegex(RuntimeError, 'interruption'):
            self.export(ToyEncoder(fail_after=2))
        for kwargs in [dict(prompt='DOCUMENT:'), dict(role='corpus'), dict(source_metadata={'task': 'new'})]:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, 'configuration|binding|request'):
                self.export(ToyEncoder(), **kwargs)
        self.rows[0]['text'] = 'edited'
        with self.assertRaisesRegex(ValueError, 'configuration|binding|request'):
            self.export(ToyEncoder())
        self.rows[0]['text'] = 'first'
        chunk = next((self.output / 'chunks').glob('*/mean.npy'))
        with chunk.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.export(ToyEncoder())

    def test_explicit_role_prompt_changes_mean_and_is_audited_separately_from_fit(self):
        # Catches silently reusing fit/query prompts for document role inputs.
        self.export(prompt='DOCUMENT:', role='corpus', source_metadata={'task': 'retrieval'})
        np.testing.assert_allclose(np.load(self.output / 'mean.npy'), [[0., 0., 1.]] * 3)
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertEqual(summary['policy']['prompt'], 'DOCUMENT:')
        self.assertEqual(summary['gaussian_policy']['prompt'], 'FIT:')
        self.assertEqual(summary['role'], 'corpus')
        self.assertTrue(summary['role_prompt_differs_from_fit'])

    def test_unknown_output_is_preserved_and_rejected(self):
        # Catches overwriting a foreign output directory.
        self.output.mkdir()
        marker = self.output / 'irreplaceable.txt'
        marker.write_text('keep')
        with self.assertRaisesRegex((ValueError, FileExistsError), 'unknown|unowned|existing'):
            self.export()
        self.assertEqual(marker.read_text(), 'keep')

    def test_changed_gaussian_mean_encoder_or_policy_is_rejected_before_encoding(self):
        # Catches attaching an unrelated posterior to the current model.
        for change in ['weight', 'encoder', 'policy']:
            with self.subTest(change=change):
                model = ToyEncoder()
                if change == 'weight':
                    model.weight[0, 0] = 4.
                elif change == 'encoder':
                    model.initial_hash = 'other-encoder'
                else:
                    model.policy = dict(model.policy, pooling='other')
                with self.assertRaisesRegex(ValueError, 'mean weight|encoder|policy'):
                    self.export(model)
                self.assertEqual(model.captured, 0)

    def test_ids_text_and_canonical_hash_are_validated_without_deduplication(self):
        # Catches duplicate identities or accepting a source hash which describes another text.
        export_rows = self.exporter().export_rows
        cases = [[dict(row_id='a', text='x'), dict(row_id='a', text='y')],
                 [dict(row_id='a', text='x', canonical_text_sha256='incorrect')],
                 [dict(row_id=1, text='x')], [dict(row_id='a', text=2)], []]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, 'row|text|hash|empty'):
                export_rows(ToyEncoder(), self.gaussian, rows, self.output)
        self.rows[1]['text'] = 'first'
        self.export()
        self.assertEqual(len(np.load(self.output / 'mean.npy')), 3)

    def test_smoke_is_explicit_and_default_exports_all_rows(self):
        # Catches accidental default caps and silently promoting smoke output to full output.
        self.export(smoke_max_rows=1)
        self.assertEqual(np.load(self.output / 'mean.npy').shape, (1, 3))
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertEqual(summary['scope'], 'smoke_only')
        with self.assertRaisesRegex(ValueError, 'configuration|binding|request'):
            self.export(ToyEncoder())

    def test_file_api_binds_source_bytes_and_cli_accepts_metadata_json_prompt_file(self):
        # Catches ignored JSONL/source bindings and newline-stripped role prompts.
        from embedding_export.__main__ import main
        from embedding_export.exporter import export_file
        source = self.root / 'rows.jsonl'
        source.write_text(''.join(json.dumps(row) + '\n' for row in self.rows))
        prompt = self.root / 'prompt.txt'
        prompt.write_text('DOCUMENT:\n ')
        metadata = self.root / 'metadata.json'
        metadata.write_text(json.dumps({'task': 'retrieval', 'source_files': {}}))
        with patch('standalone.models.ModelPath', return_value=ToyEncoder()):
            main(['--input-jsonl', str(source), '--gaussian-dir', str(self.gaussian),
                  '--model', 'gte', '--output', str(self.output), '--cache-dir', str(self.root / 'cache'),
                  '--device', 'cpu', '--offline', '--role', 'corpus', '--prompt-file', str(prompt),
                  '--source-metadata-json', str(metadata), '--chunk-size', '2', '--physical-batch', '1'])
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertEqual(summary['policy']['prompt'], 'DOCUMENT:\n ')
        self.assertEqual(summary['source_metadata']['input_jsonl_sha256'],
                         __import__('hashlib').sha256(source.read_bytes()).hexdigest())
        source.write_text(source.read_text() + '\n')
        with patch('standalone.models.ModelPath', return_value=ToyEncoder()):
            with self.assertRaisesRegex(ValueError, 'request|binding|configuration'):
                export_file(source, self.gaussian, self.output, model_name='gte',
                            cache_dir=self.root / 'cache', device='cpu', offline=True,
                            prompt='DOCUMENT:\n ', role='corpus', source_metadata={'task': 'retrieval'},
                            chunk_size=2, physical_batch=1)

    def test_declared_source_modification_during_inference_prevents_sealing(self):
        # Catches a task/protocol file changing after its initial hash check.
        source = self.root / 'task.json'
        source.write_text('{"labels": [1]}')
        expected = __import__('hashlib').sha256(source.read_bytes()).hexdigest()
        class SourceChanger(ToyEncoder):
            def capture(self, texts):
                result = super().capture(texts)
                source.write_text('{"labels": [0]}')
                return result
        with self.assertRaisesRegex(ValueError, 'source checksum'):
            self.export(SourceChanger(), source_metadata={'source_files': {str(source): expected}})
        self.assertFalse((self.output / 'manifest.json').exists())

    def test_nonfinite_source_center_and_negative_native_variance_fail(self):
        # Catches accepting native arrays from the wrong stage or invalid covariance contraction.
        class WrongCenter(ToyEncoder):
            def capture(self, texts):
                f, actual = super().capture(texts)
                return f, actual + .1
        class NegativeVariance(ToyEncoder):
            def diagonal(self, feature, variance):
                return torch.tensor([0., -.1, 0.], dtype=torch.float64)
        for model in [WrongCenter(), NegativeVariance()]:
            with self.subTest(model=type(model).__name__), self.assertRaisesRegex(ValueError, 'center|variance'):
                self.export(model)


class TinyGTE(ToyEncoder):
    """Full residual/LN/token-mean/L2 path with tiny real tensors."""
    def __init__(self, *, cancellation=False):
        super().__init__()
        self.constants = dict(bias=torch.tensor([1.e8] * 3 if cancellation else [.1, -.2, .3], dtype=torch.float64),
                              gamma=torch.tensor([1., .8, 1.2], dtype=torch.float64),
                              beta=torch.tensor([.2, .1, -.1], dtype=torch.float64), eps=1.e-5)

    def on_device(self, feature):
        return {k: v.to(self.device) for k, v in feature.items()}

    def feature(self, text):
        n = int(text)
        generator = torch.Generator().manual_seed(n)
        return dict(H=torch.randn(n, 2, generator=generator, dtype=torch.float64),
                    R=torch.randn(n, 3, generator=generator, dtype=torch.float64),
                    mask=torch.ones(n, dtype=torch.float64))

    def capture(self, texts):
        self.captured += len(texts)
        fs = [self.feature(text) for text in texts]
        return fs, torch.stack([self.forward(f)[1] for f in fs])

    def forward(self, feature):
        from standalone.math_gte import split_forward
        return split_forward(self.weight, feature, self.constants)

    def diagonal(self, feature, variance):
        from standalone.math_paths import gte_diagonal
        return gte_diagonal(self.weight, feature, self.constants, variance)


class PrecisionTests(ExportFixture):
    def test_fp32_option_keeps_fp64_means_and_audits_fixed_plus_longest_references(self):
        # Catches omitting the longest row, lowering mean precision, or losing token correlations.
        from standalone.math_gte import split_forward
        self.rows = [dict(row_id=str(i), text=text) for i, text in enumerate(['2', '7', '3', '4', '5'])]
        model = TinyGTE()
        from embedding_export.exporter import export_rows
        export_rows(model, self.gaussian, self.rows, self.output, physical_batch=2,
                    chunk_size=128, gte_variance_dtype='float32')
        mean = np.load(self.output / 'mean.npy')
        variance = np.load(self.output / 'variance.npy')
        self.assertEqual(mean.dtype, np.float64)
        self.assertEqual(variance.dtype, np.float64)
        for i, row in enumerate(self.rows):
            f = model.feature(row['text'])
            jac = torch.autograd.functional.jacobian(lambda w: split_forward(w, f, model.constants)[1], model.weight)
            expected = jac.square().sum((1, 2)).numpy()
            np.testing.assert_array_equal(mean[i], model.forward(f)[1].numpy())
            np.testing.assert_allclose(variance[i], expected, rtol=5e-6, atol=1e-12)
        audit = json.loads((self.output / 'chunks/000000000/audit.json').read_text())['variance_precision']
        self.assertEqual(audit['selected_compute_dtype'], 'float32')
        self.assertFalse(audit['fallback_to_float64'])
        self.assertEqual([r['position'] for r in audit['reference_checks']], [0, 1, 2, 4])
        self.assertEqual([r['tokens'] for r in audit['reference_checks']], [2, 7, 3, 5])
        self.assertTrue(all(r['passed'] for r in audit['reference_checks']))
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertEqual(summary['variance_precision']['float32_chunks'], 1)
        self.assertEqual(summary['variance_precision']['float64_fallback_chunks'], 0)

    def test_failed_reference_falls_back_to_whole_original_fp64_chunk(self):
        # Catches publishing low precision values after a reference tolerance failure.
        self.rows = [dict(row_id='a', text='2'), dict(row_id='b', text='5')]
        model = TinyGTE(cancellation=True)
        from embedding_export.exporter import export_rows
        export_rows(model, self.gaussian, self.rows, self.output, physical_batch=1,
                    gte_variance_dtype='float32')
        values = np.load(self.output / 'variance.npy')
        for i, row in enumerate(self.rows):
            expected = model.diagonal(model.feature(row['text']), torch.ones((3, 2), dtype=torch.float64))
            np.testing.assert_array_equal(values[i], expected.numpy())
        audit = json.loads((self.output / 'chunks/000000000/audit.json').read_text())['variance_precision']
        self.assertTrue(audit['fallback_to_float64'])
        self.assertEqual(audit['selected_compute_dtype'], 'float64')
        self.assertIn('reference_tolerance', audit['fallback_reasons'])
        self.assertEqual(model.captured, 4)

    def test_negative_float32_result_falls_back_and_tf32_setting_is_restored(self):
        # Fault injection is necessary to deterministically exercise rare roundoff negatives.
        from embedding_export import precision
        core = precision.gte_diagonal
        def negative(*args, **kwargs):
            value = core(*args, **kwargs)
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            value[0] = -abs(value[0])
            return value
        self.rows = [dict(row_id='a', text='2')]
        model = TinyGTE()
        previous = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            with patch.object(precision, 'gte_diagonal', side_effect=negative):
                self.exporter().export_rows(model, self.gaussian, self.rows, self.output,
                                            gte_variance_dtype='float32')
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous
        expected = model.diagonal(model.feature('2'), torch.ones((3, 2), dtype=torch.float64))
        np.testing.assert_array_equal(np.load(self.output / 'variance.npy')[0], expected.numpy())
        audit = json.loads((self.output / 'chunks/000000000/audit.json').read_text())['variance_precision']
        self.assertIn('negative_or_nonfinite_float32_variance', audit['fallback_reasons'])

    def test_precision_request_is_bound_and_invalid_dtype_is_rejected(self):
        # Catches reusing float32 output as if computed with the float64 default.
        model = TinyGTE()
        self.rows = [dict(row_id='a', text='2')]
        self.exporter().export_rows(model, self.gaussian, self.rows, self.output, gte_variance_dtype='float32')
        with self.assertRaisesRegex(ValueError, 'request|binding|configuration'):
            self.exporter().export_rows(TinyGTE(), self.gaussian, self.rows, self.output)
        with self.assertRaisesRegex(ValueError, 'dtype'):
            self.exporter().export_rows(TinyGTE(), self.gaussian, self.rows, self.root / 'other',
                                        gte_variance_dtype='float16')


if __name__ == '__main__':
    unittest.main()
