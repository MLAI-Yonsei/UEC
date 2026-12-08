"""Portable input provenance and accepted-map boundaries for Notion UA."""
import importlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


def pipeline():
    source = Path(__file__).resolve().parents[1] / 'x_uec/ua/pipeline.py'
    assert source.exists(), 'Portable UA pipeline is missing'
    return importlib.import_module('x_uec.ua.pipeline')


def model_info(names):
    return {name: dict(model_id='test/'+name, revision='fixed-test-revision', adapter_id='none',
                        tokenizer_id='test/tokenizer', tokenizer_revision='fixed-tokenizer', tokenizer_state_sha256='5'*64,
                        encoder_state_sha256='1'*64, posterior_sha256='2'*64, producer_sha256='3'*64)
            for name in names}


def native_context(names, purpose, role=None, split='test'):
    return dict(task='synthetic', subset='default', split=split, dataset_revision='fixed-source',
                role=('alignment' if purpose=='alignment_fit' else 'sentences') if role is None else role,
                source_sha256='4'*64,
                encoding={name: dict(pooling='last_token',actual_dtype='float64',max_length=512,prompt_sha256='6'*64)
                          for name in names})


def write_inputs(tmp_path, purpose='alignment_fit', occurrences=None, role=None, split='test'):
    module = pipeline()
    rng = np.random.default_rng(32)
    x = rng.normal(size=(10, 3)); x /= np.linalg.norm(x, axis=1, keepdims=True)
    means = {'reference': x, 'jina_nano': x[:, [1, 2, 0]].copy()}
    variance = {name: np.full_like(value, .1) for name, value in means.items()}
    ids = {name: np.array([f'observation-{i}' for i in range(10)]) for name in means}
    info = model_info(means)
    path = module.write_native_bundle(tmp_path/'native', means, variance, ids, ids, info,
                                      purpose=purpose,
                                      context=native_context(means,purpose,role,split),
                                      occurrence_indices=(np.arange(10) if occurrences is None else occurrences)
                                      if purpose=='alignment_fit' else None)
    return path, info


def test_bundle_preserves_occurrence_frequency_and_mmap_input_order(tmp_path):
    module = pipeline()
    occurrences = np.array([0, 0, 2, 1, 7, 9])
    path, _ = write_inputs(tmp_path, occurrences=occurrences)
    bundle = module.load_native_bundle(path, purpose='alignment_fit')
    np.testing.assert_array_equal(bundle['occurrence_indices'], occurrences)
    assert isinstance(bundle['means']['reference'], np.memmap)
    assert not bundle['means']['reference'].flags.writeable


def test_bundle_detects_mutated_variances(tmp_path):
    module = pipeline()
    path, _ = write_inputs(tmp_path)
    manifest = json.loads(path.read_text())
    variance = path.parent / manifest['arrays']['reference']['variance']['path']
    values = np.load(variance, allow_pickle=False); values[0, 0] += 1
    np.save(variance, values, allow_pickle=False)
    with pytest.raises(ValueError, match='checksum|hash'):
        module.load_native_bundle(path)


def test_independent_mean_variance_ids_cannot_be_swapped(tmp_path):
    module = pipeline()
    means = {'a': np.eye(2), 'b': np.eye(2)}
    variance = {name: np.ones((2, 2)) for name in means}
    ids = {name: np.array(['first', 'second']) for name in means}
    info = model_info(means)
    with pytest.raises(ValueError, match='ID|order'):
        module.write_native_bundle(tmp_path/'bad', means, variance, ids,
                                    {name: value[::-1] for name, value in ids.items()}, info,
                                    purpose='alignment_fit', context=native_context(means,'alignment_fit'),
                                    occurrence_indices=np.arange(2))


def test_alignment_rejects_evaluation_inputs(tmp_path):
    module = pipeline()
    path, _ = write_inputs(tmp_path, purpose='evaluation')
    with pytest.raises(ValueError, match='alignment_fit|purpose'):
        module.fit_alignment(path, tmp_path/'maps')


def test_completed_fit_is_bound_to_input_and_reusable_for_new_roles(tmp_path):
    module = pipeline()
    fit_path, _ = write_inputs(tmp_path)
    fitted = module.fit_alignment(fit_path, tmp_path/'maps')
    assert fitted['manifest']['state'] == 'complete'
    assert fitted['manifest']['objective_has_beta'] is False
    assert fitted['manifest']['ua_termination']['converged'] is True
    again = module.fit_alignment(fit_path, tmp_path/'maps')
    np.testing.assert_array_equal(fitted['maps']['jina_nano'], again['maps']['jina_nano'])
    eval_path, _ = write_inputs(tmp_path/'evaluation', purpose='evaluation')
    result = module.score_native_pairs(eval_path, tmp_path/'maps', [0, 0, 3], [1, 1, 4])
    assert result['score'].shape == (3,)
    assert result['score'][0] == result['score'][1]
    np.testing.assert_allclose(result['score'], result['dot_mean'])  # main beta=0
    query, _ = write_inputs(tmp_path/'query',purpose='evaluation',role='query')
    document, _ = write_inputs(tmp_path/'document',purpose='evaluation',role='document')
    chunks = list(module.iter_score_blocks(module.load_native_bundle(query), module.load_native_bundle(document),
                                           fitted, query_block=4, document_block=6))
    assembled = np.empty((10, 10))
    for qs, ds, values in chunks:
        assembled[qs, ds] = values['score']
    np.testing.assert_allclose(result['score'], assembled[[0, 0, 3], [1, 1, 4]])


def test_unconverged_fit_cannot_produce_an_accepted_map(tmp_path):
    module = pipeline()
    path, _ = write_inputs(tmp_path)
    with pytest.raises(RuntimeError, match='converg'):
        module.fit_alignment(path, tmp_path/'maps', solver={'mean_gpa': {'max_sweeps': 0}})
    assert not (tmp_path/'maps/manifest.json').exists()


@pytest.mark.parametrize('field,value',[('adapter_id','classification'),('tokenizer_revision','other'),('posterior_sha256','8'*64)])
def test_different_task_adapter_or_posterior_cannot_reuse_fitted_maps(tmp_path,field,value):
    module = pipeline()
    path, _ = write_inputs(tmp_path)
    fitted = module.fit_alignment(path, tmp_path/'maps')
    evaluation, _ = write_inputs(tmp_path/'evaluation', purpose='evaluation')
    meta = json.loads(evaluation.read_text())
    meta['models']['jina_nano'][field] = value
    evaluation.write_text(json.dumps(meta))
    data = module.load_native_bundle(evaluation)
    with pytest.raises(ValueError, match='model|posterior|identity'):
        module.prepare_bundle(data, fitted)
    with pytest.raises(ValueError, match='model|posterior|identity'):
        module.score_native_pairs(evaluation, tmp_path/'maps', [], [])


def test_cli_fit_transform_and_pairs_record_exact_policy_and_inputs(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'x_uec/ua/__main__.py'
    assert source.exists(), 'Portable UA CLI is missing'
    native, _ = write_inputs(tmp_path)
    output = tmp_path/'maps'
    def run(*args):
        result = subprocess.run([sys.executable, '-m', 'x_uec.ua', *map(str, args)],
                                capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    assert run('fit', '--input-manifest', native, '--output', output)['state']=='complete'
    evaluation, _ = write_inputs(tmp_path/'evaluation', purpose='evaluation')
    features = tmp_path/'features'
    run('transform', '--input-manifest', evaluation, '--alignment', output, '--output', features,
        '--profile', 'paper', '--chunk-size', 4)
    info = json.loads((features/'manifest.json').read_text())
    assert info['policy']['coefficient_policy']=='paper_trace'
    assert info['policy']['temperature']==1.8
    assert info['feature_stage']=='uec_fused_mean'
    np.testing.assert_allclose(np.linalg.norm(np.load(features/'mean.npy'), axis=1), 1)
    np.save(tmp_path/'pairs.npy', np.array([[0,1],[0,1],[2,4]]))
    scored = tmp_path/'scores'
    run('score-pairs', '--input-manifest', evaluation, '--alignment', output, '--pairs', tmp_path/'pairs.npy',
        '--output', scored)
    meta = json.loads((scored/'manifest.json').read_text())
    assert meta['policy']['beta']==0
    assert meta['policy']['score_policy']=='main_linear'
    assert len(meta['alignment_manifest_sha256'])==64
    np.testing.assert_allclose(np.load(scored/'score.npy'),np.load(scored/'dot_mean.npy'))


def test_cli_completion_marker_is_written_only_after_source_reverification(tmp_path, monkeypatch):
    module = pipeline()
    cli = importlib.import_module('x_uec.ua.__main__')
    fitting, _ = write_inputs(tmp_path)
    module.fit_alignment(fitting, tmp_path/'maps')
    evaluation, _ = write_inputs(tmp_path/'evaluation', purpose='evaluation')
    original = cli.load_native_bundle
    calls = []
    def observe(path, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            assert not (tmp_path/'features/manifest.json').exists(), 'completed before final input verification'
        return original(path, **kwargs)
    monkeypatch.setattr(cli, 'load_native_bundle', observe)
    cli.main(['transform','--input-manifest',str(evaluation),'--alignment',str(tmp_path/'maps'),
              '--output',str(tmp_path/'features')])
    assert (tmp_path/'features/manifest.json').exists()


def test_loading_numeric_gaussians_never_validates_an_entire_corpus_at_once(tmp_path, monkeypatch):
    module = pipeline()
    artifacts = importlib.import_module('x_uec.ua.artifacts')
    native, _ = write_inputs(tmp_path)
    monkeypatch.setattr(artifacts, 'VALIDATION_ROWS', 4, raising=False)
    original = np.linalg.norm
    def bounded(values, *args, **kwargs):
        assert len(values) <= 4, 'whole-corpus normalization temporary'
        return original(values, *args, **kwargs)
    monkeypatch.setattr(np.linalg, 'norm', bounded)
    module.load_native_bundle(native)


def test_aliases_cannot_collide_with_gpa_initialization_filenames(tmp_path):
    module = pipeline()
    native, _ = write_inputs(tmp_path)
    data = module.load_native_bundle(native)
    old, new = tuple(data['models']), ('base__gpa', 'base')
    rename = lambda values: dict(zip(new, (values[m] for m in old)))
    path = module.write_native_bundle(tmp_path/'renamed', rename(data['means']), rename(data['variances']),
                                      rename(data['ids']), rename(data['ids']), rename(data['models']),
                                      purpose='alignment_fit', context=native_context(new,'alignment_fit'),
                                      occurrence_indices=np.arange(10))
    result = module.fit_alignment(path, tmp_path/'maps')
    assert result['manifest']['state']=='complete'
    assert set(result['manifest']['initial_maps']) == set(new)


def test_pair_source_replaced_during_scoring_is_not_published_as_complete(tmp_path, monkeypatch):
    module = pipeline()
    cli = importlib.import_module('x_uec.ua.__main__')
    native, _ = write_inputs(tmp_path)
    module.fit_alignment(native, tmp_path/'maps')
    evaluation, _ = write_inputs(tmp_path/'evaluation', purpose='evaluation')
    pairs = tmp_path/'pairs.npy'; np.save(pairs, np.array([[0,1],[1,2]]))
    original = cli.score_native_pairs
    def replace_during_scoring(*args, **kwargs):
        result = original(*args, **kwargs)
        np.save(pairs, np.array([[4,5],[6,7]]))
        return result
    monkeypatch.setattr(cli, 'score_native_pairs', replace_during_scoring)
    with pytest.raises(SystemExit):
        cli.main(['score-pairs','--input-manifest',str(evaluation),'--alignment',str(tmp_path/'maps'),
                  '--pairs',str(pairs),'--output',str(tmp_path/'scores')])
    assert not (tmp_path/'scores/manifest.json').exists()


def test_retrieval_checks_query_document_roles_and_exact_benchmark_context(tmp_path):
    module = pipeline()
    native, _ = write_inputs(tmp_path)
    accepted = module.fit_alignment(native, tmp_path/'maps')
    evaluation, _ = write_inputs(tmp_path/'evaluation', purpose='evaluation')
    query = module.load_native_bundle(evaluation)
    # Sentence feature pools must not silently be used as retrieval query/corpus.
    with pytest.raises(ValueError, match='role|context'):
        list(module.iter_score_blocks(query, query, accepted))
    query_path,_=write_inputs(tmp_path/'query',purpose='evaluation',role='query')
    document_path,_=write_inputs(tmp_path/'document',purpose='evaluation',role='document',split='validation')
    with pytest.raises(ValueError, match='context'):
        list(module.iter_score_blocks(module.load_native_bundle(query_path),module.load_native_bundle(document_path),accepted))
