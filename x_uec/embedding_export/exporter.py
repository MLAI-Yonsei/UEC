"""Fresh final-path means and native diagonal variances from a fitted v3 Gaussian.

Only inference and frozen-path covariance contraction occur here. The accepted
standalone producer and its numerical modules are imported without modification.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import unicodedata

import numpy as np
import torch

try:  # Supports both PYTHONPATH=x_uec and python -m x_uec.embedding_export.
    from ..standalone.storage import safe_file, seal, sha, verify, write_json
except ImportError:
    from standalone.storage import safe_file, seal, sha, verify, write_json

ARRAY_NAMES = ('mean.npy', 'variance.npy', 'mean_ids.npy', 'variance_ids.npy')
CHUNK_NAMES = {*ARRAY_NAMES, 'audit.json', 'manifest.json'}
OUTPUT_NAMES = {*ARRAY_NAMES, 'request.json', 'rows.jsonl', 'summary.json', 'manifest.json', 'chunks', '.export.lock'}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()


def canonical_text_sha256(text):
    return hashlib.sha256(unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n')).encode('utf8')).hexdigest()


def data_path(path):
    """Resolve bulk paths before opening them; a /data symlink into /home fails."""
    path = Path(path).expanduser().resolve()
    if not any(path.is_relative_to(root) for root in (Path('/data1'), Path('/data2'))):
        raise ValueError('bulk output/cache/temp paths must resolve under /data1 or /data2: ' + str(path))
    return path


def producer_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ['embedding_export/__init__.py', 'embedding_export/__main__.py', 'embedding_export/exporter.py', 'embedding_export/precision.py',
             'standalone/__init__.py', 'standalone/models.py', 'standalone/storage.py',
             'standalone/math_qwen.py', 'standalone/math_paths.py', 'standalone/math_gte.py']
    return {name: sha(root / name) for name in names}


def _checked_rows(rows):
    rows = json.loads(json.dumps(list(rows), ensure_ascii=False, allow_nan=False))
    if not rows:
        raise ValueError('empty row input')
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('row_id'), str) or not row['row_id']:
            raise ValueError('row_id must be a nonempty string')
        if row['row_id'] in seen:
            raise ValueError('duplicate row_id: ' + row['row_id'])
        seen.add(row['row_id'])
        if not isinstance(row.get('text'), str):
            raise ValueError('row text must be a string')
        canonical = canonical_text_sha256(row['text'])
        if row.get('canonical_text_sha256', canonical) != canonical:
            raise ValueError('canonical text hash mismatch for row ' + row['row_id'])
        row['canonical_text_sha256'] = canonical
    return rows


def _verify_sources(metadata):
    files = metadata.get('source_files', {})
    if not isinstance(files, dict):
        raise ValueError('source_files must map file paths to SHA256 values')
    for path, expected in files.items():
        if not isinstance(path, str) or not isinstance(expected, str) or sha(path) != expected:
            raise ValueError('source checksum mismatch: ' + str(path))


def _gaussian(model, folder):
    folder = Path(folder).resolve()
    record = verify(folder)
    for name in ('mean_weight.npy', 'variance_teacher.npy', 'summary.json'):
        if name not in record['files']:
            raise ValueError('Gaussian is missing sealed ' + name)
    metadata = record['metadata']
    policy = metadata['policy']
    if metadata['encoder_hash'] != model.initial_hash or model.parameter_hash() != model.initial_hash:
        raise ValueError('Gaussian encoder hash mismatch')
    if metadata.get('asset_hashes') != model.asset_hashes:
        raise ValueError('Gaussian encoder asset hashes mismatch')
    # The task prompt is applied only AFTER this complete fitting-policy check.
    if policy != model.policy:
        raise ValueError('Gaussian fitting encoder policy mismatch (dtype/backend/revision/versions/pooling)')
    summary = json.loads((folder / 'summary.json').read_text())
    if summary.get('policy') != policy or not summary.get('parameter_gaussian_fitted_here') or 'v3' not in summary.get('method', ''):
        raise ValueError('Gaussian is not a verified fitted v3 source')
    mean = np.load(folder / 'mean_weight.npy', allow_pickle=False)
    variance = np.load(folder / 'variance_teacher.npy', allow_pickle=False)
    weight = model.weight.detach().double().cpu().numpy()
    if mean.dtype != np.float64 or not np.array_equal(mean, weight):
        raise ValueError('Gaussian mean weight differs from frozen encoder final weight')
    if variance.dtype != np.float64 or variance.shape != weight.shape or not np.isfinite(variance).all() or (variance < 0).any():
        raise ValueError('invalid fitted parameter variance')
    binding = dict(path=str(folder), manifest_sha256=sha(folder / 'manifest.json'),
                   files=record['files'], metadata=metadata)
    return torch.as_tensor(variance, dtype=torch.float64, device=model.device), binding


def _unknown(folder, allowed):
    for path in folder.iterdir():
        if path.name not in allowed or path.is_symlink():
            raise ValueError('unknown or unowned output preserved: ' + str(path))


@contextmanager
def _ownership(output, request, rows):
    """The immutable request owns named artifacts; a nonempty foreign folder fails."""
    output.mkdir(parents=True, exist_ok=True)
    if not (output / 'request.json').exists() and any(output.iterdir()):
        raise ValueError('existing unowned output directory preserved: ' + str(output))
    _unknown(output, OUTPUT_NAMES)
    lock = output / '.export.lock'
    with lock.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('embedding export already running: ' + str(output)) from exc
        try:
            request_file = output / 'request.json'
            if request_file.exists():
                if json.loads(request_file.read_text()) != request:
                    raise ValueError('embedding export request/configuration binding changed')
                if sha(output / 'rows.jsonl') != request['rows_jsonl_sha256']:
                    raise ValueError('embedding export row sidecar checksum mismatch')
            else:
                # Write exact ordered rows before the ownership marker. A process
                # interrupted here leaves an unowned directory for manual review.
                (output / 'rows.jsonl').write_text(_rows_text(rows), encoding='utf8')
                write_json(request_file, request)
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _rows_text(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows)


def _validate_arrays(mean, variance, mean_ids, variance_ids, rows, dimension):
    shape = (len(rows), dimension)
    ids = np.asarray([row['row_id'] for row in rows])
    if mean.shape != shape or variance.shape != shape or mean.dtype != np.float64 or variance.dtype != np.float64:
        raise ValueError('native mean/variance shape or FP64 dtype mismatch')
    if not np.array_equal(mean_ids, ids) or not np.array_equal(variance_ids, ids):
        raise ValueError('independent native mean/variance row IDs mismatch')
    if not np.isfinite(mean).all() or np.max(np.abs(np.linalg.norm(mean, axis=1) - 1)) > 1e-5:
        raise ValueError('native mean finite/unit-norm contract mismatch')
    if not np.isfinite(variance).all() or (variance < 0).any():
        raise ValueError('invalid native output variance')


def _load_arrays(folder, rows, dimension):
    arrays = [np.load(folder / name, mmap_mode='r', allow_pickle=False) for name in ARRAY_NAMES]
    _validate_arrays(*arrays, rows, dimension)
    return arrays


@torch.no_grad()
def _encode_chunk(model, parameter_variance, rows, physical_batch, gte_variance_dtype='float64'):
    from .precision import GTEChunkPrecision
    precision = GTEChunkPrecision(model, parameter_variance, len(rows)) if model.name == 'gte' and gte_variance_dtype == 'float32' else None
    means, variances = [], []
    worst = 0.
    for begin in range(0, len(rows), physical_batch):
        selected = rows[begin:begin + physical_batch]
        features, actual = model.capture([row['text'] for row in selected])
        if len(features) != len(selected) or tuple(actual.shape) != (len(selected), model.policy['native_dim']):
            raise ValueError('encoder capture row count or dimension mismatch')
        for index, feature in enumerate(features):
            _, mean = model.forward(feature)
            variance = (precision.evaluate(begin + index, feature) if precision is not None
                        else model.diagonal(feature, parameter_variance))
            mean = mean.detach().double().cpu()
            variance = variance.detach().double().cpu()
            error = float((mean - actual[index].detach().double().cpu()).abs().max())
            if not np.isfinite(error) or error > (1e-3 if model.name == 'qwen' else 1e-5):
                raise ValueError('final-path/encoder center mismatch ' + model.name)
            worst = max(worst, error)
            means.append(mean.numpy())
            variances.append(variance.numpy())
    precision_audit = (precision.finish() if precision is not None else
                       dict(requested_compute_dtype=gte_variance_dtype if model.name == 'gte' else 'float64',
                            selected_compute_dtype='float64', fallback_to_float64=False,
                            fallback_reasons=[], reference_checks=[]))
    if precision_audit['fallback_to_float64']:
        mean, variance, audit = _encode_chunk(model, parameter_variance, rows, physical_batch, 'float64')
        audit['variance_precision'] = precision_audit
        audit['attempted_center_checks'] = 2 * len(rows)
        return mean, variance, audit
    mean, variance = np.asarray(means, dtype=np.float64), np.asarray(variances, dtype=np.float64)
    ids = np.asarray([row['row_id'] for row in rows])
    _validate_arrays(mean, variance, ids, ids.copy(), rows, model.policy['native_dim'])
    return mean, variance, dict(center_checks=len(rows), max_encoder_center_abs_error=worst,
                                variance_precision=precision_audit)


def export_rows(model, gaussian_dir, rows, output, *, prompt=None, role='texts', source_metadata=None,
                physical_batch=8, chunk_size=128, smoke_max_rows=None, gte_variance_dtype='float64'):
    """Export ordered rows through one frozen encoder and an already fitted Gaussian.

    ``model`` follows unchanged ``standalone.models.ModelPath``. ``prompt=None``
    uses its validated fitting prompt; any explicit string (including ``''``)
    declares a task-role override. Source metadata may contain ``source_files``
    mapping paths to expected hashes; these are verified before and after export.
    """
    if gte_variance_dtype not in ('float64', 'float32'):
        raise ValueError('gte_variance_dtype must be float64 or float32')
    if not isinstance(role, str) or not role:
        raise ValueError('role must be a nonempty string')
    if prompt is not None and not isinstance(prompt, str):
        raise ValueError('prompt must be a string or None')
    if type(physical_batch) is not int or physical_batch < 1 or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('physical_batch and chunk_size must be positive integers')
    if smoke_max_rows is not None and (type(smoke_max_rows) is not int or smoke_max_rows < 1):
        raise ValueError('smoke_max_rows must be a positive explicit integer')
    all_rows = _checked_rows(rows)
    selected = all_rows if smoke_max_rows is None else all_rows[:smoke_max_rows]
    metadata = json.loads(json.dumps(source_metadata or {}, allow_nan=False))
    if not isinstance(metadata, dict):
        raise ValueError('source_metadata must be an object')
    _verify_sources(metadata)
    output = data_path(output)
    parameter_variance, gaussian = _gaussian(model, gaussian_dir)
    runtime_prompt = model.policy['prompt'] if prompt is None else prompt
    policy = dict(model.policy, prompt=runtime_prompt)
    request = dict(schema_version=1, model=model.name, encoder_hash=model.initial_hash,
                   asset_hashes=model.asset_hashes, policy=policy, gaussian=gaussian,
                   role=role, prompt_override_explicit=prompt is not None, source_metadata=metadata,
                   physical_batch=physical_batch, chunk_size=chunk_size, smoke_max_rows=smoke_max_rows,
                   gte_variance_dtype=gte_variance_dtype,
                   device=str(model.device), source_rows=len(all_rows), selected_rows=len(selected),
                   all_rows_sha256=fingerprint(all_rows), producer=producer_hashes(),
                   rows_jsonl_sha256=hashlib.sha256(_rows_text(selected).encode('utf8')).hexdigest())
    binding = fingerprint(request)
    dimension = model.policy['native_dim']
    start = time.perf_counter()
    original_spec = model.spec
    model.spec = dict(original_spec, prompt=runtime_prompt)
    try:
        with _ownership(output, request, selected):
            chunks = output / 'chunks'
            chunks.mkdir(exist_ok=True)
            expected_chunks = {f'{begin:09d}' for begin in range(0, len(selected), chunk_size)}
            _unknown(chunks, expected_chunks)
            audits, manifests = [], []
            complete = (output / 'manifest.json').exists()
            if complete:
                saved = verify(output)
                if saved['metadata'].get('request_sha256') != binding:
                    raise ValueError('completed embedding export request binding changed')
                _load_arrays(output, selected, dimension)
            for begin in range(0, len(selected), chunk_size):
                batch = selected[begin:begin + chunk_size]
                folder = chunks / f'{begin:09d}'
                chunk_metadata = dict(request_sha256=binding, begin=begin, end=begin + len(batch), rows_sha256=fingerprint(batch))
                if folder.exists():
                    if not folder.is_dir():
                        raise ValueError('unknown chunk output preserved: ' + str(folder))
                    _unknown(folder, CHUNK_NAMES)
                else:
                    if complete:
                        raise ValueError('completed embedding export is missing a chunk')
                    folder.mkdir()
                if (folder / 'manifest.json').exists():
                    chunk_record = verify(folder)
                    if chunk_record['metadata'] != chunk_metadata:
                        raise ValueError('chunk request/row configuration changed')
                    _load_arrays(folder, batch, dimension)
                    audit = json.loads((folder / 'audit.json').read_text())
                else:
                    if complete:
                        raise ValueError('completed embedding export has an unsealed chunk')
                    # Only known files under our unchanged ownership marker can
                    # be replaced after an interrupted, unsealed chunk write.
                    mean, variance, audit = _encode_chunk(model, parameter_variance, batch, physical_batch, gte_variance_dtype)
                    np.save(folder / 'mean.npy', mean)
                    np.save(folder / 'variance.npy', variance)
                    np.save(folder / 'mean_ids.npy', np.asarray([r['row_id'] for r in batch]))
                    np.save(folder / 'variance_ids.npy', np.asarray([r['row_id'] for r in batch]))
                    write_json(folder / 'audit.json', audit)
                    seal(folder, list(ARRAY_NAMES) + ['audit.json'], chunk_metadata)
                    print('EMBEDDING EXPORT', model.name, role, begin + len(batch), len(selected), flush=True)
                if audit.get('center_checks') != len(batch) or not np.isfinite(audit.get('max_encoder_center_abs_error', float('nan'))):
                    raise ValueError('chunk encoder center audit mismatch')
                audits.append(audit)
                manifests.append(str((folder / 'manifest.json').relative_to(output)))
            model.verify_unchanged()
            if producer_hashes() != request['producer']:
                raise ValueError('embedding export producer source changed during inference')
            if verify(gaussian_dir) != dict(metadata=gaussian['metadata'], files=gaussian['files']) or sha(Path(gaussian_dir) / 'manifest.json') != gaussian['manifest_sha256']:
                raise ValueError('fitted Gaussian source changed during inference')
            _verify_sources(metadata)
            if complete:
                return saved
            # Final memmaps keep peak memory proportional to a chunk. Unsealed
            # owned aggregate files may be rebuilt from verified sealed chunks.
            shape = (len(selected), dimension)
            mean = np.lib.format.open_memmap(output / 'mean.npy', mode='w+', dtype=np.float64, shape=shape)
            variance = np.lib.format.open_memmap(output / 'variance.npy', mode='w+', dtype=np.float64, shape=shape)
            mean_ids, variance_ids = [], []
            for begin in range(0, len(selected), chunk_size):
                batch = selected[begin:begin + chunk_size]
                values = _load_arrays(chunks / f'{begin:09d}', batch, dimension)
                mean[begin:begin + len(batch)] = values[0]
                variance[begin:begin + len(batch)] = values[1]
                mean_ids.extend(values[2].tolist())
                variance_ids.extend(values[3].tolist())
            mean.flush()
            variance.flush()
            np.save(output / 'mean_ids.npy', np.asarray(mean_ids))
            np.save(output / 'variance_ids.npy', np.asarray(variance_ids))
            _load_arrays(output, selected, dimension)
            precision_chunks = [dict(begin=begin, **audit['variance_precision'])
                                for begin, audit in zip(range(0, len(selected), chunk_size), audits)]
            precision_summary = dict(requested_gte_variance_dtype=gte_variance_dtype,
                float32_chunks=sum(a['selected_compute_dtype'] == 'float32' for a in precision_chunks),
                float64_fallback_chunks=sum(a['fallback_to_float64'] for a in precision_chunks),
                float64_bit_identity_asserted=model.name != 'gte' or gte_variance_dtype == 'float64',
                mean_compute_dtype='float64', output_array_dtype='float64',
                formula=('unchanged standalone.math_paths.gte_diagonal; TF32 disabled for opt-in float32' if model.name == 'gte'
                         else 'unchanged model-native float64 final-path diagonal'),
                chunks=precision_chunks)
            summary = dict(model=model.name, observations=len(selected), source_observations=len(all_rows),
                           native_output_dim=dimension, role=role, policy=policy, gaussian_policy=model.policy,
                           role_prompt_differs_from_fit=runtime_prompt != model.policy['prompt'],
                           prompt_override_explicit=prompt is not None, source_metadata=metadata,
                           mean_variance_same_final_stage=True, output_stage='FP64 frozen final-path mean; native diagonal after L2; compute precision audited',
                           variance_precision=precision_summary,
                           native_variance='diag(J diag(variance_teacher) J^T) through final path and L2',
                           uncertainty_source='already_fitted_frozen_teacher_v3', parameter_gaussian_refitted=False,
                           encoder_hash_before=model.initial_hash, encoder_hash_after=model.parameter_hash(),
                           asset_hashes=model.asset_hashes, gaussian_manifest_sha256=gaussian['manifest_sha256'],
                           gaussian_path=gaussian['path'], gaussian_mean_weight_sha256=gaussian['files']['mean_weight.npy'],
                           gaussian_variance_teacher_sha256=gaussian['files']['variance_teacher.npy'],
                           center_checks=sum(a['center_checks'] for a in audits),
                           max_encoder_center_abs_error=max(a['max_encoder_center_abs_error'] for a in audits),
                           scope='full_input' if smoke_max_rows is None else 'smoke_only',
                           request_sha256=binding, seconds=time.perf_counter() - start)
            write_json(output / 'summary.json', summary)
            return seal(output, list(ARRAY_NAMES) + ['request.json', 'rows.jsonl', 'summary.json'] + manifests,
                        dict(schema_version=1, request_sha256=binding, model=model.name, role=role,
                             observations=len(selected), mean_variance_same_final_stage=True))
    finally:
        model.spec = original_spec


def export_file(input_jsonl, gaussian_dir, output, *, model_name, cache_dir, device,
                offline=False, prompt=None, role='texts', physical_batch=8, chunk_size=128,
                qwen_attention='sdpa', source_metadata=None, smoke_max_rows=None, gte_variance_dtype='float64'):
    """Load one pinned public encoder, bind a JSONL source, and export without fitting."""
    cache = data_path(cache_dir)
    output = data_path(output)
    temp = data_path('/data1/claire/tmp')
    cache.mkdir(parents=True, exist_ok=True)
    temp.mkdir(parents=True, exist_ok=True)
    os.environ.update(HF_HOME=str(cache), HF_HUB_CACHE=str(cache), HUGGINGFACE_HUB_CACHE=str(cache),
                      XDG_CACHE_HOME=str(cache / 'xdg'), TORCH_HOME=str(cache / 'torch'), TMPDIR=str(temp),
                      HF_HUB_OFFLINE='1' if offline else '0', TRANSFORMERS_OFFLINE='1' if offline else '0',
                      TOKENIZERS_PARALLELISM='false')
    source = Path(input_jsonl).resolve()
    source_hash = sha(source)
    with source.open(encoding='utf8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    metadata = dict(source_metadata or {})
    files = dict(metadata.get('source_files', {}))
    if str(source) in files and files[str(source)] != source_hash:
        raise ValueError('declared input JSONL source checksum mismatch')
    files[str(source)] = source_hash
    metadata.update(input_jsonl_path=str(source), input_jsonl_sha256=source_hash, source_files=files)
    try:
        from ..standalone.models import ModelPath
    except ImportError:
        from standalone.models import ModelPath
    model = ModelPath(model_name, cache, device=device, offline=offline, qwen_attention=qwen_attention)
    return export_rows(model, gaussian_dir, rows, output, prompt=prompt, role=role,
                       source_metadata=metadata, physical_batch=physical_batch,
                       chunk_size=chunk_size, smoke_max_rows=smoke_max_rows, gte_variance_dtype=gte_variance_dtype)
