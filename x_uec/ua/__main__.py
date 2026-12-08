"""Portable UA fitting and Gaussian fusion/paired scoring; no encoder loading."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .artifacts import load_native_bundle, read_json, sha256, write_json
from .pipeline import (_positive_integer, _profile, fit_alignment, load_alignment,
                       prepare_bundle, score_native_pairs)


def _policy_args(parser):
    parser.add_argument('--profile', choices=('main', 'paper'), default='main')
    parser.add_argument('--temperature', type=float)
    parser.add_argument('--beta', type=float)


def _record(output, data, alignment, policy, files, **extra):
    manifest = dict(state='complete', native_manifest_sha256=data['manifest_sha256'],
                    alignment_manifest_sha256=alignment['manifest_sha256'],
                    map_checksum=alignment['manifest']['map_checksum'], policy=policy,
                    context=data['context'],
                    normalization='mean / norm; covariance / norm_squared',
                    files={name: dict(path=name, sha256=sha256(output/name)) for name in files}, **extra)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('fit', help='Fit GPA initialization and Notion UA on fixed training Gaussians')
    fit.add_argument('--input-manifest', type=Path, required=True)
    fit.add_argument('--output', type=Path, required=True)
    fit.add_argument('--solver', type=Path, help='JSON with mean_gpa/uncertainty solver sections')
    fit.add_argument('--device', default='cpu')
    for name in ('transform', 'score-pairs'):
        command = commands.add_parser(name)
        command.add_argument('--input-manifest', type=Path, required=True)
        command.add_argument('--alignment', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--chunk-size', type=int, default=128)
        _policy_args(command)
        if name == 'score-pairs':
            command.add_argument('--pairs', type=Path, required=True, help='N x 2 integer NPY in evaluation row order')
    args = parser.parse_args(argv)
    try:
        if args.command == 'fit':
            fitted = fit_alignment(args.input_manifest, args.output,
                                    solver=None if args.solver is None else read_json(args.solver), device=args.device)
            print(json.dumps(dict(state='complete', output=str(fitted['folder']),
                                  termination=fitted['manifest']['ua_termination']['termination_reason'])))
            return
        chunk = _positive_integer(args.chunk_size, 'chunk-size')
        policy = _profile(args.profile, args.temperature, args.beta)
        data = load_native_bundle(args.input_manifest, purpose='evaluation')
        aligned = load_alignment(args.alignment)
        # Verify identity and policy before creating a new output directory.
        prepare_bundle(data, aligned, rows=slice(0, 1), profile=args.profile, temperature=args.temperature)
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        if args.command == 'transform':
            n = len(data['means'][data['model_order'][0]])
            dim = next(iter(aligned['maps'].values())).shape[1]
            mean = np.lib.format.open_memmap(output/'mean.npy', mode='w+', dtype=np.float64, shape=(n, dim))
            alpha = np.lib.format.open_memmap(output/'alpha.npy', mode='w+', dtype=np.float64, shape=(n, len(data['model_order'])))
            for start in range(0, n, chunk):
                rows = slice(start, start+chunk)
                bundle = prepare_bundle(data, aligned, rows=rows, profile=args.profile, temperature=args.temperature)
                mean[rows], alpha[rows] = bundle['fused_mean'], bundle['alpha']
            mean.flush(); alpha.flush()
            np.save(output/'ids.npy', data['ids'][data['model_order'][0]], allow_pickle=False)
            record = _record(output, data, aligned, policy, ['mean.npy', 'alpha.npy', 'ids.npy'],
                              feature_stage='uec_fused_mean', covariance='retained implicitly in original native factors and accepted maps')
        else:
            pairs_digest = sha256(args.pairs)
            pairs = np.load(args.pairs, allow_pickle=False)
            if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu':
                raise ValueError('pairs must be an N x 2 integer array')
            values = score_native_pairs(args.input_manifest, args.alignment, pairs[:, 0], pairs[:, 1],
                                         profile=args.profile, temperature=args.temperature, beta=args.beta, chunk_size=chunk)
            for name, value in values.items():
                np.save(output/(name+'.npy'), value, allow_pickle=False)
            if sha256(args.pairs) != pairs_digest:
                raise ValueError('pair input changed during scoring')
            record = _record(output, data, aligned, policy, [name+'.npy' for name in values],
                              pairs_sha256=pairs_digest, count=len(pairs))
        checked = load_native_bundle(args.input_manifest, purpose='evaluation')
        if checked['manifest_sha256'] != data['manifest_sha256'] or load_alignment(args.alignment)['manifest_sha256'] != aligned['manifest_sha256']:
            write_json(output/'status.json', dict(state='invalid', reason='source changed during computation'))
            raise ValueError('source changed during computation')
        write_json(output/'manifest.json', record)
        print(json.dumps(dict(state='complete', output=str(output), manifest=str(output/'manifest.json'))))
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
