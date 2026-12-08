"""Run native Harrier classification with an audited probability-AUROC supplement."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import run_individual as baseline


def supplement_output(folder):
    folder = Path(folder)
    return folder if folder.name == 'probability_auroc' else folder / 'probability_auroc'


def create_invocation(folder):
    directory=supplement_output(folder)/('invocation-'+str(time.time_ns()))
    directory.mkdir(parents=True,exist_ok=False)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', nargs='+', choices=baseline.CLASSIFICATION_TASKS,
                        default=baseline.CLASSIFICATION_TASKS)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--output_folder', default='results/harrier-23-auroc-20261208')
    args = parser.parse_args()
    baseline.configure_storage()
    output = create_invocation(baseline.data_path(args.output_folder, 'output_folder'))
    from classification_auroc import METRIC_PROTOCOL, observe_native_auroc

    output.mkdir(parents=True, exist_ok=True)
    protocol = {**METRIC_PROTOCOL, 'tasks': args.tasks,
                'requested_dtype': 'auto', 'batch_size': args.batch_size,
                'languages_and_splits': 'all native subsets/splits; paper reporting filters separately',
                'source_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (Path(__file__), Path(__file__).with_name('classification_auroc.py'),
                                 Path(baseline.__file__))}}
    (output / 'auroc_protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    original_argv = sys.argv
    try:
        sys.argv = [str(baseline.__file__), '--tasks', *args.tasks,
                    '--batch_size', str(args.batch_size), '--encoder_profile', 'auto',
                    '--output_folder', str(output)]
        with observe_native_auroc(output / 'prediction_audit'):
            baseline.main()
    finally:
        sys.argv = original_argv


if __name__ == '__main__':
    main()
