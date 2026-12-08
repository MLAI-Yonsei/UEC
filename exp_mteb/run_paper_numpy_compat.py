"""Retry the selected Swiss task with an explicit datasets/NumPy copy shim."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import run_paper


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks',nargs='+',default=['SwissJudgementClassification'])
    parser.add_argument('--gpu_uuid',required=True)
    parser.add_argument('--output_folder',required=True)
    args=parser.parse_args()
    if args.tasks!=['SwissJudgementClassification']:
        parser.error('This compatibility retry is scoped to SwissJudgementClassification')
    os.environ['CUDA_VISIBLE_DEVICES']=args.gpu_uuid
    from datasets_numpy_compat import allow_dataset_array_copy
    root=Path(args.output_folder).resolve()
    before=set(root.rglob('request.json')) if root.exists() else set()
    original_argv=sys.argv
    audit={}
    try:
        sys.argv=[str(Path(run_paper.__file__)),'--tasks',*args.tasks,
                  '--gpu_uuid',args.gpu_uuid,'--output_folder',str(root)]
        with allow_dataset_array_copy() as audit:
            run_paper.main()
    finally:
        sys.argv=original_argv
        for request_file in set(root.rglob('request.json'))-before:
            request=json.loads(request_file.read_text())
            request['runtime_compatibility']=dict(
                kind='datasets 2.19 NumPy 2 copy semantics',
                behavior='formatter np.array(copy=False) -> copy=None; no sampling or row changes',
                versions_unchanged=True,**audit)
            for source in [Path(__file__),Path(__file__).with_name('datasets_numpy_compat.py')]:
                relative=source.relative_to(run_paper.native.PROJECT_ROOT)
                request['source_sha256'][str(relative)]=hashlib.sha256(source.read_bytes()).hexdigest()
                destination=request_file.parent/'source_snapshot'/relative
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,destination)
            run_paper.write_request(request_file,request)


if __name__=='__main__': main()
