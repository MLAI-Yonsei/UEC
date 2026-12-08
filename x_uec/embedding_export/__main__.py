"""Export fresh native mean and variance arrays for arbitrary ordered text rows."""
import argparse
import json
from pathlib import Path

from .exporter import export_file


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-jsonl', type=Path, required=True, help='JSONL rows with row_id and text')
    parser.add_argument('--gaussian-dir', type=Path, required=True, help='Existing sealed fitted v3 Gaussian folder')
    parser.add_argument('--model', dest='model_name', choices=['qwen', 'harrier', 'gte'], required=True)
    parser.add_argument('--output', type=Path, required=True, help='One model/role output folder under /data1 or /data2')
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--offline', action='store_true')
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument('--prompt', help='Exact role prompt, including whitespace; default uses Gaussian fit prompt')
    prompts.add_argument('--prompt-file', type=Path, help='UTF-8 file containing exact role prompt, without stripping')
    parser.add_argument('--role', default='texts')
    parser.add_argument('--source-metadata-json', '--source-metadata', dest='source_metadata', type=Path, help='JSON object; source_files maps paths to expected SHA256s')
    parser.add_argument('--physical-batch', type=int, default=8)
    parser.add_argument('--chunk-size', type=int, default=128)
    parser.add_argument('--qwen-attention', choices=['sdpa', 'flash_attention_2'], default='sdpa')
    parser.add_argument('--gte-variance-dtype', choices=['float64', 'float32'], default='float64',
                        help='GTE variance compute only: opt-in float32 uses sampled FP64 checks and whole-chunk fallback')
    parser.add_argument('--smoke-max-rows', type=int, help='Explicit smoke-only prefix; default exports every input row')
    args = vars(parser.parse_args(argv))
    prompt_file = args.pop('prompt_file')
    if prompt_file is not None:
        args['prompt'] = prompt_file.read_text(encoding='utf8')
    source_metadata = args['source_metadata']
    if source_metadata is not None:
        args['source_metadata'] = json.loads(source_metadata.read_text(encoding='utf8'))
    result = export_file(**args)
    print(json.dumps(result['metadata'], indent=2))


if __name__ == '__main__':
    main()
