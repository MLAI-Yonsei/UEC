# Text → native mean and variance

This independent inference command takes arbitrary ordered text and an **existing
fitted v3 frozen-teacher Gaussian**. It freshly computes both the native mean and
native diagonal output variance through the same accepted final encoder path and
final L2 normalization. It does not fit a Gaussian or change encoder weights.
Use it after the standalone preparation has produced `models/MODEL/gaussian/`.

From the repository's `x_uec` directory:

```bash
python -m embedding_export \
  --input-jsonl /data2/experiment/queries.jsonl \
  --gaussian-dir /data2/xuec-full/models/qwen/gaussian \
  --model qwen \
  --output /data2/experiment/encoded/queries/qwen \
  --cache-dir /data2/claire/.cache/huggingface/hub \
  --device cuda:0 --offline \
  --role queries \
  --prompt $'Instruct: Retrieve relevant documents\nQuery: ' \
  --source-metadata-json /data2/experiment/queries-source.json
```

At the repository root, `python -m x_uec.embedding_export` is equivalent. Replace
paths with your own writable `/data1` or `/data2` locations. `--cache-dir` points to
the Hugging Face hub cache containing the pinned snapshots. Omit `--offline` only
when downloading missing pinned public assets is intended. Python 3.11 and the
versions in [the legacy profile](../../requirements/legacy-x-uec.txt) match the fitted reference
runtime. Use a project virtual environment on `/data1` or `/data2`; install with
`PIP_CACHE_DIR=/data1/claire/cache/pip python -m pip install -r ../requirements/legacy-x-uec.txt`
from the `x_uec` directory. The former export-specific file is consolidated into
this legacy profile with all seven required versions unchanged.

Each JSONL line has `row_id` (a unique nonempty string) and `text` (a string):

```json
{"row_id":"query:0042","text":"What is the native output variance?"}
```

Additional row fields are retained. A provided `canonical_text_sha256` must match
NFC normalization and CRLF/CR → LF normalization, with no whitespace stripping.
Input order and repeated text are retained. Distinct query/document roles should
use separate calls and output folders, so IDs can be independently preserved.
The caller keeps task relations such as qrels, classification labels, and STS
pair indices; this module never deduplicates, reorders, filters, or reconstructs
those relations. If a caller deliberately pools repeated texts, it must preserve
and verify the full occurrence-to-pool mapping when assembling task arrays.

`--prompt` is exact, including whitespace. Use `--prompt ''` for the empty
document prompt. `--prompt-file` reads an exact UTF-8 prompt without stripping a
trailing newline. Omitting both retains the Gaussian fitting prompt. The output
records the original fitting policy, actual task-role prompt, and whether those
prompts differ. Every other encoder policy field must match the Gaussian fit,
including revision, tokenizer, pooling, sequence length, dtype, attention backend,
and package versions. This can intentionally reject CPU reuse of a Gaussian
fitted with a different GPU dtype. The encoder parameter hash, asset hashes, and
saved final mean weight must match as well.

An optional source metadata JSON object can bind task/protocol/registry sources:

```json
{
  "task": "ExampleRetrieval",
  "role": "queries",
  "source_files": {
    "/data2/experiment/task.json": "expected SHA256",
    "/data2/experiment/protocol.json": "expected SHA256"
  }
}
```

Every declared source file is verified before and after inference. The JSONL's
exact file hash is always added automatically. Preserve all source files and the
fitted Gaussian for reproducibility and any later resume. This module hashes the
complete source metadata, ordered text/ID records, Gaussian manifest and files,
encoder assets/policy, device, batch/chunk settings, and implementation sources.

The output contains:

- `mean.npy` and `variance.npy`: FP64 arrays shaped `(number_of_rows, native_dim)`.
- `mean_ids.npy` and `variance_ids.npy`: independently written ordered string IDs;
  each is checked against the selected source rows.
- `rows.jsonl`: ordered original rows with validated canonical text hashes.
- `summary.json`, `request.json`, and `manifest.json`: stage, policy, source,
  Gaussian, center-error, and checksum records.
- `chunks/`: independently sealed native mean/variance chunks retained for resume.

The variance is `diag(J diag(variance_teacher) Jᵀ)` through the complete frozen
final path, pooling and L2 normalization, in each model's native coordinates.
The mean is the normalized FP64 reconstructed path, checked for every row against
the actual encoder output (absolute tolerance `1e-3` for Qwen and `1e-5` for
Harrier/GTE). Nonfinite means, nonunit means, negative/nonfinite variances,
identity mismatches, or changed sources prevent sealing the final output.

Re-run the identical command after interruption. Verified sealed chunks are
reused, an incomplete owned chunk is recomputed, and a completed export is
verified without re-encoding. Batch/chunk/prompt/source/code changes require a
new output folder. Unknown output files are preserved and rejected for manual
review; this command does not archive or delete them. Concurrent writers to the
same output folder fail. Final aggregate files can be rebuilt from sealed chunks
if their initial write was interrupted before the final manifest existed.

There is no default row cap. `--smoke-max-rows N` explicitly exports only the
first N rows and records `scope: smoke_only`. Use a separate output folder for a
full run. Default physical batch is 8 and sealed chunk size is 128; both can be
chosen explicitly. Peak feature memory is limited to a physical batch and chunk
arrays, with final arrays assembled using disk-backed NumPy memmaps. Bulk output,
cache, and temporary paths are restricted to `/data1` or `/data2`.

## Optional GTE variance compute precision

The default `--gte-variance-dtype float64` retains the original computation.
For a new output folder, `--gte-variance-dtype float32` evaluates the **same
unchanged GTE diagonal formula** using FP32 weight/features/constants/parameter
variance with TF32 explicitly disabled. Encoder capture and reconstructed means
retain their original fitting-compatible precision; saved means and variances
remain FP64 arrays. Qwen and Harrier retain their original FP64 variance path.
This option does not assert bit identity with FP64 variances.

Each chunk checks FP64 references at the first, middle, last, and first
longest-token row, removing duplicate positions. The fixed componentwise rule is
`abs(candidate-reference) <= 1e-12 + 5e-6 * abs(reference)`. Every candidate must
also be finite and nonnegative. A failed reference or invalid candidate causes
the **entire chunk** to be captured and computed again with the original FP64
path. No variance is clipped and no tolerance is relaxed. These sampled checks
establish agreement on the recorded reference rows; they do not assert an error
bound for every unsampled row.

Chunk `audit.json` records the tested local positions and token lengths, maximum
absolute/relative errors, pass/fail decisions, TF32 setting, selected compute
dtype, and fallback reasons. `summary.json` retains those records with chunk
start offsets and counts FP32/fallback chunks. The option is bound into the
immutable request. The implementation retains one CPU feature candidate for the
longest row, in addition to the current physical batch, rather than retaining a
whole chunk of token features. TF32 settings are restored after each candidate
calculation. Use a separate output folder when changing this option.

## Python API

```python
from embedding_export import export_file, export_rows

manifest = export_file(
    input_jsonl, gaussian_dir, output,
    model_name="qwen", cache_dir=cache_dir, device="cuda:0",
    offline=True, prompt="", role="corpus",
    physical_batch=8, chunk_size=128, qwen_attention="sdpa",
    source_metadata={"task": "ExampleRetrieval", "source_files": {}},
    smoke_max_rows=None, gte_variance_dtype="float64",
)
```

`export_rows(model, gaussian_dir, rows, output, *, prompt=None, role="texts",
source_metadata=None, physical_batch=8, chunk_size=128, smoke_max_rows=None,
gte_variance_dtype="float64")`
accepts an already loaded `standalone.models.ModelPath`. Its weights and encoder
policy must still match the fitted Gaussian. This supports many role/page calls
without repeatedly loading the same public encoder. The per-call prompt is
applied to a copied `model.spec` and restored afterward.

## Dependency closure

The runnable source is this entire package **plus** these unchanged sibling
modules; copying only `exporter.py` is insufficient:

```text
embedding_export/{__init__.py,__main__.py,exporter.py,precision.py}
standalone/{__init__.py,models.py,storage.py,math_qwen.py,math_paths.py,math_gte.py}
```

No imports from experiment directories, old cache indexes, alignment maps,
`caia.py`, or `covariance_ops.py` are needed. The CLI does not import curvature
fitting, standalone data preparation, or benchmark download logic. The referenced
Gaussian folder must retain all files listed in its original sealed manifest.

Run the CPU behavioral tests from repository root:

```bash
PYTHONPATH=x_uec python -m unittest x_uec.test_embedding_export -v
```

These tests use a small real linear/L2 computation instead of downloading a
transformer. They exercise mathematical values, independent IDs, role prompts,
source binding, invalid Gaussian rejection, interruption recovery, corruption
rejection, and unknown-output preservation. Actual model inference requires the
pinned public weights and a fitting-compatible runtime.
