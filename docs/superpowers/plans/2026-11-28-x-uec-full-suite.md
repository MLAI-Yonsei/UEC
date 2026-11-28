# X-UEC Full Suite Implementation Plan

> **For agentic workers:** Use the explicit parallel task ownership below and verify each interface before integration.

**Goal:** Create complete probabilistic evaluation inputs and run GPA/CAIA + UEC across the 23 requested MTEB task names.

**Architecture:** Keep the validated alignment/uncertainty producers unchanged. Add a reusable extraction package, pinned MTEB dataset exporter, covariance-preserving UEC bridge, and resumable orchestration and scoring commands.

**Tech Stack:** Existing Python 3.11 environment; NumPy 2.3.5, PyTorch 2.6.0, MTEB 1.38.9, datasets 2.21.0.

**Spec:** `docs/superpowers/specs/2026-11-28-x-uec-full-suite-design.md`

## Global Constraints

- No changes to validated `caia.py`, `covariance_ops.py`, or `standalone/` producer bytes.
- All bulk data on `/data1` or `/data2`; preserve other GPU jobs and BaRA.
- Full official subset/split coverage by default; smoke limits explicit and separately recorded.
- Reuse the existing encoder/Gaussian/maps; no evaluation-label parameter selection.
- Preserve raw text identity, role IDs, qrels, STS gold, classification support trials, and uncertainty-fit exclusions.

## Review Focus

- Task names can expand to hundreds of language/split shards; totals and unfinished shards must stay visible.
- Duplicate text under different IDs or language pairs must reuse computation without merging evaluation identities.
- Changed prompt, model, Gaussian, source, or runtime cannot reuse a stale chunk.
- Native dimensions differ, and transported covariance is singular/full; no diagonal-only shortcut.
- Large retrieval corpora require bounded input preparation and query/document scoring, including equal-score tie handling.

### Task 1: Dataset export — owner suite_data

Files: `x_uec/tools/suite_data.py`, `x_uec/test_suite_data.py`.

- [ ] Test the exact 23-name registry and official subset/split enumeration.
- [ ] Watch tests fail, implement pinned MTEB exports preserving relationships and support draws.
- [ ] Verify incremental per-task preparation and transparent failed/unfinished states.

### Task 2: Separate extraction — owner embedding_export

Files: `x_uec/embedding_export/`, `x_uec/test_embedding_export.py`.

- [ ] Test Gaussian/model/prompt binding and independent row IDs before implementation.
- [ ] Implement arbitrary JSONL extraction using fitted Gaussian, validated final path, chunk sealing and resume.
- [ ] Verify CPU tests and three-model GPU smoke with original encoder center checks.

### Task 3: UEC bridge — owner uec_bridge

Files: `x_uec/tools/uec_bridge.py`, `x_uec/test_uec_bridge.py`.

- [ ] Test unequal dimensions, trace weighting, deterministic Gaussian normalization, and literal dense final score.
- [ ] Implement preparation, cached query terms, score blocks and matched STS pair scoring.
- [ ] Verify nonuniform/uniform/one-hot, dtype/ID rejection and bounded working memory.

### Task 4: End-to-end pipeline — owner root

Files: `x_uec/tools/run_uec_suite.py`, helper evaluation/pool modules as needed, tests; dispatch from `exp_mteb/run_uec.py`.

- [ ] Test exact-text/prompt inference pooling without losing original IDs or roles.
- [ ] Implement incremental prepare/extract/evaluate and strict provenance-bound resume.
- [ ] Connect retrieval top-k blocks, STS pairs, fixed-support classification and baseline conditions.
- [ ] Verify tiny complete runs, resume/source drift rejection and existing regression suites.
- [ ] Generate real six-task complete inputs first, then continue the requested official 23-task coverage without shrinking the scope.

### Task 5: Deliver and audit — owner root

- [ ] Review the integrated branch and fix material findings with regression coverage.
- [ ] Document the real input layout, extraction code path, execution commands and method differences.
- [ ] Record actual per-shard counts/results and unfinished or inaccessible data explicitly.
- [ ] Publish reviewed code to the already authorized X-UEC branch and report actual completion state.
