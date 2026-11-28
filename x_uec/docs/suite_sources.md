# Evaluation sources

The evaluation dataset selection is the original UEC selection, plus exactly
three medical datasets: MedicalQARetrieval, NFCorpus, and BIOSSES. The original
selection is defined by `exp_mteb/run_uec.py` and `exp_mteb/cache.py` at commit
`19841edb5a6d18c2dc9231a1e96b23ec10ea2a04`. Both define the same five retrieval,
five classification, and ten STS tasks. The original runner constructs MTEB
without a language filter and passes `eval_splits=None`; therefore all official
language subsets and evaluation splits are retained. This agrees with the
paper's [Tables 1–3 and Appendix B.4](https://arxiv.org/html/2507.20718v3).

The frozen [registry](../tools/suite_registry.json) records every dataset
revision, auxiliary Wikipedia corpus/qrels revision, language subset, evaluation
split, task transformation source checksum, and prompt. It follows MTEB 1.38.9,
which is the version pinned by the original repository requirements. Source
preparation uses the existing reproduction runtime, datasets 2.21.0; the original
repository requirements list datasets 2.19.0. Each task receipt records the
actual runtime versions and dataset fingerprints.

| Task | Subsets | Official evaluation splits | Units |
| --- | ---: | --- | ---: |
| SCIDOCS | 1 | test | 1 |
| LegalBenchCorporateLobbying | 1 | test | 1 |
| BelebeleRetrieval | 376 | test | 376 |
| WikipediaRetrievalMultilingual | 16 | test | 16 |
| StackOverflowQA | 1 | test | 1 |
| FinancialPhrasebankClassification | 1 | train | 1 |
| SwissJudgementClassification | 3 | test | 3 |
| PoemSentimentClassification | 1 | validation, test | 2 |
| MassiveIntentClassification | 51 | validation, test | 102 |
| TweetTopicSingleClassification | 1 | test_2021 | 1 |
| STSBenchmark | 1 | test | 1 |
| FinParaSTS | 1 | validation, test | 2 |
| SICK-R | 1 | test | 1 |
| STS22.v2 | 18 | test | 18 |
| SemRel24STS | 12 | test | 12 |
| STS12 | 1 | test | 1 |
| STS13 | 1 | test | 1 |
| STS14 | 1 | test | 1 |
| STS15 | 1 | test | 1 |
| STS17 | 11 | test | 11 |
| MedicalQARetrieval | 1 | test | 1 |
| NFCorpus | 1 | test | 1 |
| BIOSSES | 1 | test | 1 |
| Total | | | 556 |

Each unit is exported as `tasks/TASK/SUBSET/SPLIT/task.json`, with original
evaluation identities, labels, relevance grades, pair order, exact text hashes,
and canonical text hashes. Classification exports the union of the support rows
used by the official ten trials, eight examples per class, and every evaluation
row. The shuffled index array is retained, and seed 42 is reset before every
trial, matching the native MTEB evaluator. Regenerated Poem and Tweet test labels,
support indices, and trial positions match the frozen exploratory reference.

Official MTEB transformations are retained, including Swiss test stratified
subsampling, FinPara's seeded 1,000-pair selection per split, STS22.v2's empty-text
filtering, and Wikipedia's title omission and 0.5-grade omission. Retrieval
queries without judgments are filtered as in the official loader.
FinancialPhrasebank uses its official train split for evaluation and draws its
support trials from that same split, following the original task definition.

Two loader details are made explicit. The upstream default retrieval loader
ignores its metadata revision; the adapter supplies the frozen revision to each
dataset call. Belebele's upstream query IDs enumerate a Python set, so their
numbering varies across processes; the adapter assigns IDs by first occurrence
while preserving all query texts, corpus texts, and relevance relationships.
Corpus preparation matches the actual MTEB `corpus_to_str` boundary: dictionary
documents use title plus one space plus text followed by whitespace stripping;
documents already represented as strings pass through unchanged, including the
leading space produced by the default loader when a title is empty. The older
six-task pilot's separately frozen stripping protocol remains unchanged.

Source export does not remove overlaps with uncertainty fitting or alignment
training. The original UEC evaluation runner has no overlap-removal step, and the
paper describes no such step. Any analysis that removes overlaps must report a
separate evaluation population. The earlier six-task exploratory export remains
unchanged and is distinct from this complete official selection.

Original file SHA256 checksums at the commit above:

```
exp_mteb/run_uec.py 99ee2e5379d6b3e686644c17d30b16fdf6c81948f998144905e3bcb39e47fe60
exp_mteb/cache.py   84c14759942c175cf6abdc8c789b613cdbf2fdfd4685f5a6bf2c3ced80a0ce09
requirements.txt    db382436dad8a90ce56aed5a52b62d4281ddaa6a57a18237e062d343aceed447
```
