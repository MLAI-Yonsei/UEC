# Retrieval

Harrier-0.6B; values ×100; dtype auto → BF16; explicit subset/split; dynamic 512/16384/64000000 policy.

| Dataset | Subset | Split | nDCG@10 | Recall@100 | AUC@10 (nAUC,max) |
|---|---|---|---:|---:|---:|
| SCIDOCS | default | test | 23.6510 | 54.1030 | 34.3509 |
| LegalBenchCorporateLobbying | default | test | 94.4560 | 100.0000 | 44.3470 |
| BelebeleRetrieval | eng_Latn-eng_Latn | test | 96.3090 | 99.6670 | 82.2546 |
| WikipediaRetrievalMultilingual | en | test | 92.6080 | 99.8670 | 53.3433 |
| StackOverflowQA | default | test | 93.7710 | 99.2480 | 87.1822 |
| Avg. (equal dataset weights) | — | — | 80.1590 | 90.5770 | 60.2956 |
