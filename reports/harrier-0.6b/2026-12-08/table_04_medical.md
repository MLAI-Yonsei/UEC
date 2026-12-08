# Medical retrieval

Harrier-0.6B; values ×100; dtype auto → BF16; explicit subset/split; dynamic 512/16384/64000000 policy.

| Dataset | Subset | Split | nDCG@10 | Recall@100 | AUC@10 (nAUC,max) |
|---|---|---|---:|---:|---:|
| MedicalQARetrieval | default | test | 73.9270 | 97.0700 | 27.3889 |
| NFCorpus | default | test | 37.3920 | 33.9910 | 50.3371 |

# BIOSSES

Harrier-0.6B; values ×100; dtype auto → BF16; explicit subset/split; dynamic 512/16384/64000000 policy.

| Dataset | Subset | Split | Spearman |
|---|---|---|---:|
| BIOSSES | default | test | 88.0135 |
