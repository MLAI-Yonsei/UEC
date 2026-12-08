# Classification

Harrier-0.6B; values ×100; dtype auto → BF16; explicit subset/split; dynamic 512/16384/64000000 policy.

| Dataset | Subset | Split | Accuracy | macro F1 | weighted F1 |
|---|---|---|---:|---:|---:|
| FinancialPhrasebankClassification | default | train | 95.2076 | 94.3469 | 95.1944 |
| SwissJudgementClassification | fr | test | 77.0654 | 69.7802 | 78.8615 |
| PoemSentimentClassification | default | test | 83.6538 | 79.4205 | 84.0941 |
| MassiveIntentClassification | en | validation | 79.9410 | 75.1007 | 78.1357 |
| TweetTopicSingleClassification | default | test_2021 | 78.6178 | 62.5580 | 79.8558 |
| Avg. (equal dataset weights) | — | — | 82.8971 | 76.2413 | 83.2283 |

Paper AUROC: unconfirmed. Actual supports/classes/probabilities are saved per trial; this table does not substitute another metric.
