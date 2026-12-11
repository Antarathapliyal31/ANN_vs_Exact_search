Which retrieval metric predicts Llama's answers? 1,000 eval questions x 7 configurations

1) Configuration level (7 configurations): correlation with answer accuracy

| Metric | r with EM | r with F1 |
|---|---|---|
| strict@5 | 0.799 | 0.800 |
| answer@5 | 0.957 | 0.974 |

2) Question level (7,000 question-configuration pairs), 95% CI over questions

| Metric | r with EM [CI] | r with F1 [CI] |
|---|---|---|
| strict@5 | 0.261 [0.213, 0.31] | 0.329 [0.279, 0.379] |
| answer@5 | 0.329 [0.296, 0.361] | 0.414 [0.372, 0.453] |
| answer@5 minus strict@5 | +0.067 [0.024, 0.11] | +0.084 [0.038, 0.129] |

3) Llama's accuracy in each retrieval situation (all pairs pooled)

| Situation | Pairs | Share | EM [95% CI] | F1 |
|---|---|---|---|---|
| gold in top 5 | 4,641 | 66.3% | 55.5% [52.3–58.8] | 69.3% |
| answer only (gold missing, answer present) | 1,383 | 19.8% | 43.8% [38.1–49.1] | 56.4% |
| neither (no passage has the answer) | 976 | 13.9% | 5.4% [2.6–8.2] | 14.0% |

Per configuration:

| Config | strict@5 | answer@5 | EM | F1 |
|---|---|---|---|---|
| exact_top200_rows | 0.671 | 0.866 | 0.473 | 0.600 |
| exact_top200_fuse20_rows | 0.699 | 0.891 | 0.481 | 0.615 |
| hnsw_M32_efc200_ef10_rows | 0.615 | 0.800 | 0.432 | 0.552 |
| hnsw_M32_efc200_ef32_fuse10_rows | 0.667 | 0.855 | 0.455 | 0.582 |
| hnsw_M32_efc200_ef64_fuse10_rows | 0.680 | 0.867 | 0.463 | 0.593 |
| hnsw_M32_efc200_ef128_fuse20_rows | 0.686 | 0.883 | 0.469 | 0.599 |
| exact_top200_rr50_rows | 0.623 | 0.862 | 0.461 | 0.590 |
