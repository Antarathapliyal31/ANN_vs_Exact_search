LLM judge: claude-haiku-5-5 | 1,000 eval questions | Llama 3.1 8B answers from answer.py

| Config | EM [95% CI] | Judge accuracy [95% CI] | Δ judge vs exact_top200_rows [CI] | EM misses the judge accepted |
|---|---|---|---|---|
| exact_top200_rows | 0.473 [0.442–0.505] | 0.682 [0.653–0.710] | +0.000 [+0.000, +0.000] | 209 of 527 |
| hnsw_M32_efc200_ef128_fuse20_rows | 0.469 [0.438–0.501] | 0.682 [0.653–0.711] | +0.000 [-0.019, +0.019] | 213 of 531 |
