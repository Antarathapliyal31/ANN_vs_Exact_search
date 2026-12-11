# ANN vs Exact Search for RAG: Does Faster Retrieval Cost Answer Accuracy?

CS550 Massive Data Mining, final project (Rutgers, Fall 2026)

In a RAG (retrieval-augmented generation) system, an LLM answers a question using a few passages
fetched from a large collection. Fetching them exactly means comparing the question with **every**
passage, which is slow. Approximate nearest neighbor (ANN) indexes such as **HNSW** are hundreds of
times faster but can miss some of the true nearest passages.

This project measures, on Natural Questions over a 2-million-passage Wikipedia corpus:

1. How much retrieval quality HNSW loses compared with exact search, and how much time it saves.
2. Whether a **cross-encoder reranker** (alone, or fused with the embedding score) can recover
   what HNSW loses, and how the size of the reranked candidate pool matters.
3. Whether the differences in retrieval carry over to **the LLM's final answers** (Llama 3.1 8B).

All numbers come with **95% bootstrap confidence intervals**. Comparisons against exact search use
a **paired** bootstrap over the same questions.

---

## Contents

- [Main findings](#main-findings)
- [Key results](#key-results)
- [Figures](#figures)
- [Concepts used in this project](#concepts-used-in-this-project)
- [Experimental setup](#experimental-setup)
- [Repository structure](#repository-structure)
- [How to reproduce everything](#how-to-reproduce-everything)
- [Output files](#output-files)
- [Limitations](#limitations)

---

## Main findings

1. **HNSW is much faster and slightly less accurate.** One query takes 0.09–2 ms with HNSW versus
   42.6 ms with exact search (1 CPU thread). Retrieval quality rises with `efSearch` but stays
   slightly and significantly below exact search even at `efSearch = 512` (−0.3 points strict@5).

2. **A reranker alone mostly hurts on this corpus.** Reranking the top 10 with MiniLM gives
   +0.9 points (not significant). Reranking bigger pools makes things **worse**: −6.1 points with a
   pool of 200. This is a weak-reranker problem, not a rule: the stronger `bge-reranker-v2-m3`
   gets **better** as the pool grows (75.9% strict@5 with 10 passages, 82.0% with 200, against
   67.1% for exact search on the 1,000 eval questions), but costs 232 ms for 10 passages and
   5.9 s for 200.

3. **Score fusion works.** Combining the embedding score with the reranker score (each
   standardized, weight chosen by cross-validation) beats exact search: +3.1 points with a pool
   of 20. Combined with HNSW, `efSearch = 64` + fusion over 10 passages beats exact search
   (+0.9) at **14.7 ms**, about 3× faster than exact search alone.

4. **Reranking cannot recover what HNSW never retrieved.** At very low `efSearch` (10 or 16),
   HNSW + fusion is still significantly below exact search.

5. **The retrieval gains mostly don't carry over to answers.** With Llama 3.1 8B reading the top 5
   passages, fusion's +3 points in retrieval becomes +0.8 exact match, which is not significant.
   HNSW with `efSearch` ≥ 64 plus fusion gives answers statistically equal to exact search.
   Only very low-recall retrieval (HNSW `efSearch = 10`, −4.1 EM) clearly hurts. The **LLM is the
   bottleneck**: an answer string is in the top 5 for 87% of questions, but Llama gets an exact
   match for only 47%. An **LLM judge** (Claude Haiku), which also accepts correct answers worded
   differently, gives the same result: exact search and HNSW `efSearch = 128` + fusion 20 are tied
   at 68.2% (Δ 0.0 [−1.9, +1.9]).

6. **Answer@5 predicts the LLM's answers better than strict gold@5.** Strict gold counts only the
   one annotated passage, but Llama also uses other passages that contain the answer. When the
   gold passage is missing but another top-5 passage has the answer, Llama still gets 43.8% exact
   match (vs 55.5% with the gold passage and 5.4% with no answer passage). This is why reranking
   that lowers strict gold@5 barely changes the answers.

7. **Retrieval time is small next to generation time.** Llama takes a median of about 2 s per
   answer on the Mac, so saving 28 ms of retrieval is about 1.4% of the end-to-end time.

---

## Key results

### Retrieval, all 6,515 questions (MiniLM reranker)

| Configuration | Latency (ms) | Strict@5 | Δ Strict@5 vs exact [95% CI] | Answer@5 |
|---|---:|---:|---|---:|
| Exact search | 42.6 | 66.8% | — | 87.0% |
| HNSW ef=10 | 0.1 | 60.3% | −6.5 [−7.2, −5.8] | 79.5% |
| HNSW ef=64 | 0.3 | 65.4% | −1.4 [−1.7, −1.1] | 85.4% |
| HNSW ef=512 | 2.0 | 66.5% | −0.3 [−0.5, −0.2] | 86.6% |
| Exact + rerank 10 | 57.0 | 67.7% | +0.9 [−0.1, +1.8] | 87.4% |
| Exact + rerank 200 | 328.6 | 60.8% | −6.1 [−7.2, −5.0] | 84.2% |
| Exact + fusion 20 | 66.9 | 70.0% | **+3.1 [+2.4, +3.8]** | 88.7% |
| HNSW ef=32 + fusion 10 | 14.5 | 66.7% | −0.1 [−0.8, +0.6] | 85.3% |
| HNSW ef=64 + fusion 10 | 14.7 | 67.8% | **+0.9 [+0.3, +1.6]** | 86.4% |
| HNSW ef=128 + fusion 20 | 24.8 | 69.0% | **+2.2 [+1.5, +2.9]** | 87.7% |

Full tables: [`results/summary_table_all.md`](results/summary_table_all.md) (all 6,515 questions)
and [`results/summary_table_eval.md`](results/summary_table_eval.md) (the 1,000 eval questions,
including the bge reranker).

### Second reranker, 1,000 eval questions (bge-reranker-base)

| Configuration | Latency (ms) | Strict@5 | Δ vs exact [95% CI] |
|---|---:|---:|---|
| Exact search | 42.6 | 67.1% | — |
| Exact + bge rerank 10 | 127.3 | 70.3% | +3.2 [+1.1, +5.6] |
| Exact + bge rerank 200 | 2185.0 | 18.5% | −48.6 [−51.8, −45.2] (see [Limitations](#limitations)) |
| Exact + bge fusion 10 | 127.3 | **71.1%** | **+4.0 [+2.1, +5.8]** |
| HNSW ef=128 + bge fusion 10 | 85.3 | **70.6%** | **+3.5 [+1.5, +5.5]** |

### Third reranker, 1,000 eval questions (bge-reranker-v2-m3)

| Configuration | Rerank ms | Strict@5, reranker alone | Strict@5, fusion |
|---|---:|---:|---:|
| Exact + v2-m3, pool 10 | 232 | 75.9% | 75.9% |
| Exact + v2-m3, pool 200 | 5,888 | **82.0%** | 82.0% |
| HNSW ef=128 + v2-m3, pool 10 | 232 | 75.3% | 75.3% |
| HNSW ef=128 + v2-m3, pool 100 | 2,601 | 81.5% | 81.5% |

Unlike MiniLM and bge-reranker-base, v2-m3 improves as the pool grows. Fusion adds nothing:
cross-validation picked α = 1 (reranker only) in every fold. Every pool size, with 95% CIs, is in
[`results/summary_table_eval.md`](results/summary_table_eval.md).

### LLM answers, 1,000 eval questions (Llama 3.1 8B, top 5 passages)

| Configuration | Exact match [95% CI] | F1 [95% CI] | Δ EM vs exact [95% CI] |
|---|---|---|---|
| Exact search | 47.3% [44.2–50.5] | 60.0% [57.3–62.7] | — |
| Exact + fusion 20 | 48.1% [44.9–51.2] | 61.5% [58.8–64.0] | +0.8 [−0.9, +2.4] |
| HNSW ef=10 | 43.2% [40.1–46.3] | 55.1% [52.4–57.8] | **−4.1 [−5.5, −2.8]** |
| HNSW ef=32 + fusion 10 | 45.5% [42.3–48.5] | 58.2% [55.4–60.9] | −1.8 [−3.5, −0.1] |
| HNSW ef=64 + fusion 10 | 46.3% [43.0–49.3] | 59.3% [56.4–61.9] | −1.0 [−2.6, +0.7] |
| HNSW ef=128 + fusion 20 | 46.9% [43.8–50.1] | 59.9% [57.1–62.6] | −0.4 [−2.2, +1.3] |
| Exact + MiniLM rerank 50 | 46.1% [42.9–49.2] | 59.0% [56.3–61.8] | −1.2 [−3.3, +0.9] |

Full table: [`results/llm_summary.md`](results/llm_summary.md).

### LLM judge, 1,000 eval questions

Exact match gives 0 to "Steelers" for "Pittsburgh Steelers". `judge.py` re-scores the answers of
the two key configurations with Claude Haiku (answers that are already an exact match count as
correct without asking):

| | Exact match [95% CI] | LLM judge [95% CI] |
|---|---|---|
| Exact search | 47.3% [44.2–50.5] | 68.2% [65.3–71.0] |
| HNSW ef=128 + fusion 20 | 46.9% [43.8–50.1] | 68.2% [65.3–71.1] |
| Paired difference | −0.4 [−2.2, +1.3] | 0.0 [−1.9, +1.9] |

The judge accepted 209 of the 527 answers that exact match rejected for exact search, so exact
match undercounts Llama by about 21 points, but the two configurations stay tied. Full table:
[`results/judge_summary.md`](results/judge_summary.md).

### Which retrieval metric predicts the answers?

On the same 1,000 questions × 7 configurations (7,000 question-configuration pairs):

| | Strict gold@5 | Answer@5 |
|---|---:|---:|
| Correlation with EM across the 7 configurations | 0.80 | **0.96** |
| Correlation with EM per question-configuration pair | 0.26 | **0.33** |

The per-pair difference (answer@5 − strict@5) is +0.067, 95% CI [+0.024, +0.110], bootstrap over
questions, so answer@5 is the significantly better predictor.

| Retrieval situation in the top 5 | Share of pairs | Llama EM [95% CI] |
|---|---:|---|
| Annotated gold passage present | 66.3% | 55.5% [52.3–58.8] |
| Gold missing, another passage contains the answer | 19.8% | 43.8% [38.1–49.1] |
| No passage contains the answer | 13.9% | 5.4% [2.6–8.2] |

Full table: [`results/metric_vs_answers.md`](results/metric_vs_answers.md).

**How to read Δ:** if the confidence interval contains 0, the configuration is statistically
indistinguishable from exact search. If it is entirely above 0, it is significantly better; if
entirely below 0, significantly worse.

---

## Figures

All figures are in [`figures/`](figures/) as PDF (for the paper) and PNG.

**Fig. 5: accuracy vs latency for every configuration (main figure).** The black step line is
the Pareto frontier (no other configuration is both faster and more accurate). Outlined diamonds
use exact search's candidate pool.

![Accuracy vs latency](figures/fig5_accuracy_latency.png)

**Fig. 1: accuracy vs efSearch,** for HNSW alone, + MiniLM rerank (pool 10) and + score fusion
(pool 10). The grey band is exact search's confidence interval.

![Accuracy vs efSearch](figures/fig1_efsearch_accuracy.png)

**Fig. 2: the HNSW sweep.** (a) ANN recall: the fraction of exact search's top-N that HNSW also
returns. (b) Search time per question.

![HNSW sweep](figures/fig2_hnsw_sweep.png)

**Fig. 3: reranking pool size.** The reranker alone gets worse as the pool grows; fusion stays
flat or improves.

![Pool size](figures/fig3_pool_size.png)

**Fig. 4: LLM answers vs exact search.** Paired differences in exact match and F1. Filled dots
are significant, hollow dots are not.

![LLM answers](figures/fig4_llm_answers.png)

---

## Concepts used in this project

**Embedding / dense retrieval.** A model (BGE-small) turns every passage and every question into a
384-number vector. Passages whose vectors point in a similar direction to the question's vector
(high cosine similarity) are retrieved.

**Exact search** (FAISS `IndexFlatIP`). Compare the question vector with all 2 million passage
vectors and return the true top-k. Always correct, but the cost grows linearly with the corpus.

**HNSW** (Hierarchical Navigable Small World, FAISS `IndexHNSWFlat`). A graph where each passage
is linked to its near neighbors, arranged in layers (a few long-range links on top, dense local
links at the bottom). Search starts at the top and greedily walks toward the question, so it
visits only a few thousand passages instead of 2 million. Its knobs:

| Parameter | Meaning | Value here |
|---|---|---|
| `M` | links per passage in the graph | 32 |
| `efConstruction` | how carefully the graph is built | 200 |
| `efSearch` | how many candidates are kept during a search; higher = more accurate, slower | swept 10 to 512 |

(FAISS requires `efSearch` ≥ k, so a pool of 200 needs `efSearch` ≥ 200.)

**ANN recall@N.** The share of exact search's top-N that HNSW also returns. 1.0 means HNSW found
exactly the same passages.

**Cross-encoder reranker.** A model that reads the question and one passage *together* and
outputs a relevance score. It is more accurate per pair than embeddings but much slower, so it is
only applied to a small pool of top candidates. Used here: `cross-encoder/ms-marco-MiniLM-L-6-v2`
(MiniLM, fast), `BAAI/bge-reranker-base` (bigger) and `BAAI/bge-reranker-v2-m3` (strongest, slowest).

**Reranking pool size N.** How many top candidates are passed to the reranker (10 to 200).

**Score fusion.** Instead of trusting only the reranker, combine both signals:

```
fused = α · z(reranker score) + (1 − α) · z(embedding score)
```

`z()` standardizes the scores within each question's pool (mean 0, standard deviation 1) so the
two scales are comparable. α is chosen by 5-fold cross-validation (each question's α is picked on
the other folds) and came out stable at 0.5–0.65. Reciprocal Rank Fusion (RRF, k = 60, no tuning)
was also tried and was within about 1 point.

**Hard negatives.** Passages that look very similar to the right one (found by BM25 keyword
search in DPR) but do not contain the answer. The professor asked for them because a corpus of
gold passages plus random passages is too easy.

**Retrieval metrics** (each at cutoff k):

| Metric | Question it answers |
|---|---|
| **Strict gold@k** (main metric) | Is the *annotated* gold passage (DPR's first positive) in the top k? |
| Lenient gold@k | Is *any* of DPR's positive passages in the top k? |
| **Answer@k** | Does *any* top-k passage contain an answer string? (DPR's standard check: lowercased, punctuation removed, whole-token match) |

**Answer metrics** (SQuAD / NQ standard, after lowercasing and removing punctuation and articles):
**exact match (EM)** = the prediction equals a gold answer; **F1** = word overlap with the best
gold answer.

**Bootstrap confidence intervals.** Resample the questions with replacement many times and
recompute the metric. The middle 95% of those values is the 95% CI. **Paired** bootstrap:
resample the per-question *difference* between a configuration and exact search on the same
questions. This cancels question-to-question variation, so paired intervals are much narrower.

---

## Experimental setup

| Item | Choice |
|---|---|
| Questions | Natural Questions dev set from DPR: all 6,515 questions for retrieval metrics; a fixed random 1,000 (seed 42) for LLM answering and the bge reranker |
| Corpus | 2,000,000 passages of 100 words from DPR's Wikipedia split (21M passages): every gold passage, up to 30 DPR hard negatives per question, ±2 neighboring chunks from the same article as each gold passage, and random Wikipedia passages as filler |
| Embedding model | `BAAI/bge-small-en-v1.5` (384-d), normalized vectors, BGE query instruction on questions |
| Exact search | FAISS `IndexFlatIP`, top 200 |
| ANN | FAISS `IndexHNSWFlat`, M = 32, efConstruction = 200 (built in 4.0 min, 3.62 GB); efSearch ∈ {10, 16, 32, 64, 128, 256, 512} |
| Rerankers | MiniLM-L6 (all questions); bge-reranker-base and bge-reranker-v2-m3 (1,000 eval questions); max 256 tokens |
| LLM judge | Claude Haiku (`claude-haiku-5-5`) via the Anthropic API, on 2 configurations |
| Pools | 10, 20, 50, 100, 200, plus each HNSW run's full list |
| LLM | Llama 3.1 8B via Ollama, temperature 0, max 32 output tokens, context 4096, top 5 passages, short-answer prompt |
| Latency | One question at a time. Search on **1 CPU thread** (exact search is 14.8 ms on 14 threads); reranking on the Apple GPU (MPS); median reported |
| Hardware | Apple M4 Mac, 24 GB RAM |

---

## Repository structure

```
ANN_vs_Exact_search/
├── README.md
├── requirements.txt
├── scripts/
│   ├── check_env.py          Step 1  check that every library works on this machine
│   ├── download_data.sh      Step 2a download NQ dev (with hard negatives) and Wikipedia passages
│   ├── build_corpus.py       Step 2b build the 2M-passage corpus and the question files
│   ├── embed_corpus.py       Step 3  embed all passages with BGE (resumable, chunked)
│   ├── embed_questions.py    Step 4a embed the questions (with the BGE query instruction)
│   ├── exact_search.py       Step 4b exact top-200 for every question + timing
│   ├── hnsw_search.py        Step 5  build HNSW once, sweep efSearch, ANN recall + timing
│   ├── rerank.py             Step 6  cross-encoder scores (cached), reranked pools, rerank timing
│   ├── fusion.py             Step 6b fuse embedding + reranker scores (CV-tuned α), RRF comparison
│   ├── score_retrieval.py    Score any result file: strict / lenient / answer @k with CIs
│   ├── summarize.py          Step 7  one table for all configurations, paired Δ vs exact
│   ├── answer.py             Step 8  Llama answers for 7 configurations, EM / F1 with CIs
│   ├── metric_vs_answers.py  Step 8b which retrieval metric (strict@5 or answer@5) predicts EM
│   ├── judge.py              Step 8c re-score the answers with an LLM judge (Claude)
│   ├── make_figures.py       Step 9  the five paper figures
│   ├── diag_reranker.py      Diagnostic: rules out cache, GPU and batching for the bge collapse
│   └── diag_bge_topk.py      Diagnostic: which kinds of passages bge-reranker-base ranks top
├── results/                  Summary tables (small, committed)
│   ├── summary_table_all.md / .csv
│   ├── summary_table_eval.md / .csv
│   ├── llm_summary.md
│   ├── metric_vs_answers.md
│   └── judge_summary.md
├── figures/                  fig1–fig5, PDF + PNG
├── report/                   the final report (PDF)
└── data/                     NOT in git (tens of GB); created by the scripts
    ├── raw/                  downloaded .gz files
    ├── corpus.tsv, questions_all.jsonl, questions_eval.jsonl, corpus_stats.json
    ├── emb/bge-small-en-v1.5/        passage and question vectors
    ├── indexes/bge-small-en-v1.5/    the HNSW graph (.faiss)
    └── results/bge-small-en-v1.5/    every result file, rerank cache, LLM answers
```

**Why FAISS and PyTorch are never in the same script:** on macOS both ship their own OpenMP
library, and loading both in one process crashes. Every script uses only one of them (each
script's header says which).

---

## How to reproduce everything

Run all commands from the repository root. Large files go to `data/` (not in git).

### Step 1: environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install matplotlib                     # only needed for the figures
echo 'export KMP_DUPLICATE_LIB_OK=TRUE' >> .venv/bin/activate   # macOS OpenMP workaround
source .venv/bin/activate
python scripts/check_env.py
```

### Step 2: data and corpus

```bash
bash scripts/download_data.sh              # about 4.5 GB; resumable, rerun if it stops
python scripts/build_corpus.py             # corpus.tsv (2M passages) + question files
```

### Step 3: embeddings

```bash
python scripts/embed_corpus.py             # slowest step; resumable, finished chunks are skipped
python scripts/embed_questions.py
```

### Step 4: exact search and HNSW

```bash
python scripts/exact_search.py             # exact top 200 + timing
python scripts/hnsw_search.py              # builds the graph (~4 min), sweeps efSearch
```

### Step 5: reranking and fusion

```bash
# MiniLM on all 6,515 questions
python scripts/rerank.py
python scripts/fusion.py

# bge-reranker-base on the 1,000 eval questions (slower model)
python scripts/rerank.py --reranker BAAI/bge-reranker-base --questions data/questions_eval.jsonl
python scripts/fusion.py --reranker BAAI/bge-reranker-base --questions data/questions_eval.jsonl

# bge-reranker-v2-m3 on the 1,000 eval questions (slowest; about 6 s per question at pool 200)
caffeinate -i python scripts/rerank.py --reranker BAAI/bge-reranker-v2-m3 --questions data/questions_eval.jsonl
python scripts/fusion.py --reranker BAAI/bge-reranker-v2-m3 --questions data/questions_eval.jsonl

# why bge-reranker-base collapses (cached scores only, no model runs)
python scripts/diag_bge_topk.py
```

### Step 6: score every result file

Eval-subset files (names ending in `_questions_eval_rows.npy`) must be scored against the eval
questions; all other files against all questions:

```bash
for f in data/results/bge-small-en-v1.5/*_rows.npy; do
  case "$f" in
    *_questions_eval_rows.npy) q=data/questions_eval.jsonl ;;
    *)                         q=data/questions_all.jsonl ;;
  esac
  python scripts/score_retrieval.py --results "$f" --questions "$q"
done
```

### Step 7: summary tables

```bash
python scripts/summarize.py                # all 6,515 questions
python scripts/summarize.py --subset eval  # 1,000 eval questions (includes the bge reranker)
```

### Step 8: LLM answers

Install [Ollama](https://ollama.com), open the app, then:

```bash
ollama pull llama3.1:8b
python scripts/answer.py --limit 20        # quick test
caffeinate -i python scripts/answer.py     # full run, ~4,000 answers; caffeinate keeps the Mac awake
```

Answers are cached by (question, exact top-5 passages): configurations that give Llama the same
five passages reuse one answer, and a stopped run resumes where it left off. If generation slows
down a lot, stop it, quit and reopen Ollama, and rerun.

Then compare the retrieval metrics with the answers (a few seconds, no Ollama needed):

```bash
python scripts/metric_vs_answers.py
```

LLM judge (needs an Anthropic API key; keep it in your terminal, never in a committed file):

```bash
export ANTHROPIC_API_KEY=...               # your key
python scripts/judge.py --limit 20         # quick test
python scripts/judge.py                    # full run; verdicts are cached, so it resumes if stopped
```

### Step 9: figures

```bash
python scripts/make_figures.py             # writes figures/*.pdf and figures/*.png
```

To copy the small summary tables into the committed `results/` folder:

```bash
cp data/results/bge-small-en-v1.5/summary_table_*.{md,csv} results/
cp data/results/bge-small-en-v1.5/llm/llm_summary.md results/
cp data/results/bge-small-en-v1.5/llm/metric_vs_answers.md results/
cp data/results/bge-small-en-v1.5/llm/judge_summary.md results/
```

---

## Output files

All under `data/results/bge-small-en-v1.5/`. **Naming:** every ranked result is a NumPy array of
corpus row numbers, shape `[n_questions, K]`, best first.

| File pattern | What it is |
|---|---|
| `exact_top200_rows.npy` | exact search top 200 |
| `hnsw_M32_efc200_ef{e}_rows.npy` | HNSW with efSearch = e |
| `<source>_rr{N}_rows.npy` | source's top N reranked by MiniLM |
| `<source>_fuse{N}_rows.npy` | source's top N reordered by score fusion |
| `..._bge-reranker-base_questions_eval_rows.npy` | same, with bge-reranker-base, eval questions only |
| `..._bge-reranker-v2-m3_questions_eval_rows.npy` | same, with bge-reranker-v2-m3, eval questions only |
| `<name>_metrics.json`, `<name>_ranks.npz` | output of `score_retrieval.py` for that file |
| `hnsw_M32_efc200_summary.json` | build time, latency and ANN recall per efSearch |
| `exact_timing.json`, `rerank_latency[_tag].json` | timing |
| `fusion_summary[_tag][_subset].json` | dense / rerank / RRF / fusion strict@5 and α per fold |
| `summary_table_{all,eval}.{md,csv}` | the comparison tables |
| `llm/answers_<config>.jsonl` | each question's Llama answer, gold answers, EM, F1 |
| `llm/llm_summary.{md,json}` | the answer-accuracy table |
| `llm/metric_vs_answers.{md,json}` | strict@5 vs answer@5 as predictors of EM / F1 |
| `llm/judge_cache_<model>.jsonl`, `llm/judge_summary.{md,json}` | LLM judge verdicts and the comparison table |

---

## Limitations

- **bge-reranker-base collapses on large pools.** Alone, it gets worse as the pool grows (strict@5
  70.3% with 10 passages, 18.5% with 200). The cache, the Mac GPU, batching and the
  `transformers` version are ruled out (`scripts/diag_reranker.py`). `scripts/diag_bge_topk.py`
  shows why: it is **not** fooled by hard negatives (6.8% of the 200-passage pool but only 1.2% of
  its top 5); it scores almost everything as relevant (median probability 0.88 even for random
  filler, 1.00 for gold), so its top 5 is close to a random sample of the pool, which is half
  random filler. With 10 candidates this does little harm. Fusion fixes it because the embedding
  score still separates relevant from random passages, and the stronger `bge-reranker-v2-m3` does
  not have the problem.
- **The LLM judge gave no verdict for 26 of 720 judged answers (3.6%)** even after retries; they
  count as incorrect in both configurations. Only two configurations were judged.
- **Latency setting.** Search is timed on 1 CPU thread, one query at a time, to compare HNSW and
  exact search fairly. With all 14 cores, exact search drops to 14.8 ms. Reranking runs on the
  Apple GPU. Absolute numbers will differ on other hardware.
- **One dataset, one embedding model, one HNSW graph.** Results are for Natural Questions,
  BGE-small and M = 32 / efConstruction = 200, as agreed in the project scope.
- **The corpus is a 2M-passage subset**, not all 21M Wikipedia passages. Hard negatives and
  same-article neighbors make it harder than random filler alone, but the full corpus would be
  harder still.
- **Strict gold is conservative.** It counts only the one annotated passage; other passages can
  contain the answer. That is why answer@k and the LLM's answers are also reported.
- **Exact match is strict.** "Steelers" vs "Pittsburgh Steelers" scores 0, so F1 is also reported.
- **LLM results use 1,000 questions and one LLM** (Llama 3.1 8B); other readers may use the
  passages differently.
