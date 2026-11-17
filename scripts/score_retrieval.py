"""Score a retrieval result file with three checks, plus 95% bootstrap confidence intervals.

For every question and every cutoff k it asks:
  1. strict gold   : is the ANNOTATED gold passage (DPR's first positive, score 1000) in the top k?
  2. lenient gold  : is ANY of DPR's positives for this question in the top k?
  3. answer recall : does ANY top-k passage contain an answer string? (DPR's standard check:
                     lowercase, punctuation removed, whole-token match; no LLM involved)

Usage:
  python scripts/score_retrieval.py --results data/results/bge-small-en-v1.5/exact_top200_rows.npy

Works for any result file of row numbers [n_questions, K] (exact, HNSW, reranked).
Outputs next to the results file:
  <name>_metrics.json   hit rates at each k with 95% CI
  <name>_ranks.npz      per-question rank of the first hit for each check (-1 = not found);
                        used later for paired comparisons between configurations
Uses only numpy (no FAISS, no PyTorch).
"""
import argparse
import csv
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

csv.field_size_limit(sys.maxsize)
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text):
    """DPR-style normalization: unicode-normalize, lowercase, punctuation -> space, collapse spaces."""
    text = unicodedata.normalize("NFD", text).lower()
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


def load_needed_texts(corpus_path, needed_rows, ids):
    """Read corpus.tsv once and keep normalized text only for rows that appear in the results."""
    texts = {}
    with open(corpus_path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for row, (pid, title, text) in enumerate(reader):
            if row in needed_rows:
                if pid != ids[row]:
                    sys.exit(f"corpus.tsv row {row} has id {pid} but ids.npy says {ids[row]}: files out of sync")
                texts[row] = " " + normalize(text) + " "   # padded so ' answer ' = whole-token match
    return texts


def first_hit_ranks(results, ids, questions, texts):
    """For each question, the 0-based rank of the first hit for each check (-1 if none in top K)."""
    n = len(questions)
    strict = np.full(n, -1, dtype=np.int32)
    lenient = np.full(n, -1, dtype=np.int32)
    answer = np.full(n, -1, dtype=np.int32)
    for qi, (q, rows) in enumerate(zip(questions, results)):
        annotated = q["gold_ids"][0]
        gold = set(q["gold_ids"])
        answers = [" " + normalize(a) + " " for a in q["answers"] if normalize(a)]
        for rank, r in enumerate(rows):
            pid = ids[r]
            if strict[qi] < 0 and pid == annotated:
                strict[qi] = rank
            if lenient[qi] < 0 and pid in gold:
                lenient[qi] = rank
            if answer[qi] < 0 and any(a in texts[r] for a in answers):
                answer[qi] = rank
            if strict[qi] >= 0 and lenient[qi] >= 0 and answer[qi] >= 0:
                break
    return {"strict_gold": strict, "lenient_gold": lenient, "answer_recall": answer}


def hit_rate_with_ci(ranks, k, n_boot=1000, seed=0):
    """Fraction of questions with a hit in the top k, and its 95% bootstrap interval."""
    hits = ((ranks >= 0) & (ranks < k)).astype(np.float32)
    rng = np.random.default_rng(seed)
    boot = hits[rng.integers(0, len(hits), size=(n_boot, len(hits)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"value": round(float(hits.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="npy of row numbers [n_questions, K], best first")
    ap.add_argument("--model_dir", default="data/emb/bge-small-en-v1.5")
    ap.add_argument("--questions", default="data/questions_all.jsonl")
    ap.add_argument("--corpus", default="data/corpus.tsv")
    ap.add_argument("--ks", default="1,5,20,50,100,200")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.time()
    results = np.load(args.results)
    ids = np.load(Path(args.model_dir) / "ids.npy")
    qids = np.load(Path(args.model_dir) / "question_qids.npy")
    questions = [json.loads(line) for line in open(args.questions)]
    if len(questions) != len(results):  # results may cover a subset (e.g. the 1,000 eval questions)
        by_id = {q["qid"]: q for q in questions}
        questions = [by_id[q] for q in qids[: len(results)]]
    assert len(questions) == len(results), "results and questions have different lengths"

    needed = set(np.unique(results).tolist())
    texts = load_needed_texts(args.corpus, needed, ids)
    print(f"loaded text for {len(texts):,} distinct retrieved passages ({time.time() - t0:.0f}s)")

    ranks = first_hit_ranks(results, ids, questions, texts)
    K = results.shape[1]
    ks = [k for k in map(int, args.ks.split(",")) if k <= K]

    metrics = {"results_file": str(args.results), "n_questions": len(questions), "top_K": K, "checks": {}}
    for name, r in ranks.items():
        metrics["checks"][name] = {f"@{k}": hit_rate_with_ci(r, k, args.n_boot) for k in ks}

    out_base = str(args.results).replace(".npy", "")
    Path(out_base + "_metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez(out_base + "_ranks.npz", qids=np.array([q["qid"] for q in questions]), **ranks)

    # readable table
    print(f"\n{'k':>5} | {'strict gold':>22} | {'lenient gold':>22} | {'answer recall':>22}")
    print("-" * 80)
    for k in ks:
        cells = []
        for name in ("strict_gold", "lenient_gold", "answer_recall"):
            m = metrics["checks"][name][f"@{k}"]
            cells.append(f"{m['value']:.3f} [{m['ci95'][0]:.3f}-{m['ci95'][1]:.3f}]")
        print(f"{k:>5} | " + " | ".join(f"{c:>22}" for c in cells))
    print(f"\nsaved {out_base}_metrics.json and {out_base}_ranks.npz ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
