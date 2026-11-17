"""Step 4b: exact (brute-force) search, the baseline and the ground truth for ANN recall.

Loads the passage vectors into a FAISS flat index (compares each question with every
passage) and saves each question's top-K results.

Usage:
  python scripts/exact_search.py                       # BGE-small embeddings, top 200
  python scripts/exact_search.py --model_dir data/emb/bge-base-en-v1.5

Output (data/results/<model-short-name>/):
  exact_top{K}_rows.npy     int64 [n_questions, K]  row numbers in passages.npy, best first
  exact_top{K}_scores.npy   float32 [n_questions, K] cosine similarities
  exact_timing.json         batch throughput + single-query latency
  exact_gold_hits.json      sanity check: % of questions with a gold passage in the top-k

Uses only FAISS (no PyTorch).
"""
import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np


def gold_hit_rates(rows, ids, questions, ks):
    """Fraction of questions where any gold passage id appears in the top-k results."""
    row_to_pid = ids  # ids[row] -> passage id string
    rates = {}
    for k in ks:
        hits = 0
        for q, r in zip(questions, rows):
            gold = set(q["gold_ids"])
            if any(row_to_pid[x] in gold for x in r[:k]):
                hits += 1
        rates[f"gold_hit@{k}"] = round(hits / len(questions), 4)
    return rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="data/emb/bge-small-en-v1.5")
    ap.add_argument("--questions", default="data/questions_all.jsonl")
    ap.add_argument("--out_root", default="data/results")
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--batch", type=int, default=512, help="questions searched together")
    ap.add_argument("--latency_sample", type=int, default=200, help="questions timed one at a time")
    ap.add_argument("--threads", type=int, default=None, help="FAISS CPU threads (default: all cores)")
    args = ap.parse_args()

    if args.threads:
        faiss.omp_set_num_threads(args.threads)
    model_dir = Path(args.model_dir)
    out = Path(args.out_root) / model_dir.name
    out.mkdir(parents=True, exist_ok=True)

    # ---- load -----------------------------------------------------------------
    t = time.time()
    xb = np.ascontiguousarray(np.load(model_dir / "passages.npy"))
    ids = np.load(model_dir / "ids.npy")
    xq = np.ascontiguousarray(np.load(model_dir / "questions.npy"))
    qids = np.load(model_dir / "question_qids.npy")
    questions = [json.loads(line) for line in open(args.questions)]
    assert [q["qid"] for q in questions] == list(qids), "question order mismatch: re-run embed_questions.py"
    assert len(ids) == xb.shape[0], "ids.npy and passages.npy have different lengths"
    print(f"loaded {xb.shape[0]:,} passages x {xb.shape[1]}d and {xq.shape[0]:,} questions ({time.time() - t:.0f}s)")

    # ---- build flat index (just stores the vectors) ----------------------------
    index = faiss.IndexFlatIP(xb.shape[1])   # inner product = cosine, vectors are normalized
    index.add(xb)

    # ---- search all questions in batches ----------------------------------------
    k = args.k
    rows = np.empty((len(xq), k), dtype=np.int64)
    scores = np.empty((len(xq), k), dtype=np.float32)
    t = time.time()
    for s in range(0, len(xq), args.batch):
        D, I = index.search(xq[s:s + args.batch], k)
        rows[s:s + args.batch], scores[s:s + args.batch] = I, D
    batch_seconds = time.time() - t
    print(f"exact search: {len(xq):,} questions in {batch_seconds:.1f}s "
          f"({1000 * batch_seconds / len(xq):.2f} ms/question when batched)")

    # ---- single-query latency (how a live RAG system would see it) -----------------
    rng = np.random.default_rng(0)
    sample = rng.choice(len(xq), size=min(args.latency_sample, len(xq)), replace=False)
    index.search(xq[sample[:5]], k)  # warm-up
    lat = []
    for i in sample:
        t = time.perf_counter()
        index.search(xq[i:i + 1], k)
        lat.append((time.perf_counter() - t) * 1000)
    lat = np.array(lat)

    np.save(out / f"exact_top{k}_rows.npy", rows)
    np.save(out / f"exact_top{k}_scores.npy", scores)

    timing = {
        "n_passages": int(xb.shape[0]), "dim": int(xb.shape[1]), "k": k,
        "faiss_threads": faiss.omp_get_max_threads(),
        "batched_total_s": round(batch_seconds, 2),
        "batched_ms_per_question": round(1000 * batch_seconds / len(xq), 3),
        "single_query_ms_median": round(float(np.median(lat)), 2),
        "single_query_ms_p95": round(float(np.percentile(lat, 95)), 2),
        "latency_sample": len(lat),
    }
    (out / "exact_timing.json").write_text(json.dumps(timing, indent=2))

    hits = gold_hit_rates(rows, ids, questions, ks=[1, 5, 20, 50, 100, 200])
    (out / "exact_gold_hits.json").write_text(json.dumps(hits, indent=2))

    print(json.dumps(timing, indent=2))
    print("gold hit rates (any DPR gold passage in top-k):")
    print(json.dumps(hits, indent=2))
    print(f"saved results to {out}/")


if __name__ == "__main__":
    main()
