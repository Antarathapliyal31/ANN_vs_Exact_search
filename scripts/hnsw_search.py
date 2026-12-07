"""Step 5: build the HNSW index once, then sweep efSearch.

For each efSearch value e, every question is searched once with k = min(e, 200).
FAISS builds the same candidate list of size e regardless of k (when k <= e), so the
top-N of that list is exactly what a k=N search would return. One run per e therefore
gives every candidate-pool size N <= e.

Usage:
  python scripts/hnsw_search.py                          # M=32, efConstruction=200
  python scripts/hnsw_search.py --M 8 --ef_construction 40  # cheaper, lower-recall graph (optional)

Outputs:
  data/indexes/<model>/hnsw_M{M}_efc{efc}.faiss            the graph (built once, reused)
  data/results/<model>/hnsw_M{M}_efc{efc}_ef{e}_rows.npy   row numbers [n_questions, min(e,200)]
  data/results/<model>/hnsw_M{M}_efc{efc}_summary.json      build time, latency, ANN recall per e

Latency is measured one question at a time on ONE CPU thread, for both HNSW and exact search,
so the two are compared on equal terms (HNSW answers a single query on one thread anyway).
Uses only FAISS (no PyTorch).
"""
import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np


def single_query_latency(index, xq, sample, k, set_ef=None):
    """Median and p95 milliseconds to answer one question at a time (1 thread)."""
    if set_ef is not None:
        index.hnsw.efSearch = set_ef
    index.search(xq[sample[:10]], k)  # warm-up
    lat = []
    for i in sample:
        t = time.perf_counter()
        index.search(xq[i:i + 1], k)
        lat.append((time.perf_counter() - t) * 1000)
    lat = np.array(lat)
    return round(float(np.median(lat)), 3), round(float(np.percentile(lat, 95)), 3)


def ann_recall(hnsw_rows, exact_rows, n):
    """Average |HNSW top-n ∩ exact top-n| / n over questions."""
    h, e = hnsw_rows[:, :n], exact_rows[:, :n]
    return float(np.mean([len(set(a) & set(b)) / n for a, b in zip(h, e)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="data/emb/bge-small-en-v1.5")
    ap.add_argument("--index_root", default="data/indexes")
    ap.add_argument("--out_root", default="data/results")
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--ef_construction", type=int, default=200)
    ap.add_argument("--ef_search", default="10,16,32,64,128,256,512")
    ap.add_argument("--max_k", type=int, default=200)
    ap.add_argument("--pools", default="5,10,20,50,100,200", help="pool sizes for ANN recall")
    ap.add_argument("--latency_sample", type=int, default=500)
    ap.add_argument("--build_threads", type=int, default=None, help="threads for building (default: all)")
    args = ap.parse_args()

    all_threads = faiss.omp_get_max_threads()   # remember the default before changing it
    model_dir = Path(args.model_dir)
    name = f"hnsw_M{args.M}_efc{args.ef_construction}"
    idx_dir = Path(args.index_root) / model_dir.name
    out = Path(args.out_root) / model_dir.name
    idx_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    xq = np.ascontiguousarray(np.load(model_dir / "questions.npy"))
    exact = np.load(out / "exact_top200_rows.npy")
    assert len(exact) == len(xq), "exact results and questions differ: re-run exact_search.py"

    # ---- build or load the graph ----------------------------------------------
    index_path = idx_dir / f"{name}.faiss"
    build_minutes = None
    if index_path.exists():
        print(f"loading existing index {index_path}")
        index = faiss.read_index(str(index_path))
    else:
        xb = np.ascontiguousarray(np.load(model_dir / "passages.npy"))
        if args.build_threads:
            faiss.omp_set_num_threads(args.build_threads)
        print(f"building HNSW (M={args.M}, efConstruction={args.ef_construction}) on "
              f"{xb.shape[0]:,} x {xb.shape[1]}d using {faiss.omp_get_max_threads()} threads...")
        index = faiss.IndexHNSWFlat(xb.shape[1], args.M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = args.ef_construction
        t = time.time()
        step = 200_000
        for s in range(0, len(xb), step):          # add in steps so progress is visible
            index.add(xb[s:s + step])
            print(f"  added {min(s + step, len(xb)):,} ({(time.time() - t) / 60:.1f} min)")
        build_minutes = round((time.time() - t) / 60, 1)
        faiss.write_index(index, str(index_path))
        del xb
        print(f"built in {build_minutes} min, saved {index_path} ({index_path.stat().st_size / 1e9:.2f} GB)")

    # ---- exact single-thread latency, for a fair comparison --------------------------
    faiss.omp_set_num_threads(1)
    rng = np.random.default_rng(0)
    sample = rng.choice(len(xq), size=min(args.latency_sample, len(xq)), replace=False)
    flat = faiss.IndexFlatIP(xq.shape[1])
    flat.add(np.ascontiguousarray(np.load(model_dir / "passages.npy")))
    exact_lat = {}
    for n in (5, 200):
        exact_lat[f"k{n}"] = single_query_latency(flat, xq, sample[:100], n)  # exact is slow; 100 is enough
    del flat
    print(f"exact search, 1 thread: median {exact_lat['k5'][0]} ms (k=5), {exact_lat['k200'][0]} ms (k=200)")

    # ---- sweep efSearch ------------------------------------------------------------
    pools = [int(p) for p in args.pools.split(",")]
    summary = {"index": name, "M": args.M, "ef_construction": args.ef_construction,
               "n_passages": int(index.ntotal), "build_minutes": build_minutes,
               "index_file_gb": round(index_path.stat().st_size / 1e9, 2),
               "latency_threads": 1,
               "exact_single_query_ms": {"k5": {"median": exact_lat["k5"][0], "p95": exact_lat["k5"][1]},
                                         "k200": {"median": exact_lat["k200"][0], "p95": exact_lat["k200"][1]}},
               "sweep": []}
    for e in [int(x) for x in args.ef_search.split(",")]:
        k = min(e, args.max_k)
        index.hnsw.efSearch = e
        # full run over all questions (multi-threaded across questions, fast)
        faiss.omp_set_num_threads(all_threads)
        t = time.time()
        _, rows = index.search(xq, k)
        batch_s = time.time() - t
        np.save(out / f"{name}_ef{e}_rows.npy", rows.astype(np.int64))
        # single-question latency on 1 thread
        faiss.omp_set_num_threads(1)
        med, p95 = single_query_latency(index, xq, sample, k, set_ef=e)
        rec = {f"ann_recall@{n}": round(ann_recall(rows, exact, n), 4) for n in pools if n <= k}
        row = {"ef_search": e, "k_saved": k, "batched_s": round(batch_s, 2),
               "single_query_ms_median": med, "single_query_ms_p95": p95, **rec}
        summary["sweep"].append(row)
        print(f"efSearch={e:<4} k={k:<4} 1-thread median {med:>7.3f} ms  p95 {p95:>7.3f} ms  " +
              "  ".join(f"{kk.split('@')[1]}:{v:.3f}" for kk, v in rec.items()))

    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nsaved {out / (name + '_summary.json')} and one *_rows.npy per efSearch")


if __name__ == "__main__":
    main()
