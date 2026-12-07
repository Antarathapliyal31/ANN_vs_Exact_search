"""Step 6: rerank retrieved pools with a cross-encoder.

Sources = saved result files (exact_top200 and every HNSW efSearch). For each source and each
pool size N, the top-N candidates are reordered by the cross-encoder's relevance score.

Speed trick: pools overlap heavily across sources, so each (question, passage) pair is scored
ONCE and cached; every configuration is then reranked by sorting cached scores. Reranking
latency does not depend on where the pool came from, only on N, so it is measured separately:
one question at a time, scoring its N passages in one batch, for each N.

Usage:
  python scripts/rerank.py                                         # MiniLM, all 6,515 questions
  python scripts/rerank.py --questions data/questions_eval.jsonl   # only the 1,000 eval questions
  python scripts/rerank.py --reranker BAAI/bge-reranker-base --questions data/questions_eval.jsonl
      # a second reranker: its files get a tag, e.g. *_rr10_bge-reranker-base_questions_eval_rows.npy

Outputs (data/results/<model>/):
  rerank_cache/[<tag>/]<subset>/chunk_XXXX.npz      cached scores (resumable; also used by fusion.py)
  rerank_cache/[<tag>/]<subset>/pair_rows.npz       which passage rows each question's scores belong to
  <source>_rr{N}[_<tag>][_<subset>]_rows.npy        reranked pool, best first
  rerank_latency[_<tag>].json                       ms per question for each pool size N
Uses only PyTorch (no FAISS).
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

csv.field_size_limit(sys.maxsize)
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def passage_text(title, text):
    return f"{title}\n{text}"


def load_texts(corpus_path, rows_needed):
    texts = {}
    with open(corpus_path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row, (pid, title, text) in enumerate(reader):
            if row in rows_needed:
                texts[row] = passage_text(title, text)
    return texts


def find_sources(res_dir):
    """exact_top200_rows plus plain HNSW result files (e.g. hnsw_M32_efc200_ef64_rows), sorted by efSearch."""
    pat = re.compile(r"^(hnsw_.+)_ef(\d+)_rows$")
    found = [(m.group(1), int(m.group(2)), p.stem)
             for p in res_dir.glob("hnsw_*_rows.npy") if (m := pat.match(p.stem))]
    return ["exact_top200_rows"] + [stem for _, _, stem in sorted(found)]


def subset_index(questions_all_path, questions_path):
    all_q = [json.loads(l) for l in open(questions_all_path)]
    sub_q = [json.loads(l) for l in open(questions_path)]
    pos = {q["qid"]: i for i, q in enumerate(all_q)}
    return sub_q, np.array([pos[q["qid"]] for q in sub_q])


def union_rows(sources):
    """For each question: sorted unique rows over all sources' full lists."""
    n = len(next(iter(sources.values())))
    return [np.array(sorted(set(np.concatenate([arr[i] for arr in sources.values()]).tolist())), dtype=np.int64)
            for i in range(n)]


def reranker_tag(name, tag=None):
    if tag is not None:
        return tag
    return "" if name == DEFAULT_RERANKER else name.split("/")[-1].lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="data/emb/bge-small-en-v1.5")
    ap.add_argument("--results_root", default="data/results")
    ap.add_argument("--questions_all", default="data/questions_all.jsonl")
    ap.add_argument("--questions", default="data/questions_all.jsonl", help="subset to rerank (default: all)")
    ap.add_argument("--corpus", default="data/corpus.tsv")
    ap.add_argument("--reranker", default=DEFAULT_RERANKER)
    ap.add_argument("--tag", default=None, help="name added to output files (default: none for MiniLM, model short name otherwise)")
    ap.add_argument("--pools", default="10,20,50,100,200", help="pool sizes; each source's full list size is added too")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--chunk_questions", type=int, default=500, help="questions per cache checkpoint")
    ap.add_argument("--latency_sample", type=int, default=200)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    from sentence_transformers import CrossEncoder
    device = args.device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available() else "cpu")
    tag = reranker_tag(args.reranker, args.tag)
    tagpart = f"_{tag}" if tag else ""

    model_dir = Path(args.model_dir)
    res_dir = Path(args.results_root) / model_dir.name

    sub_q, qidx = subset_index(args.questions_all, args.questions)
    subset = Path(args.questions).stem
    print(f"reranking {len(sub_q):,} questions ({subset}) on {device} with {args.reranker}")

    names = find_sources(res_dir)
    sources = {name: np.load(res_dir / f"{name}.npy")[qidx] for name in names}
    base_pools = [int(p) for p in args.pools.split(",")]
    plan = {name: sorted({n for n in base_pools if n <= arr.shape[1]} | {arr.shape[1]})
            for name, arr in sources.items()}
    print("sources and pool sizes:")
    for n, p in plan.items():
        print(f"  {n}: {p}")

    pair_rows = union_rows(sources)
    n_pairs = sum(len(r) for r in pair_rows)
    print(f"unique (question, passage) pairs to score: {n_pairs:,} (~{n_pairs / len(sub_q):.0f} per question)")

    texts = load_texts(args.corpus, set(np.concatenate(pair_rows).tolist()))
    model = CrossEncoder(args.reranker, device=device, max_length=args.max_length)

    # ---- score once, cached in chunks --------------------------------------------------
    cache_dir = res_dir / "rerank_cache" / (f"{tag}/{subset}" if tag else subset)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_dir / "pair_rows.npz", qids=np.array([q["qid"] for q in sub_q]),
             lengths=np.array([len(r) for r in pair_rows]), rows=np.concatenate(pair_rows))
    scores = [None] * len(sub_q)
    t_all = time.time()
    for c, s in enumerate(range(0, len(sub_q), args.chunk_questions)):
        e = min(s + args.chunk_questions, len(sub_q))
        f = cache_dir / f"chunk_{c:04d}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            for i, sc in zip(range(s, e), z["scores"]):
                scores[i] = sc
            print(f"chunk {c}: cached, skipping")
            continue
        pairs, owner = [], []
        for i in range(s, e):
            qtext = sub_q[i]["question"]
            for r in pair_rows[i]:
                pairs.append((qtext, texts[int(r)]))
            owner.append(len(pair_rows[i]))
        t = time.time()
        flat = model.predict(pairs, batch_size=args.batch_size, show_progress_bar=False,
                             convert_to_numpy=True).astype(np.float32)
        split = np.split(flat, np.cumsum(owner)[:-1])
        for i, sc in zip(range(s, e), split):
            scores[i] = sc
        np.savez(f, scores=np.array(split, dtype=object))
        print(f"chunk {c}: {len(pairs):,} pairs in {time.time() - t:.0f}s "
              f"({len(pairs) / (time.time() - t):.0f} pairs/s)")
    print(f"scoring done ({(time.time() - t_all) / 60:.1f} min)")

    # ---- rerank every source x pool by sorting cached scores ---------------------------
    suffix = "" if subset == "questions_all" else f"_{subset}"
    for name, arr in sources.items():
        base = name[: -len("_rows")] if name.endswith("_rows") else name
        for N in plan[name]:
            out = np.empty((len(sub_q), N), dtype=np.int64)
            for i in range(len(sub_q)):
                pool = arr[i, :N]
                lookup = dict(zip(pair_rows[i].tolist(), scores[i].tolist()))
                order = np.argsort([-lookup[int(r)] for r in pool], kind="stable")
                out[i] = pool[order]
            np.save(res_dir / f"{base}_rr{N}{tagpart}{suffix}_rows.npy", out)
    print(f"saved reranked results: *_rr{{N}}{tagpart}{suffix}_rows.npy")

    # ---- latency: one question at a time, N passages in one batch -----------------------
    rng = np.random.default_rng(0)
    sample = rng.choice(len(sub_q), size=min(args.latency_sample, len(sub_q)), replace=False)
    ref = sources["exact_top200_rows"]
    all_N = sorted({n for p in plan.values() for n in p})
    lat = {}
    model.predict([(sub_q[0]["question"], texts[int(pair_rows[0][0])])] * 8, show_progress_bar=False)  # warm-up
    for N in all_N:
        times = []
        for i in sample:
            batch = [(sub_q[i]["question"], texts[int(r)]) for r in ref[i, :N]]
            t = time.perf_counter()
            model.predict(batch, batch_size=max(N, 1), show_progress_bar=False)
            times.append((time.perf_counter() - t) * 1000)
        lat[N] = {"median_ms": round(float(np.median(times)), 2), "p95_ms": round(float(np.percentile(times, 95)), 2)}
        print(f"rerank latency N={N:<4} median {lat[N]['median_ms']:>8.2f} ms  p95 {lat[N]['p95_ms']:>8.2f} ms")
    lat_file = res_dir / f"rerank_latency{tagpart}.json"
    lat_file.write_text(json.dumps(
        {"reranker": args.reranker, "device": device, "max_length": args.max_length,
         "per_pool_size": {str(k): v for k, v in lat.items()}}, indent=2))
    print(f"saved {lat_file}")


if __name__ == "__main__":
    main()
