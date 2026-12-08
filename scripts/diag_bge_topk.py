"""Which passages does bge-reranker-base push into the top 5 when it reranks 200 candidates?

Tests the guess behind the bge collapse (strict@5 drops to 18.5% with a pool of 200): are the
passages it scores very highly mostly look-alikes (hard negatives, same-article neighbors) or
random filler? Uses only cached scores (no model runs): exact search's top 200 per eval question,
scored by bge in rerank.py.

Each passage in a question's pool is put in one group:
  gold          the question's annotated gold passage
  positive      another DPR positive passage for this question
  hard_neg      one of this question's DPR hard negatives
  neighbor      a same-article neighbor of this question's gold passage
  other_q       a gold / hard negative / neighbor that belongs to a different question
  filler        a random Wikipedia passage

For each group it prints: share of the pool, share of exact search's top 5, share of bge's top 5,
share of the passages bge scores at or above --high, how often the passage contains an answer
string, its average length, and bge's median score. Then a few high-scoring examples.

Usage:
  python scripts/diag_bge_topk.py
Uses only numpy (no FAISS, no PyTorch).
"""
import argparse
import json
import re
import string
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rerank import find_sources, load_texts, reranker_tag, subset_index, union_rows  # noqa: E402
from fusion import load_cache  # noqa: E402

GROUPS = ["gold", "positive", "hard_neg", "neighbor", "other_q", "filler"]


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " " + " ".join(s.split()) + " "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="data/emb/bge-small-en-v1.5")
    ap.add_argument("--results_root", default="data/results")
    ap.add_argument("--questions_all", default="data/questions_all.jsonl")
    ap.add_argument("--questions", default="data/questions_eval.jsonl")
    ap.add_argument("--corpus", default="data/corpus.tsv")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-base")
    ap.add_argument("--pool", type=int, default=200)
    ap.add_argument("--high", type=float, default=9.0, help="bge score counted as 'very high'")
    ap.add_argument("--n_examples", type=int, default=8)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    res_dir = Path(args.results_root) / model_dir.name
    tag = reranker_tag(args.reranker)
    sub_q, qidx = subset_index(args.questions_all, args.questions)
    subset = Path(args.questions).stem
    all_q = [json.loads(l) for l in open(args.questions_all)]

    sources = {n: np.load(res_dir / f"{n}.npy")[qidx] for n in find_sources(res_dir)}
    pair_rows = union_rows(sources)
    cache_dir = res_dir / "rerank_cache" / (f"{tag}/{subset}" if tag else subset)
    cached = load_cache(cache_dir, pair_rows)
    exact = sources["exact_top200_rows"][:, : args.pool]

    ids = np.load(model_dir / "ids.npy")
    row_pid = lambda r: str(ids[int(r)])  # noqa: E731
    special_any = set()
    for q in all_q:
        special_any.update(map(str, q.get("gold_ids", [])))
        special_any.update(map(str, q.get("hard_neg_ids", [])))
        special_any.update(map(str, q.get("neighbor_ids", [])))

    texts = load_texts(args.corpus, {int(r) for r in exact.ravel()})

    stats = {k: defaultdict(list) for k in ("pool", "dense5", "bge5", "high")}
    examples = []
    for i, q in enumerate(sub_q):
        golds = [str(g) for g in q.get("gold_ids", [])]
        hard = set(map(str, q.get("hard_neg_ids", [])))
        neigh = set(map(str, q.get("neighbor_ids", [])))
        answers = [norm(a) for a in q["answers"] if norm(a).strip()]
        rows = exact[i]
        pos = np.searchsorted(pair_rows[i], rows)
        sc = np.asarray(cached[i][pos], dtype=np.float64)
        order = np.argsort(-sc, kind="stable")
        for j, r in enumerate(rows):
            pid = row_pid(r)
            if golds and pid == golds[0]:
                g = "gold"
            elif pid in golds:
                g = "positive"
            elif pid in hard:
                g = "hard_neg"
            elif pid in neigh:
                g = "neighbor"
            elif pid in special_any:
                g = "other_q"
            else:
                g = "filler"
            t = texts[int(r)]
            rec = {"group": g, "score": float(sc[j]), "chars": len(t),
                   "has_answer": any(a in norm(t) for a in answers)}
            stats["pool"][g].append(rec)
            if j < 5:
                stats["dense5"][g].append(rec)
            if j in set(order[:5].tolist()):
                stats["bge5"][g].append(rec)
            if sc[j] >= args.high:
                stats["high"][g].append(rec)
                if not rec["has_answer"] and len(examples) < args.n_examples and g != "gold":
                    examples.append((q["question"], q["answers"], g, sc[j], t))

    def share(k, g):
        tot = sum(len(v) for v in stats[k].values())
        return 100 * len(stats[k][g]) / tot if tot else 0.0

    print(f"bge-reranker-base on exact search's top {args.pool}, {len(sub_q):,} eval questions")
    print(f"'very high' = bge score >= {args.high}: "
          f"{sum(len(v) for v in stats['high'].values()):,} passages\n")
    print(f"{'group':<10} {'pool %':>7} {'exact top5 %':>13} {'bge top5 %':>11} {'very high %':>12} "
          f"{'has answer %':>13} {'avg chars':>10} {'median bge':>11}")
    for g in GROUPS:
        recs = stats["pool"][g]
        if not recs:
            continue
        ha = 100 * np.mean([r["has_answer"] for r in recs])
        ch = np.mean([r["chars"] for r in recs])
        md = np.median([r["score"] for r in recs])
        print(f"{g:<10} {share('pool', g):>7.1f} {share('dense5', g):>13.1f} {share('bge5', g):>11.1f} "
              f"{share('high', g):>12.1f} {ha:>13.1f} {ch:>10.0f} {md:>11.2f}")

    hi = [r for v in stats["high"].values() for r in v]
    allp = [r for v in stats["pool"].values() for r in v]
    if hi:
        print(f"\nvery-high passages: avg {np.mean([r['chars'] for r in hi]):.0f} chars, "
              f"{100 * np.mean([r['has_answer'] for r in hi]):.1f}% contain an answer "
              f"(whole pool: avg {np.mean([r['chars'] for r in allp]):.0f} chars, "
              f"{100 * np.mean([r['has_answer'] for r in allp]):.1f}% contain an answer)")

    print(f"\nExamples of very-high bge scores on passages WITHOUT the answer:")
    for qq, ans, g, s, t in examples:
        title, _, body = t.partition("\n")
        print(f"  [{g}, bge {s:.2f}] Q: {qq} | answers: {ans}\n      {title[:50]} :: {body[:160]!r}")


if __name__ == "__main__":
    main()
