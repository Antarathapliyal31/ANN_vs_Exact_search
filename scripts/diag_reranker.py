"""Diagnose suspicious reranker scores: cache alignment, Mac GPU (MPS) vs CPU, batch vs single.

Takes a few eval questions whose annotated gold passage is in exact search's top 200, rescores
those 200 passages fresh on CPU and on MPS, and compares against the cached scores used by
rerank.py / fusion.py.

  cached vs fresh MPS  ~1.0 correlation  -> cache is aligned (no bookkeeping bug)
  MPS vs CPU           ~1.0 correlation  -> the GPU computes correctly
  batch vs single      ~1.0 correlation  -> padding in batches doesn't corrupt scores
Then it prints the passages the reranker puts on top, so we can see what it prefers.

Usage:
  python scripts/diag_reranker.py --reranker BAAI/bge-reranker-base --questions data/questions_eval.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rerank import find_sources, load_texts, reranker_tag, subset_index, union_rows  # noqa: E402
from fusion import load_cache  # noqa: E402


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="data/emb/bge-small-en-v1.5")
    ap.add_argument("--results_root", default="data/results")
    ap.add_argument("--questions_all", default="data/questions_all.jsonl")
    ap.add_argument("--questions", default="data/questions_eval.jsonl")
    ap.add_argument("--corpus", default="data/corpus.tsv")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-base")
    ap.add_argument("--n_q", type=int, default=5)
    ap.add_argument("--n_single", type=int, default=30, help="pairs per question also scored one at a time")
    ap.add_argument("--max_length", type=int, default=256)
    args = ap.parse_args()

    import torch
    from sentence_transformers import CrossEncoder

    model_dir = Path(args.model_dir)
    res_dir = Path(args.results_root) / model_dir.name
    tag = reranker_tag(args.reranker)
    sub_q, qidx = subset_index(args.questions_all, args.questions)
    subset = Path(args.questions).stem

    sources = {n: np.load(res_dir / f"{n}.npy")[qidx] for n in find_sources(res_dir)}
    pair_rows = union_rows(sources)
    cache_dir = res_dir / "rerank_cache" / (f"{tag}/{subset}" if tag else subset)
    cached = load_cache(cache_dir, pair_rows)
    exact = sources["exact_top200_rows"]

    ids = np.load(model_dir / "ids.npy")
    want = {q["gold_ids"][0] for q in sub_q}
    pid_to_row = {pid: r for r, pid in enumerate(ids) if pid in want}

    picked = []
    for i, q in enumerate(sub_q):
        g = pid_to_row.get(q["gold_ids"][0], -1)
        if g >= 0 and g in exact[i]:
            picked.append((i, g))
        if len(picked) == args.n_q:
            break
    texts = load_texts(args.corpus, {int(r) for i, _ in picked for r in exact[i]})

    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    models = {d: CrossEncoder(args.reranker, device=d, max_length=args.max_length) for d in devices}
    print(f"reranker {args.reranker} | devices {devices} | torch {torch.__version__}\n")

    for i, g in picked:
        q = sub_q[i]
        rows = exact[i]
        pairs = [(q["question"], texts[int(r)]) for r in rows]
        fresh = {d: np.asarray(m.predict(pairs, batch_size=256, show_progress_bar=False), dtype=np.float64)
                 for d, m in models.items()}
        pos = np.searchsorted(pair_rows[i], rows)
        cache_s = np.asarray(cached[i][pos], dtype=np.float64)
        dev = devices[-1]
        single = np.array([float(models[dev].predict([p], batch_size=1, show_progress_bar=False)[0])
                           for p in pairs[: args.n_single]])
        gidx = int(np.nonzero(rows == g)[0][0])

        def grank(s):
            return int((s > s[gidx]).sum())

        print(f"Q: {q['question']}  | answers: {q['answers']}")
        print(f"  annotated gold is at dense rank {gidx}")
        print(f"  corr cached vs fresh {dev}: {corr(cache_s, fresh[dev]):.4f}   "
              f"max |diff| {np.abs(cache_s - fresh[dev]).max():.4f}")
        if "mps" in fresh:
            print(f"  corr mps vs cpu: {corr(fresh['mps'], fresh['cpu']):.4f}   "
                  f"max |diff| {np.abs(fresh['mps'] - fresh['cpu']).max():.4f}")
        print(f"  corr batch vs single ({dev}, first {args.n_single}): "
              f"{corr(fresh[dev][: args.n_single], single):.4f}")
        print("  gold rank by reranker: " + ", ".join(f"{k}={grank(v)}" for k, v in
                                                      [("cached", cache_s)] + list(fresh.items())))
        top = np.argsort(-fresh["cpu"])[:5]
        print("  top 5 by CPU score:")
        for t in top:
            title, text = texts[int(rows[t])].split("\n", 1)
            has = any(a.lower() in text.lower() for a in q["answers"])
            mark = "GOLD" if t == gidx else ("has-answer" if has else "")
            print(f"    cpu {fresh['cpu'][t]:7.3f} | dense rank {t:>3} | {mark:<10} | {title[:40]} :: {text[:80]!r}")
        print()


if __name__ == "__main__":
    main()
