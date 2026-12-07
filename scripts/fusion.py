"""Step 6b: score fusion, combining the embedding (dense) score with the reranker score.

For every source and pool size N (same plan as rerank.py), each candidate gets
    fused = alpha * z(reranker score) + (1 - alpha) * z(dense cosine score)
where z() standardizes the scores within that question's pool (mean 0, std 1), so the two
scales are comparable.  alpha = 0 is the original embedding order, alpha = 1 is the pure reranker.

alpha is chosen by 5-fold cross-validation, maximizing strict gold hit@5: each question is
fused with an alpha picked on the OTHER folds, never on itself.  Reciprocal Rank Fusion (RRF,
k=60, no tuning) is reported as a parameter-free comparison.

No new model runs: reranker scores come from rerank.py's cache, dense scores are recomputed
from the saved vectors (dot products).

Usage:
  python scripts/fusion.py                                               # MiniLM, all questions
  python scripts/fusion.py --reranker BAAI/bge-reranker-base --questions data/questions_eval.jsonl

Outputs (data/results/<model>/):
  <source>_fuse{N}[_<tag>][_<subset>]_rows.npy   fused ranking (score with score_retrieval.py)
  fusion_summary[_<tag>][_<subset>].json          strict@5 for dense / reranker / RRF / fusion, alpha per fold
Uses only numpy (no FAISS, no PyTorch).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rerank import DEFAULT_RERANKER, find_sources, reranker_tag, subset_index, union_rows  # noqa: E402


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def load_cache(cache_dir, pair_rows):
    files = sorted(cache_dir.glob("chunk_[0-9][0-9][0-9][0-9].npz"))
    if not files:
        sys.exit(f"no reranker cache in {cache_dir}: run rerank.py with the same --reranker/--questions first")
    scores = [np.asarray(s, dtype=np.float32) for f in files for s in np.load(f, allow_pickle=True)["scores"]]
    if len(scores) != len(pair_rows) or any(len(s) != len(r) for s, r in zip(scores, pair_rows)):
        sys.exit("cached scores do not line up with the result files (were result files changed after reranking?)")
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="data/emb/bge-small-en-v1.5")
    ap.add_argument("--results_root", default="data/results")
    ap.add_argument("--questions_all", default="data/questions_all.jsonl")
    ap.add_argument("--questions", default="data/questions_all.jsonl")
    ap.add_argument("--reranker", default=DEFAULT_RERANKER)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--pools", default="10,20,50,100,200")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--alpha_step", type=float, default=0.05)
    ap.add_argument("--rrf_k", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tag = reranker_tag(args.reranker, args.tag)
    tagpart = f"_{tag}" if tag else ""
    model_dir = Path(args.model_dir)
    res_dir = Path(args.results_root) / model_dir.name
    sub_q, qidx = subset_index(args.questions_all, args.questions)
    subset = Path(args.questions).stem
    suffix = "" if subset == "questions_all" else f"_{subset}"
    nq = len(sub_q)

    names = find_sources(res_dir)
    sources = {name: np.load(res_dir / f"{name}.npy")[qidx] for name in names}
    base_pools = [int(p) for p in args.pools.split(",")]
    plan = {name: sorted({n for n in base_pools if n <= arr.shape[1]} | {arr.shape[1]})
            for name, arr in sources.items()}

    pair_rows = union_rows(sources)
    cache_dir = res_dir / "rerank_cache" / (f"{tag}/{subset}" if tag else subset)
    rr = load_cache(cache_dir, pair_rows)
    print(f"{nq:,} questions, reranker scores loaded from {cache_dir}")

    # dense cosine scores for every cached pair (vectors are normalized, so dot product = cosine)
    P = np.load(model_dir / "passages.npy", mmap_mode="r")
    Q = np.load(model_dir / "questions.npy")[qidx]
    dense = [np.asarray(P[r]) @ Q[i] for i, r in enumerate(pair_rows)]

    # row of the annotated gold passage for each question (-1 if not in the corpus)
    ids = np.load(model_dir / "ids.npy")
    want = {q["gold_ids"][0] for q in sub_q}
    pid_to_row = {pid: row for row, pid in enumerate(ids) if pid in want}
    gold_row = np.array([pid_to_row.get(q["gold_ids"][0], -1) for q in sub_q])

    alphas = np.round(np.arange(0, 1 + 1e-9, args.alpha_step), 4)
    perm = np.random.default_rng(args.seed).permutation(nq)
    folds = np.array_split(perm, args.folds)
    fold_of = np.empty(nq, dtype=int)
    for f, idx in enumerate(folds):
        fold_of[idx] = f

    summary = {"reranker": args.reranker, "questions": subset, "folds": args.folds,
               "objective": "strict_gold@5", "alphas": alphas.tolist(), "configs": []}
    print(f"\n{'source':<26}{'N':>5} | {'dense':>6} {'rerank':>7} {'RRF':>6} {'fusion':>7} | alpha per fold")
    print("-" * 82)
    for name, arr in sources.items():
        base = name[: -len("_rows")]
        for N in plan[name]:
            rank_alpha = np.full((len(alphas), nq), -1, dtype=np.int32)  # gold rank per alpha
            rank_rrf = np.full(nq, -1, dtype=np.int32)
            fused_cache = []
            for i in range(nq):
                pool = arr[i, :N]
                pos = np.searchsorted(pair_rows[i], pool)
                d, r = dense[i][pos], rr[i][pos]
                F = alphas[:, None] * zscore(r)[None, :] + (1 - alphas[:, None]) * zscore(d)[None, :]
                fused_cache.append(F)
                hit = np.nonzero(pool == gold_row[i])[0]
                if len(hit):
                    g = hit[0]
                    rank_alpha[:, i] = (F > F[:, g:g + 1]).sum(axis=1)
                    rank_d = np.arange(N)                              # pool is in dense order
                    rank_r = np.empty(N, dtype=int)
                    rank_r[np.argsort(-r, kind="stable")] = np.arange(N)
                    rrf = 1.0 / (args.rrf_k + rank_d + 1) + 1.0 / (args.rrf_k + rank_r + 1)
                    rank_rrf[i] = int((rrf > rrf[g]).sum())
            hit5 = ((rank_alpha >= 0) & (rank_alpha < 5)).astype(np.float32)   # [alphas, questions]

            # cross-validated alpha: for each fold, best alpha on the other folds
            chosen = np.empty(args.folds)
            q_alpha_idx = np.empty(nq, dtype=int)
            for f, idx in enumerate(folds):
                train = np.setdiff1d(perm, idx)
                best = int(np.argmax(hit5[:, train].mean(axis=1)))  # ties -> smaller alpha (closer to dense)
                chosen[f] = alphas[best]
                q_alpha_idx[idx] = best

            out = np.empty((nq, N), dtype=np.int64)
            for i in range(nq):
                out[i] = arr[i, :N][np.argsort(-fused_cache[i][q_alpha_idx[i]], kind="stable")]
            np.save(res_dir / f"{base}_fuse{N}{tagpart}{suffix}_rows.npy", out)

            cv = float(hit5[q_alpha_idx, np.arange(nq)].mean())
            row = {"source": name, "N": N,
                   "strict5_dense": round(float(hit5[0].mean()), 4),
                   "strict5_rerank": round(float(hit5[-1].mean()), 4),
                   "strict5_rrf": round(float(((rank_rrf >= 0) & (rank_rrf < 5)).mean()), 4),
                   "strict5_fusion_cv": round(cv, 4),
                   "alpha_per_fold": chosen.tolist()}
            summary["configs"].append(row)
            print(f"{base:<26}{N:>5} | {row['strict5_dense']:>6.3f} {row['strict5_rerank']:>7.3f} "
                  f"{row['strict5_rrf']:>6.3f} {row['strict5_fusion_cv']:>7.3f} | "
                  + " ".join(f"{a:.2f}" for a in chosen))

    out_file = res_dir / f"fusion_summary{tagpart}{suffix}.json"
    out_file.write_text(json.dumps(summary, indent=2))
    print(f"\nsaved {out_file} and *_fuse{{N}}{tagpart}{suffix}_rows.npy "
          f"(score them with score_retrieval.py{' --questions ' + args.questions if suffix else ''})")


if __name__ == "__main__":
    main()
