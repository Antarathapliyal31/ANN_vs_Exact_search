"""Step 7: one comparison table for every retrieval configuration.

Works from the *_ranks.npz files written by score_retrieval.py (each question's rank of the
first hit), so the same table can be made for all questions or for the 1,000 eval questions:

  config | search ms | rerank ms | total ms | strict@1 | strict@5 [CI] | answer@5 [CI] | Δ strict@5 vs exact [CI]

The last column is a PAIRED bootstrap over the same questions: (this config) - (plain exact search).
If its interval contains 0, the two are statistically indistinguishable.
Latency = one question at a time: search on 1 CPU thread, reranking on the Mac GPU
(fusion costs the same as reranking; the extra arithmetic is negligible).

Usage:
  python scripts/summarize.py                 # all 6,515 questions
  python scripts/summarize.py --subset eval   # the 1,000 eval questions (needed for bge-reranker results)
Outputs: data/results/<model>/summary_table_<subset>.md and .csv
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

NAME = re.compile(
    r"(?P<src>exact_top200|hnsw_M\d+_efc\d+_ef(?P<ef>\d+))"
    r"(?:_(?P<kind>rr|fuse)(?P<n>\d+))?"
    r"(?:_(?P<tag>[a-z][a-z0-9\-.]*?))?"
    r"(?P<sub>_questions_eval)?_rows")
KIND_ORDER = {None: 0, "rr": 1, "fuse": 2}


def hits(ranks, k):
    return ((ranks >= 0) & (ranks < k)).astype(np.float32)


def boot_ci(x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default="data/results/bge-small-en-v1.5")
    ap.add_argument("--subset", choices=["all", "eval"], default="all")
    ap.add_argument("--questions_eval", default="data/questions_eval.jsonl")
    ap.add_argument("--hnsw", default="hnsw_M32_efc200")
    args = ap.parse_args()
    res = Path(args.res_dir)

    hnsw_sum = json.loads((res / f"{args.hnsw}_summary.json").read_text())
    exact_ms = hnsw_sum["exact_single_query_ms"]["k200"]["median"]
    hnsw_ms = {r["ef_search"]: r["single_query_ms_median"] for r in hnsw_sum["sweep"]}

    def rerank_ms(tag, n):
        f = res / (f"rerank_latency_{tag}.json" if tag else "rerank_latency.json")
        if not f.exists():
            return None
        return json.loads(f.read_text())["per_pool_size"].get(str(n), {}).get("median_ms")

    base = np.load(res / "exact_top200_rows_ranks.npz")
    if args.subset == "eval":
        keep = [json.loads(l)["qid"] for l in open(args.questions_eval)]
    else:
        keep = list(base["qids"])

    def select(npz):
        """Ranks for the chosen questions, in the same order; None if the file doesn't cover them all."""
        pos = {q: i for i, q in enumerate(npz["qids"])}
        if any(q not in pos for q in keep):
            return None
        idx = np.array([pos[q] for q in keep])
        return {k: npz[k][idx] for k in ("strict_gold", "lenient_gold", "answer_recall")}

    b = select(base)
    rows = []
    for f in sorted(res.glob("*_rows_ranks.npz")):
        stem = f.name[: -len("_ranks.npz")]
        m = NAME.fullmatch(stem)
        if not m:
            continue
        if args.subset == "all" and m["sub"]:
            continue
        r = select(np.load(f))
        if r is None:
            continue
        ef = int(m["ef"]) if m["ef"] else None
        kind, n, tag = m["kind"], int(m["n"]) if m["n"] else None, m["tag"] or ""
        search = exact_ms if ef is None else hnsw_ms.get(ef)
        extra = rerank_ms(tag, n) if kind else 0.0
        s1, s5, a5 = hits(r["strict_gold"], 1), hits(r["strict_gold"], 5), hits(r["answer_recall"], 5)
        d = s5 - hits(b["strict_gold"], 5)
        name = ("Exact" if ef is None else f"HNSW ef={ef}")
        if kind:
            name += f" + {'rerank' if kind == 'rr' else 'fusion'} {n} ({tag or 'MiniLM'})"
        rows.append({
            "config": name, "ef_search": ef or 0, "kind": kind or "", "pool": n or 0, "reranker": tag or ("MiniLM" if kind else ""),
            "search_ms": search, "rerank_ms": extra,
            "total_ms": None if (search is None or extra is None) else round(search + extra, 2),
            "strict@1": round(float(s1.mean()), 4),
            "strict@5": round(float(s5.mean()), 4), "strict@5_ci": [round(x, 4) for x in boot_ci(s5)],
            "answer@5": round(float(a5.mean()), 4), "answer@5_ci": [round(x, 4) for x in boot_ci(a5)],
            "d_strict5_vs_exact": round(float(d.mean()), 4), "d_ci": [round(x, 4) for x in boot_ci(d)],
        })

    rows.sort(key=lambda r: (r["ef_search"] != 0, r["ef_search"], KIND_ORDER[r["kind"] or None], r["reranker"], r["pool"]))
    fmt = lambda x, p: "–" if x is None else f"{x:.{p}f}"
    lines = [f"Questions: {len(keep):,} ({args.subset})", "",
             "| Config | Search ms | Rerank ms | Total ms | Strict@1 | Strict@5 [95% CI] | Answer@5 [95% CI] | Δ Strict@5 vs Exact [95% CI] |",
             "|" + "---|" * 8]
    for r in rows:
        lines.append(
            f"| {r['config']} | {fmt(r['search_ms'], 2)} | {fmt(r['rerank_ms'], 1)} | {fmt(r['total_ms'], 1)} | "
            f"{r['strict@1']:.3f} | {r['strict@5']:.3f} [{r['strict@5_ci'][0]:.3f}–{r['strict@5_ci'][1]:.3f}] | "
            f"{r['answer@5']:.3f} [{r['answer@5_ci'][0]:.3f}–{r['answer@5_ci'][1]:.3f}] | "
            f"{r['d_strict5_vs_exact']:+.3f} [{r['d_ci'][0]:+.3f}, {r['d_ci'][1]:+.3f}] |")
    table = "\n".join(lines)
    (res / f"summary_table_{args.subset}.md").write_text(table + "\n")
    with open(res / f"summary_table_{args.subset}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(table)
    print(f"\nsaved {res / f'summary_table_{args.subset}.md'} and .csv")


if __name__ == "__main__":
    main()
