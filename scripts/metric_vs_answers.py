"""Step 8b: which retrieval metric predicts Llama's answers better, strict gold@5 or answer@5?

Uses the 7 configurations Llama answered (answer.py) on the 1,000 eval questions.

  1. Configuration level (7 points): correlation of each metric's hit rate with exact match (EM).
  2. Question level (7 x 1,000 = 7,000 question-configuration pairs): correlation between
     "hit in the top 5" (0/1) and "Llama's answer is an exact match" (0/1), with a 95% CI from a
     bootstrap that resamples QUESTIONS (all 7 configurations of a question stay together).
  3. EM rate in each retrieval situation:
       gold in top 5                      the annotated gold passage is there
       answer only                        gold missing, but another passage contains the answer
       neither                            no passage contains the answer
     If "answer only" questions are answered almost as well as "gold in top 5", strict gold
     undercounts useful retrieval and answer@5 is the better predictor.

Usage (after answer.py and score_retrieval.py have run):
  python scripts/metric_vs_answers.py

Outputs (data/results/<model>/llm/): metric_vs_answers.md and .json
Uses only numpy.
"""
import argparse
import json
from pathlib import Path

import numpy as np

CONFIGS = ["exact_top200_rows", "exact_top200_fuse20_rows", "hnsw_M32_efc200_ef10_rows",
           "hnsw_M32_efc200_ef32_fuse10_rows", "hnsw_M32_efc200_ef64_fuse10_rows",
           "hnsw_M32_efc200_ef128_fuse20_rows", "exact_top200_rr50_rows"]
K = 5


def load_config(res_dir, config, eval_qids):
    """Per eval question: strict hit@5, answer hit@5, EM, F1 (all in eval_qids order)."""
    r = np.load(res_dir / f"{config}_ranks.npz")
    pos = {q: i for i, q in enumerate(r["qids"].tolist())}
    idx = np.array([pos[q] for q in eval_qids])
    strict = r["strict_gold"][idx]
    answer = r["answer_recall"][idx]
    hit = lambda x: ((x >= 0) & (x < K)).astype(float)  # noqa: E731
    ans = {}
    for line in open(res_dir / "llm" / f"answers_{config}.jsonl"):
        d = json.loads(line)
        ans[d["qid"]] = (d["em"], d["f1"])
    em = np.array([ans[q][0] for q in eval_qids], dtype=float)
    f1 = np.array([ans[q][1] for q in eval_qids], dtype=float)
    return hit(strict), hit(answer), em, f1


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default="data/results/bge-small-en-v1.5")
    ap.add_argument("--questions_eval", default="data/questions_eval.jsonl")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    res_dir = Path(args.res_dir)
    configs = args.configs.split(",")
    eval_qids = [json.loads(l)["qid"] for l in open(args.questions_eval)]
    n = len(eval_qids)
    data = {c: load_config(res_dir, c, eval_qids) for c in configs}
    S = np.stack([data[c][0] for c in configs])   # [n_configs, n_questions]
    A = np.stack([data[c][1] for c in configs])
    EM = np.stack([data[c][2] for c in configs])
    F1 = np.stack([data[c][3] for c in configs])

    # 1. configuration level
    cfg = {"strict@5": S.mean(1), "answer@5": A.mean(1), "EM": EM.mean(1), "F1": F1.mean(1)}
    cfg_corr = {m: {"EM": corr(cfg[m], cfg["EM"]), "F1": corr(cfg[m], cfg["F1"])} for m in ("strict@5", "answer@5")}

    # 2. question level, bootstrap over questions
    rng = np.random.default_rng(args.seed)
    point = {(m, y): corr(X.ravel(), Y.ravel()) for m, X in (("strict@5", S), ("answer@5", A))
             for y, Y in (("EM", EM), ("F1", F1))}
    boot = {key: [] for key in point}
    diff = {"EM": [], "F1": []}
    for _ in range(args.n_boot):
        i = rng.integers(0, n, n)
        vals = {}
        for (m, y) in point:
            X = S if m == "strict@5" else A
            Y = EM if y == "EM" else F1
            vals[(m, y)] = corr(X[:, i].ravel(), Y[:, i].ravel())
            boot[(m, y)].append(vals[(m, y)])
        for y in diff:
            diff[y].append(vals[("answer@5", y)] - vals[("strict@5", y)])
    ci = lambda v: [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731

    # 3. EM / F1 by retrieval situation, all 7,000 pairs pooled
    s, a, em, f1 = S.ravel(), A.ravel(), EM.ravel(), F1.ravel()
    cells = [("gold in top 5", s == 1), ("answer only (gold missing, answer present)", (s == 0) & (a == 1)),
             ("neither (no passage has the answer)", (s == 0) & (a == 0))]
    cell_rows = []
    for name, m in cells:
        qi = np.tile(np.arange(n), len(configs))[m]
        e = em[m]
        # bootstrap the cell's EM rate over questions
        bs = []
        for _ in range(500):
            pick = rng.integers(0, n, n)
            w = np.bincount(pick, minlength=n)[qi]
            if w.sum():
                bs.append(float((e * w).sum() / w.sum()))
        cell_rows.append({"situation": name, "pairs": int(m.sum()), "share": round(float(m.mean()), 3),
                          "EM": round(float(e.mean()), 3), "EM_ci": ci(bs), "F1": round(float(f1[m].mean()), 3)})

    # report
    L = [f"Which retrieval metric predicts Llama's answers? {n:,} eval questions x {len(configs)} configurations", "",
         "1) Configuration level (7 configurations): correlation with answer accuracy", "",
         "| Metric | r with EM | r with F1 |", "|---|---|---|"]
    for m in ("strict@5", "answer@5"):
        L.append(f"| {m} | {cfg_corr[m]['EM']:.3f} | {cfg_corr[m]['F1']:.3f} |")
    L += ["", f"2) Question level ({S.size:,} question-configuration pairs), 95% CI over questions", "",
          "| Metric | r with EM [CI] | r with F1 [CI] |", "|---|---|---|"]
    for m in ("strict@5", "answer@5"):
        L.append(f"| {m} | {point[(m, 'EM')]:.3f} {ci(boot[(m, 'EM')])} | {point[(m, 'F1')]:.3f} {ci(boot[(m, 'F1')])} |")
    L.append(f"| answer@5 minus strict@5 | {np.mean(diff['EM']):+.3f} {ci(diff['EM'])} | "
             f"{np.mean(diff['F1']):+.3f} {ci(diff['F1'])} |")
    L += ["", "3) Llama's accuracy in each retrieval situation (all pairs pooled)", "",
          "| Situation | Pairs | Share | EM [95% CI] | F1 |", "|---|---|---|---|---|"]
    for r in cell_rows:
        L.append(f"| {r['situation']} | {r['pairs']:,} | {100 * r['share']:.1f}% | "
                 f"{100 * r['EM']:.1f}% [{100 * r['EM_ci'][0]:.1f}–{100 * r['EM_ci'][1]:.1f}] | {100 * r['F1']:.1f}% |")
    L += ["", "Per configuration:", "", "| Config | strict@5 | answer@5 | EM | F1 |", "|---|---|---|---|---|"]
    for j, c in enumerate(configs):
        L.append(f"| {c} | {cfg['strict@5'][j]:.3f} | {cfg['answer@5'][j]:.3f} | {cfg['EM'][j]:.3f} | {cfg['F1'][j]:.3f} |")
    table = "\n".join(L)

    out = res_dir / "llm"
    (out / "metric_vs_answers.md").write_text(table + "\n")
    (out / "metric_vs_answers.json").write_text(json.dumps({
        "config_level": cfg_corr,
        "question_level": {f"{m}|{y}": {"r": point[(m, y)], "ci": ci(boot[(m, y)])} for (m, y) in point},
        "answer_minus_strict": {y: {"mean": float(np.mean(v)), "ci": ci(v)} for y, v in diff.items()},
        "cells": cell_rows}, indent=2))
    print(table)
    print(f"\nsaved {out / 'metric_vs_answers.md'} and .json")


if __name__ == "__main__":
    main()
