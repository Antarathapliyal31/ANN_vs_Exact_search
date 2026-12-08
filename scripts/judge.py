"""Step 8c: re-score Llama's answers with an LLM judge (Claude), which accepts correct answers
worded differently ("Steelers" for "Pittsburgh Steelers"), unlike exact match (EM).

Compares two configurations on the 1,000 eval questions (default: exact search vs the best HNSW
setup for answers, efSearch 128 + fusion of 20). Reads the answers answer.py already wrote, so
Llama does not run again.

  - An answer that is already an exact match counts as correct without asking the judge.
  - Every other answer goes to the judge once (identical answers across configurations are judged
    once), and the verdict is cached, so a stopped run resumes where it left off.
  - Report: judge accuracy per configuration with 95% bootstrap CIs, the paired difference
    vs the first configuration, and how many EM misses the judge accepted (with examples to check).

Usage (needs an Anthropic API key in the environment):
  export ANTHROPIC_API_KEY=sk-ant-...
  python scripts/judge.py --limit 20      # quick test
  python scripts/judge.py                 # full run

Outputs (data/results/<model>/llm/):
  judge_cache_<judge model>.jsonl        one line per judged answer (resumable)
  judge_summary.md / .json               the comparison table
Uses only numpy + requests.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests

DEFAULT_CONFIGS = "exact_top200_rows,hnsw_M32_efc200_ef128_fuse20_rows"
API_URL = "https://api.anthropic.com/v1/messages"

SYSTEM = ("You grade answers to trivia questions. Given a question, the accepted gold answers and a "
          "predicted answer, decide whether the prediction gives the same answer as at least one gold "
          "answer. Accept different wording, abbreviations, extra or missing words that do not change "
          "the meaning, and different but equivalent formats of names, dates and numbers. Reject answers "
          "that name a different entity, are vaguer than the gold answer, or hedge between options. "
          "Reply with exactly one word: CORRECT or INCORRECT.")


def boot_ci(x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def judge_key(question, answers, pred):
    s = json.dumps([question, sorted(answers), pred.strip().lower()], ensure_ascii=False)
    return hashlib.sha1(s.encode()).hexdigest()


def parse_verdict(text):
    """True / False from the judge's reply, or None if it gave no clear verdict."""
    t = (text or "").strip().upper()
    if "INCORRECT" in t or t.startswith("INCORR"):
        return False
    if "CORRECT" in t:
        return True
    return None


def ask_judge(api_key, model, question, answers, pred, retries=6):
    prompt = (f"Question: {question}\nGold answers: {' | '.join(answers)}\n"
              f"Predicted answer: {pred}\n\nIs the predicted answer correct?")
    body = {"model": model, "max_tokens": 300, "system": SYSTEM,
            "messages": [{"role": "user", "content": prompt}]}
    headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    for attempt in range(retries):
        r = requests.post(API_URL, headers=headers, json=body, timeout=60)
        if r.status_code in (429, 500, 502, 503, 529):
            time.sleep(2 ** attempt)
            continue
        if r.status_code != 200:
            sys.exit(f"API error {r.status_code}: {r.text[:300]}")
        text = "".join(b.get("text", "") for b in r.json()["content"] if b.get("type") == "text")
        if parse_verdict(text) is None and attempt < retries - 1:
            continue                      # empty or unclear reply: ask again
        return text.strip().upper()
    sys.exit("API kept refusing (rate limit or overload). Wait a minute and rerun; finished answers are cached.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default="data/results/bge-small-en-v1.5")
    ap.add_argument("--configs", default=DEFAULT_CONFIGS, help="comma list; the first is the baseline")
    ap.add_argument("--model", default="claude-haiku-5-5", help="judge model")
    ap.add_argument("--workers", type=int, default=4, help="parallel API calls")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (quick test)")
    ap.add_argument("--n_examples", type=int, default=10, help="EM misses accepted by the judge to print")
    args = ap.parse_args()

    out_dir = Path(args.res_dir) / "llm"
    configs = args.configs.split(",")
    rows = {}
    for c in configs:
        f = out_dir / f"answers_{c}.jsonl"
        if not f.exists():
            sys.exit(f"{f} not found: run answer.py first.")
        rows[c] = [json.loads(l) for l in open(f)][: args.limit]
    qids = [r["qid"] for r in rows[configs[0]]]
    for c in configs[1:]:
        if [r["qid"] for r in rows[c]] != qids:
            sys.exit(f"{c} has a different question order from {configs[0]}.")

    # which answers need the judge (EM misses with a non-empty prediction), deduplicated
    need = {}
    for c in configs:
        for r in rows[c]:
            if r["em"] < 1 and r["pred"].strip():
                need[judge_key(r["question"], r["answers"], r["pred"])] = r

    cache_file = out_dir / f"judge_cache_{args.model}.jsonl"
    cache = {}
    if cache_file.exists():
        for line in open(cache_file):
            d = json.loads(line)
            if parse_verdict(d.get("raw")) is not None:   # unclear replies are asked again
                cache[d["key"]] = d
    todo = [k for k in need if k not in cache]
    n_answers = len(configs) * len(qids)
    print(f"{n_answers:,} answers; {n_answers - sum(r['em'] >= 1 for c in configs for r in rows[c]):,} are not "
          f"exact matches -> {len(need):,} distinct to judge; cached {len(need) - len(todo):,}; to ask {len(todo):,}")

    if todo:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            sys.exit("ANTHROPIC_API_KEY is not set. Run: export ANTHROPIC_API_KEY=sk-ant-...  then rerun.")
        t0 = time.time()
        with open(cache_file, "a") as fh, ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(ask_judge, api_key, args.model, need[k]["question"], need[k]["answers"],
                                need[k]["pred"]): k for k in todo}
            for n, fut in enumerate(as_completed(futs), 1):
                k = futs[fut]
                raw = fut.result()
                rec = {"key": k, "raw": raw, "correct": bool(parse_verdict(raw))}
                cache[k] = rec
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                if n % 100 == 0 or n == len(todo):
                    print(f"  {n:,}/{len(todo):,} judged ({time.time() - t0:.0f}s)")
        odd = [cache[k]["raw"] for k in todo if parse_verdict(cache[k]["raw"]) is None]
        if odd:
            print(f"WARNING: {len(odd)} replies had no clear verdict even after retries, e.g. {odd[:3]}; "
                  f"they count as incorrect. Rerun to ask them again.")

    # ---------- score ----------
    judged = {}
    for c in configs:
        v = []
        for r in rows[c]:
            if r["em"] >= 1:
                v.append(1.0)
            elif not r["pred"].strip():
                v.append(0.0)
            else:
                v.append(float(cache[judge_key(r["question"], r["answers"], r["pred"])]["correct"]))
        judged[c] = np.array(v)
    em = {c: np.array([r["em"] for r in rows[c]], dtype=float) for c in configs}

    base = configs[0]
    table = []
    for c in configs:
        d = judged[c] - judged[base]
        rescued = int(((em[c] < 1) & (judged[c] == 1)).sum())
        table.append({"config": c, "EM": round(float(em[c].mean()), 4), "EM_ci": boot_ci(em[c]),
                      "judge": round(float(judged[c].mean()), 4), "judge_ci": boot_ci(judged[c]),
                      "d_judge_vs_base": round(float(d.mean()), 4), "d_ci": boot_ci(d),
                      "em_misses_accepted": rescued, "em_misses": int((em[c] < 1).sum())})

    lines = [f"LLM judge: {args.model} | {len(qids):,} eval questions | Llama 3.1 8B answers from answer.py", "",
             f"| Config | EM [95% CI] | Judge accuracy [95% CI] | Δ judge vs {base} [CI] | EM misses the judge accepted |",
             "|---|---|---|---|---|"]
    for t in table:
        lines.append(f"| {t['config']} | {t['EM']:.3f} [{t['EM_ci'][0]:.3f}–{t['EM_ci'][1]:.3f}] | "
                     f"{t['judge']:.3f} [{t['judge_ci'][0]:.3f}–{t['judge_ci'][1]:.3f}] | "
                     f"{t['d_judge_vs_base']:+.3f} [{t['d_ci'][0]:+.3f}, {t['d_ci'][1]:+.3f}] | "
                     f"{t['em_misses_accepted']:,} of {t['em_misses']:,} |")
    text = "\n".join(lines)
    (out_dir / "judge_summary.md").write_text(text + "\n")
    (out_dir / "judge_summary.json").write_text(json.dumps(
        {"judge": args.model, "n_questions": len(qids), "rows": table}, indent=2))
    print("\n" + text)

    # examples to sanity-check the judge
    print(f"\nExamples the judge accepted although EM = 0 ({base}); check that they look right:")
    shown = 0
    for r, j in zip(rows[base], judged[base]):
        if r["em"] < 1 and j == 1:
            print(f"  Q: {r['question']}\n     pred: {r['pred']!r}  | gold: {r['answers']}")
            shown += 1
            if shown == args.n_examples:
                break
    print(f"\nsaved {out_dir / 'judge_summary.md'} and .json")


if __name__ == "__main__":
    main()
