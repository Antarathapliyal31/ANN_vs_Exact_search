"""Step 8: answer the 1,000 eval questions with a local LLM (Ollama) and score the answers.

For each retrieval configuration, Llama reads the top-5 passages and answers in a few words.
Answers are cached by (question, exact top-5 passages), so configurations that hand Llama the
same five passages reuse the same answer instead of generating it again.

Scoring (standard SQuAD/NQ): lowercase, remove punctuation and articles, then
  exact match (EM) = prediction equals any gold answer
  F1               = best word-overlap F1 against any gold answer
with 95% bootstrap CIs and a paired comparison against the first configuration (exact search).

Usage (Ollama app running, model pulled with: ollama pull llama3.1:8b):
  python scripts/answer.py
  python scripts/answer.py --configs exact_top200_rows,hnsw_M32_efc200_ef64_fuse10_rows

Outputs (data/results/<model>/llm/):
  cache_<llm>.jsonl               one line per generated answer (resumable)
  answers_<config>.jsonl          per-question prediction, gold answers, EM, F1
  llm_summary.md / .json          the comparison table
Uses only numpy + requests (no FAISS, no PyTorch).
"""
import argparse
import csv
import hashlib
import json
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import requests

csv.field_size_limit(sys.maxsize)

DEFAULT_CONFIGS = ",".join([
    "exact_top200_rows",                    # baseline (must be first: everything is compared to it)
    "exact_top200_fuse20_rows",             # best-accuracy region
    "hnsw_M32_efc200_ef10_rows",            # fastest, lowest recall
    "hnsw_M32_efc200_ef32_fuse10_rows",     # matched exact on retrieval, ~3x faster
    "hnsw_M32_efc200_ef64_fuse10_rows",     # beat exact on retrieval, ~3x faster
    "hnsw_M32_efc200_ef128_fuse20_rows",    # sweet spot
    "exact_top200_rr50_rows",               # reranker alone (hurt retrieval): does it hurt answers?
])

SYSTEM = ("You answer questions using the provided Wikipedia passages. "
          "Reply with only the short answer (a name, date, number or short phrase), "
          "with no explanation and no full sentence.")


# ---------- answer normalization and scoring (SQuAD / NQ standard) ----------
def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, golds):
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds))


def f1_score(pred, golds):
    best = 0.0
    p_toks = normalize_answer(pred).split()
    for g in golds:
        g_toks = normalize_answer(g).split()
        common = Counter(p_toks) & Counter(g_toks)
        same = sum(common.values())
        if same == 0:
            continue
        prec, rec = same / len(p_toks), same / len(g_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def clean_prediction(text):
    """Keep the first line, drop a leading 'Answer:' and a trailing period."""
    text = text.strip().split("\n")[0].strip()
    text = re.sub(r"^(answer|a)\s*:\s*", "", text, flags=re.I)
    return text.rstrip(".").strip()


def boot_ci(x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


# ---------- data loading ----------
def load_texts(corpus_path, rows_needed):
    texts = {}
    with open(corpus_path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row, (pid, title, text) in enumerate(reader):
            if row in rows_needed:
                texts[row] = (title, text)
    return texts


def config_top5(res_dir, name, eval_q, pos_all):
    """Top-5 rows for each eval question from a result file (all-question or eval-subset file)."""
    arr = np.load(res_dir / f"{name}.npy")
    if arr.shape[0] == len(eval_q):          # eval-subset file, already in eval order
        return arr[:, :5]
    idx = np.array([pos_all[q["qid"]] for q in eval_q])
    return arr[idx, :5]


def build_prompt(question, passages):
    blocks = [f"[{i + 1}] {title}\n{text}" for i, (title, text) in enumerate(passages)]
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


def ask_ollama(url, model, prompt, num_predict, timeout=120):
    r = requests.post(f"{url}/api/chat", timeout=timeout, json={
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0, "seed": 0, "num_predict": num_predict, "num_ctx": 4096},
    })
    r.raise_for_status()
    return r.json()["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default="data/results/bge-small-en-v1.5")
    ap.add_argument("--questions_all", default="data/questions_all.jsonl")
    ap.add_argument("--questions_eval", default="data/questions_eval.jsonl")
    ap.add_argument("--corpus", default="data/corpus.tsv")
    ap.add_argument("--configs", default=DEFAULT_CONFIGS, help="comma list of result names; the first is the baseline")
    ap.add_argument("--llm", default="llama3.1:8b")
    ap.add_argument("--ollama_url", default="http://localhost:11434")
    ap.add_argument("--num_predict", type=int, default=32, help="max tokens per answer")
    ap.add_argument("--limit", type=int, default=None, help="only the first N eval questions (quick test)")
    args = ap.parse_args()

    res_dir = Path(args.res_dir)
    out_dir = res_dir / "llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = args.configs.split(",")

    eval_q = [json.loads(l) for l in open(args.questions_eval)][: args.limit]
    pos_all = {json.loads(l)["qid"]: i for i, l in enumerate(open(args.questions_all))}
    top5 = {c: config_top5(res_dir, c, eval_q, pos_all) for c in configs}

    # unique contexts across all configurations -> how many answers must actually be generated
    keys = {c: [f"{q['qid']}|{','.join(map(str, rows))}" for q, rows in zip(eval_q, top5[c])] for c in configs}
    unique = sorted(set(k for ks in keys.values() for k in ks))
    print(f"{len(eval_q):,} questions x {len(configs)} configurations = {len(eval_q) * len(configs):,} answers, "
          f"but only {len(unique):,} distinct (question, top-5) contexts to generate")

    # cache (resumable)
    cache_file = out_dir / f"cache_{args.llm.replace(':', '_')}.jsonl"
    cache = {}
    if cache_file.exists():
        for line in open(cache_file):
            d = json.loads(line)
            cache[d["key"]] = d
    todo = [k for k in unique if k not in cache]
    print(f"already cached: {len(unique) - len(todo):,}; to generate: {len(todo):,}")

    if todo:
        try:
            requests.get(f"{args.ollama_url}/api/tags", timeout=5).raise_for_status()
        except Exception:
            sys.exit(f"Can't reach Ollama at {args.ollama_url}. Open the Ollama app (or run `ollama serve`) and retry.")
        rows_needed = {int(r) for k in todo for r in k.split("|")[1].split(",")}
        texts = load_texts(args.corpus, rows_needed)
        qtext = {q["qid"]: q["question"] for q in eval_q}
        ask_ollama(args.ollama_url, args.llm, "Say OK.", 4)  # warm-up: loads the model into memory
        t0 = time.time()
        with open(cache_file, "a") as fh:
            for n, k in enumerate(todo, 1):
                qid, rows = k.split("|")
                passages = [texts[int(r)] for r in rows.split(",")]
                t = time.perf_counter()
                raw = ask_ollama(args.ollama_url, args.llm, build_prompt(qtext[qid], passages), args.num_predict)
                ms = (time.perf_counter() - t) * 1000
                rec = {"key": k, "raw": raw, "pred": clean_prediction(raw), "ms": round(ms, 1)}
                cache[k] = rec
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                if n % 50 == 0 or n == len(todo):
                    el = time.time() - t0
                    print(f"  {n:,}/{len(todo):,} generated  ({el / n:.2f} s/answer, "
                          f"~{(len(todo) - n) * el / n / 60:.0f} min left)")

    # ---------- score every configuration ----------
    results = {}
    for c in configs:
        em = np.array([exact_match(cache[k]["pred"], q["answers"]) for k, q in zip(keys[c], eval_q)])
        f1 = np.array([f1_score(cache[k]["pred"], q["answers"]) for k, q in zip(keys[c], eval_q)])
        results[c] = (em, f1)
        with open(out_dir / f"answers_{c}.jsonl", "w") as fh:
            for k, q, e, f in zip(keys[c], eval_q, em, f1):
                fh.write(json.dumps({"qid": q["qid"], "question": q["question"], "pred": cache[k]["pred"],
                                     "answers": q["answers"], "em": e, "f1": round(f, 4)}) + "\n")

    base_em, base_f1 = results[configs[0]]
    llm_ms = [cache[k]["ms"] for k in unique if "ms" in cache[k]]
    rows = []
    for c in configs:
        em, f1 = results[c]
        rows.append({"config": c, "EM": round(float(em.mean()), 4), "EM_ci": boot_ci(em),
                     "F1": round(float(f1.mean()), 4), "F1_ci": boot_ci(f1),
                     "dEM_vs_base": round(float((em - base_em).mean()), 4), "dEM_ci": boot_ci(em - base_em),
                     "dF1_vs_base": round(float((f1 - base_f1).mean()), 4), "dF1_ci": boot_ci(f1 - base_f1)})
    lines = [f"LLM: {args.llm} | {len(eval_q):,} eval questions | top-5 passages | "
             f"median generation {np.median(llm_ms):.0f} ms/answer", "",
             f"| Config | EM [95% CI] | F1 [95% CI] | Δ EM vs {configs[0]} [CI] | Δ F1 [CI] |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['config']} | {r['EM']:.3f} [{r['EM_ci'][0]:.3f}–{r['EM_ci'][1]:.3f}] | "
                     f"{r['F1']:.3f} [{r['F1_ci'][0]:.3f}–{r['F1_ci'][1]:.3f}] | "
                     f"{r['dEM_vs_base']:+.3f} [{r['dEM_ci'][0]:+.3f}, {r['dEM_ci'][1]:+.3f}] | "
                     f"{r['dF1_vs_base']:+.3f} [{r['dF1_ci'][0]:+.3f}, {r['dF1_ci'][1]:+.3f}] |")
    table = "\n".join(lines)
    (out_dir / "llm_summary.md").write_text(table + "\n")
    (out_dir / "llm_summary.json").write_text(json.dumps(
        {"llm": args.llm, "n_questions": len(eval_q), "median_llm_ms": float(np.median(llm_ms)), "rows": rows}, indent=2))
    print("\n" + table)
    print(f"\nsaved {out_dir / 'llm_summary.md'} and per-question answers in {out_dir}/")


if __name__ == "__main__":
    main()
