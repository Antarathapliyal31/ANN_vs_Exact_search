"""Step 2b: build the evaluation corpus and question files.

Corpus = for every NQ dev question:
           gold passages (contain the answer)
         + DPR hard negatives (BM25 look-alikes without the answer)
         + same-article neighbors of each gold passage (adjacent 100-word chunks)
       + random Wikipedia passages as filler, up to --corpus_size.

Outputs (in data/):
  corpus.tsv              id \t title \t text      (one passage per line)
  questions_all.jsonl     every usable dev question (for cheap retrieval metrics)
  questions_eval.jsonl    random subset of --n_eval questions (for LLM answering)
  corpus_stats.json       counts of each passage type

Everything is read straight from the .gz files, streamed line by line.
"""
import argparse
import csv
import gzip
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

csv.field_size_limit(sys.maxsize)

TOTAL_WIKI_PASSAGES = 21_015_324  # rows in DPR's psgs_w100.tsv (ids 1..N)


def load_questions(path, max_hard_neg):
    """Read DPR's biencoder dev file and keep questions that have a gold passage id."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        raw = json.load(f)

    questions, skipped = [], 0
    for i, item in enumerate(raw):
        gold = [c["passage_id"] for c in item.get("positive_ctxs", []) if c.get("passage_id")]
        if not gold:
            skipped += 1
            continue
        hard = [c["passage_id"] for c in item.get("hard_negative_ctxs", []) if c.get("passage_id")]
        hard = list(dict.fromkeys(h for h in hard if h not in gold))[:max_hard_neg]  # dedupe, keep order
        questions.append({
            "qid": f"nq_dev_{i}",
            "question": item["question"],
            "answers": item["answers"],
            "gold_ids": [str(g) for g in gold],
            "hard_neg_ids": [str(h) for h in hard],
        })
    return questions, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="data/raw")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--corpus_size", type=int, default=2_000_000)
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--max_hard_neg", type=int, default=30)
    ap.add_argument("--neighbor_window", type=int, default=2,
                    help="add passages id-w..id+w around each gold passage (same article only)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total_wiki", type=int, default=TOTAL_WIKI_PASSAGES,
                    help="number of rows in psgs_w100.tsv (only change for testing)")
    args = ap.parse_args()

    raw, out = Path(args.raw_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- 1. questions ------------------------------------------------------
    questions, skipped = load_questions(raw / "biencoder-nq-dev.json.gz", args.max_hard_neg)
    if not questions:
        sys.exit("No questions with passage_id found. Send the first record of the JSON file to debug.")
    print(f"questions with a gold passage: {len(questions)} (skipped {skipped} without one)")

    gold_ids = {g for q in questions for g in q["gold_ids"]}
    hard_ids = {h for q in questions for h in q["hard_neg_ids"]} - gold_ids
    neighbor_candidates = set()
    for g in gold_ids:
        gi = int(g)
        for d in range(-args.neighbor_window, args.neighbor_window + 1):
            if d != 0 and gi + d >= 1:
                neighbor_candidates.add(str(gi + d))
    neighbor_candidates -= gold_ids | hard_ids

    # ---- 2. random filler ids ---------------------------------------------
    special = gold_ids | hard_ids | neighbor_candidates
    n_filler = args.corpus_size - len(special)
    rng = np.random.default_rng(args.seed)
    filler_ids = set()
    while len(filler_ids) < n_filler:  # sample until we have enough non-special ids
        draw = rng.integers(1, args.total_wiki + 1, size=n_filler - len(filler_ids) + 10_000)
        filler_ids.update(str(x) for x in draw)
        filler_ids -= special
    filler_ids = set(list(filler_ids)[:n_filler])
    print(f"gold={len(gold_ids)}  hard_neg={len(hard_ids)}  "
          f"neighbor_candidates={len(neighbor_candidates)}  filler={len(filler_ids)}")

    # ---- 3. one streaming pass over Wikipedia -----------------------------
    gold_titles = {}
    pending_neighbors = {}  # id -> (title, text), kept only if title matches its gold passage
    counts = {"gold": 0, "hard_neg": 0, "neighbor": 0, "filler": 0}
    seen_rows = 0

    corpus_path = out / "corpus.tsv"
    with gzip.open(raw / "psgs_w100.tsv.gz", "rt", encoding="utf-8") as fin, \
            open(corpus_path, "w", encoding="utf-8", newline="") as fout:
        reader = csv.reader(fin, delimiter="\t")
        writer = csv.writer(fout, delimiter="\t")
        writer.writerow(["id", "title", "text"])
        next(reader)  # header: id, text, title
        for row in reader:
            seen_rows += 1
            pid, text, title = row[0], row[1], row[2]
            if pid in gold_ids:
                writer.writerow([pid, title, text]); counts["gold"] += 1
                gold_titles[pid] = title
            elif pid in hard_ids:
                writer.writerow([pid, title, text]); counts["hard_neg"] += 1
            elif pid in neighbor_candidates:
                pending_neighbors[pid] = (title, text)
            elif pid in filler_ids:
                writer.writerow([pid, title, text]); counts["filler"] += 1
            if seen_rows % 2_000_000 == 0:
                print(f"  scanned {seen_rows:,} passages ({time.time() - t0:.0f}s)")

        # An adjacent passage counts as a "neighbor" hard negative only if it comes from the
        # same article as the gold passage. The rest are ordinary passages, kept as filler,
        # so the corpus still has exactly --corpus_size passages.
        for pid, (title, text) in pending_neighbors.items():
            pi = int(pid)
            same_article = any(
                gold_titles.get(str(pi + d)) == title
                for d in range(-args.neighbor_window, args.neighbor_window + 1) if d != 0
            )
            writer.writerow([pid, title, text])
            counts["neighbor" if same_article else "filler"] += 1

    if seen_rows != args.total_wiki:
        print(f"WARNING: expected {args.total_wiki:,} rows, saw {seen_rows:,}")
    missing_gold = len(gold_ids) - counts["gold"]
    if missing_gold:
        print(f"WARNING: {missing_gold} gold passages not found in the Wikipedia file")

    # ---- 4. question files -------------------------------------------------
    for q in questions:
        q["neighbor_ids"] = [
            str(int(g) + d) for g in q["gold_ids"]
            for d in range(-args.neighbor_window, args.neighbor_window + 1)
            if d != 0 and str(int(g) + d) in pending_neighbors
            and gold_titles.get(g) == pending_neighbors[str(int(g) + d)][0]
        ]
    with open(out / "questions_all.jsonl", "w") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")

    eval_qs = list(questions)
    random.Random(args.seed).shuffle(eval_qs)
    eval_qs = sorted(eval_qs[: args.n_eval], key=lambda q: int(q["qid"].split("_")[-1]))
    with open(out / "questions_eval.jsonl", "w") as f:
        for q in eval_qs:
            f.write(json.dumps(q) + "\n")

    stats = {
        "questions_all": len(questions),
        "questions_eval": len(eval_qs),
        "corpus_total": sum(counts.values()),
        **{f"corpus_{k}": v for k, v in counts.items()},
        "wiki_rows_scanned": seen_rows,
        "seed": args.seed,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (out / "corpus_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
