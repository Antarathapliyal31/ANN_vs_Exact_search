"""Step 4a: embed the questions with the same model used for the passages.

BGE recommends prefixing short queries with an instruction so the question vector lands
where the model learned to look for matching passages. Passages get no prefix.

Usage:
  python scripts/embed_questions.py                                 # BGE-small
  python scripts/embed_questions.py --model BAAI/bge-base-en-v1.5   # BGE-base

Output (data/emb/<model-short-name>/):
  questions.npy        float32 [n_questions, dim], L2-normalized
  question_qids.npy    question ids, same row order (from questions_all.jsonl)

Uses only PyTorch (no FAISS).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--questions", default="data/questions_all.jsonl")
    ap.add_argument("--out_root", default="data/emb")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--no_instruction", action="store_true", help="embed raw questions without the BGE prefix")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer
    device = args.device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available() else "cpu")

    questions = [json.loads(line) for line in open(args.questions)]
    prefix = "" if args.no_instruction else BGE_QUERY_INSTRUCTION
    texts = [prefix + q["question"] for q in questions]
    qids = np.array([q["qid"] for q in questions])

    out = Path(args.out_root) / args.model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(args.model, device=device)
    t = time.time()
    vecs = model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
    np.save(out / "questions.npy", vecs)
    np.save(out / "question_qids.npy", qids)
    print(f"embedded {len(texts):,} questions in {time.time() - t:.1f}s on {device} -> {out/'questions.npy'} {vecs.shape}")
    print(f"example input: {texts[0]!r}")


if __name__ == "__main__":
    main()
