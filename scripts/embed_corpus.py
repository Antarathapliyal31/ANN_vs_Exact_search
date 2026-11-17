"""Step 3: embed every corpus passage with a sentence-embedding model and save to disk.

Usage:
  python scripts/embed_corpus.py                                  # BGE-small, 384-d
  python scripts/embed_corpus.py --model BAAI/bge-base-en-v1.5    # BGE-base, 768-d

Output (data/emb/<model-short-name>/):
  passages.npy     float32 matrix [n_passages, dim], L2-normalized (cosine = inner product)
  ids.npy          passage ids, same row order as passages.npy
  info.json        model, dim, count, time taken

Resumable: work is saved in chunks (data/emb/<name>/chunks/). If the run stops,
start it again and finished chunks are skipped.

Uses only PyTorch (no FAISS), so the OpenMP conflict does not apply here.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

csv.field_size_limit(sys.maxsize)


def passage_text(title, text):
    """How a passage is shown to the embedding model: title on top, then the text."""
    return f"{title}\n{text}"


def read_chunks(corpus_path, chunk_size):
    """Yield (chunk_index, ids, texts) from corpus.tsv without loading it all at once."""
    with open(corpus_path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header: id, title, text
        ids, texts, idx = [], [], 0
        for pid, title, text in reader:
            ids.append(pid)
            texts.append(passage_text(title, text))
            if len(ids) == chunk_size:
                yield idx, ids, texts
                ids, texts, idx = [], [], idx + 1
        if ids:
            yield idx, ids, texts


def load_model(name, device, max_len, fp16):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(name, device=device)
    model.max_seq_length = max_len
    if fp16:
        model = model.half()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--corpus", default="data/corpus.tsv")
    ap.add_argument("--out_root", default="data/emb")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--chunk_size", type=int, default=100_000, help="passages saved per checkpoint")
    ap.add_argument("--max_len", type=int, default=256, help="max tokens per passage (100 words ~ 130-150 tokens)")
    ap.add_argument("--device", default=None, help="mps / cpu / cuda (default: best available)")
    ap.add_argument("--fp16", action="store_true", help="half precision: faster, tiny accuracy change")
    ap.add_argument("--limit_chunks", type=int, default=None, help="only embed the first N chunks (for a quick test)")
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available() else "cpu")

    short = args.model.split("/")[-1]
    out = Path(args.out_root) / short
    chunk_dir = out / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    print(f"model={args.model}  device={device}  out={out}")
    model = load_model(args.model, device, args.max_len, args.fp16)
    dim = model.get_sentence_embedding_dimension()
    print(f"embedding dimension: {dim}")

    t_start = time.time()
    done_now = 0
    n_chunks = 0
    for idx, ids, texts in read_chunks(args.corpus, args.chunk_size):
        if args.limit_chunks is not None and idx >= args.limit_chunks:
            break
        n_chunks = idx + 1
        vec_file = chunk_dir / f"chunk_{idx:04d}.npy"
        id_file = chunk_dir / f"chunk_{idx:04d}_ids.npy"
        if vec_file.exists() and id_file.exists():
            print(f"chunk {idx}: already done, skipping")
            continue

        t = time.time()
        vecs = model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        np.save(id_file, np.array(ids))
        np.save(vec_file, vecs)  # vectors saved last, so a chunk only counts as done when complete
        done_now += len(ids)
        rate = len(ids) / (time.time() - t)
        print(f"chunk {idx}: {len(ids):,} passages in {time.time() - t:.0f}s "
              f"({rate:.0f} passages/s)")

    # ---- merge chunks into one matrix ---------------------------------------
    vec_files = sorted(chunk_dir.glob("chunk_[0-9][0-9][0-9][0-9].npy"))[:n_chunks]
    total = sum(np.load(f, mmap_mode="r").shape[0] for f in vec_files)
    merged = np.lib.format.open_memmap(out / "passages.npy", mode="w+", dtype=np.float32, shape=(total, dim))
    all_ids, row = [], 0
    for f in vec_files:
        v = np.load(f, mmap_mode="r")
        merged[row:row + len(v)] = v
        row += len(v)
        all_ids.append(np.load(str(f).replace(".npy", "_ids.npy")))
    merged.flush()
    ids = np.concatenate(all_ids)
    np.save(out / "ids.npy", ids)

    norms = np.linalg.norm(merged[: min(1000, total)], axis=1)
    info = {
        "model": args.model, "dim": dim, "n_passages": int(total),
        "device": device, "fp16": args.fp16, "max_len": args.max_len,
        "embedded_this_run": done_now,
        "minutes_this_run": round((time.time() - t_start) / 60, 1),
        "norm_check_min_max": [round(float(norms.min()), 4), round(float(norms.max()), 4)],
    }
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    print(f"saved {out/'passages.npy'} ({merged.nbytes / 1e9:.2f} GB) and ids.npy")


if __name__ == "__main__":
    main()
