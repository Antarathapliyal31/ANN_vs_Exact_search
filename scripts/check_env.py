"""Step 1 sanity check: confirms every library the project needs works on this machine."""
import platform
import shutil
import sys
import time


def main():
    print(f"Python      : {sys.version.split()[0]} ({platform.machine()})")

    import numpy as np
    print(f"numpy       : {np.__version__}")

    import faiss
    print(f"faiss       : {faiss.__version__}")

    import torch
    mps = torch.backends.mps.is_available()
    print(f"torch       : {torch.__version__} | Apple GPU (MPS) available: {mps}")

    # Tiny FAISS test: exact search vs HNSW on random vectors
    d, n = 384, 20000
    rng = np.random.default_rng(0)
    xb = rng.standard_normal((n, d)).astype("float32")
    faiss.normalize_L2(xb)
    xq = xb[:100].copy()

    flat = faiss.IndexFlatIP(d)
    flat.add(xb)
    _, exact_ids = flat.search(xq, 10)

    hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 100
    hnsw.add(xb)
    for ef in (10, 64):
        hnsw.hnsw.efSearch = ef
        _, ids = hnsw.search(xq, 10)
        recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ids, exact_ids)])
        print(f"faiss HNSW  : efSearch={ef:<3} recall@10 vs exact = {recall:.3f}")

    # Embedding model test
    from sentence_transformers import SentenceTransformer, CrossEncoder
    device = "mps" if mps else "cpu"
    t = time.time()
    emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
    v = emb.encode(["who wrote the declaration of independence"], normalize_embeddings=True)
    print(f"bge-small   : dim={v.shape[1]} on {device} ({time.time() - t:.1f}s incl. download)")

    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=device)
    s = ce.predict([("who wrote the declaration of independence",
                     "Thomas Jefferson drafted the Declaration of Independence.")])
    print(f"reranker    : MiniLM cross-encoder score = {float(s[0]):.2f}")

    free_gb = shutil.disk_usage(".").free / 1e9
    print(f"disk free   : {free_gb:.0f} GB (need ~40 GB)")

    # Local LLM runtime
    print(f"ollama      : {'found' if shutil.which('ollama') else 'NOT installed'}")


if __name__ == "__main__":
    main()
