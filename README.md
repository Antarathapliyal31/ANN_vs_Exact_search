# Recovering Lost Recall: Reranking ANN Retrieval for RAG

Does fast approximate nearest neighbor search (HNSW) plus a cross-encoder reranker
match the answer accuracy of exact search in a RAG pipeline, at lower latency?

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_env.py
```
