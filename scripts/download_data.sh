#!/usr/bin/env bash
# Step 2a: download DPR's Natural Questions dev set and Wikipedia passages.
# Resumable: if the download stops, just run this script again.
set -euo pipefail

mkdir -p data/raw
cd data/raw

echo "1/2  NQ dev questions + gold passages + hard negatives (small)"
curl -L -C - -o biencoder-nq-dev.json.gz \
  https://dl.fbaipublicfiles.com/dpr/data/retriever/biencoder-nq-dev.json.gz

echo "2/2  Wikipedia, 21M passages of 100 words (~4.5 GB, takes a while)"
curl -L -C - -o psgs_w100.tsv.gz \
  https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz

echo "Done. Files:"
ls -lh
