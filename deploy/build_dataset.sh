#!/usr/bin/env bash
# Assemble the Hugging Face dataset folder (deploy/dataset/) from data/.
set -euo pipefail
cd "$(dirname "$0")/.."
out=deploy/dataset
rm -rf "$out" && mkdir -p "$out"
cp data/corpus.csv data/questions_dev.jsonl data/questions_test.jsonl "$out/"
cp deploy/dataset_README.md "$out/README.md"
echo "built $out:"; ls -la "$out"
