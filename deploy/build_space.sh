#!/usr/bin/env bash
# Assemble the Hugging Face Space folder from this repository:  deploy/build_space.sh <hf-user>/<corpus-dataset>
# The result (deploy/space/) is what gets uploaded to the Space.
set -euo pipefail
cd "$(dirname "$0")/.."
dataset=${1:?usage: deploy/build_space.sh <hf-user>/<corpus-dataset>}
out=deploy/space
rm -rf "$out"
mkdir -p "$out/src/web" "$out/cache"
cp src/*.py "$out/src/"
cp src/web/index.html "$out/src/web/"
cp deploy/Dockerfile deploy/requirements.txt "$out/"
cp deploy/space_README.md "$out/README.md"
python - "$dataset" "$out/config.json" <<'PY'
import json, sys
config = json.load(open("config.json", encoding="utf-8"))
config["corpus"] = sys.argv[1]
json.dump(config, open(sys.argv[2], "w", encoding="utf-8"), indent=2, ensure_ascii=False)
PY
# the chunk embeddings of the final system's dense encoder, and the recorded generator responses
python - "$out/cache" <<'PY'
import json, shutil, sys
sys.path.insert(0, "src")
from corpus import chunk_corpus, load_corpus
from retrieval import embedding_cache_path, encoder_passages
config = json.load(open("config.json", encoding="utf-8"))
settings = {**config["defaults"], **config["runs"]["final"]}
retrieval = {**config["retrieval"], **config["dense_encoders"][settings["dense_encoder"]]}
# data/corpus.csv is the file uploaded as the Hugging Face corpus, so its chunks and embeddings are the same
chunks = chunk_corpus(load_corpus("data/corpus.csv"), config["chunking"][settings["chunking"]])
path = embedding_cache_path(encoder_passages(chunks, retrieval), retrieval["dense_model_name"])
shutil.copy(path, sys.argv[1])
print("embeddings:", path.name)
PY
cp cache/llm_responses.jsonl "$out/cache/"
echo "built $out:"; du -sh "$out"; find "$out" -type f | sort
