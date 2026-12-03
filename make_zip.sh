#!/usr/bin/env bash
# Package the submission zip (../hw4_submission.zip): report, code, data, run files, the response cache that
# makes the runs reproducible, the chunk embeddings of the two dense encoders, tests and deployment files. Leaves
# out the virtualenv, the Wikipedia HTML cache, the dev-only diagnostic embeddings and the assembled upload folders.
set -euo pipefail
cd "$(dirname "$0")"
out=../hw4_submission.zip
rm -f "$out"
embeddings=$(.venv/bin/python - <<'PY'
import json, sys
sys.path.insert(0, "src")
from corpus import chunk_corpus, load_corpus
from retrieval import embedding_cache_path, encoder_passages
config = json.load(open("config.json", encoding="utf-8"))
chunks = chunk_corpus(load_corpus("data/corpus.csv"), config["chunking"]["words"])
for encoder in config["dense_encoders"].values():
    retrieval = {**config["retrieval"], **encoder}
    path = embedding_cache_path(encoder_passages(chunks, retrieval), retrieval["dense_model_name"])
    print(path.relative_to(path.parents[1]))
PY
)
zip -qr "$out" $embeddings \
  Report.pdf README.md AI_USE.md requirements.txt config.json run_all.sh make_zip.sh \
  src data runs tests report deploy cache/llm_responses.jsonl \
  -x "*/__pycache__/*" "*.pyc" "deploy/space/*" "deploy/dataset/*" "*/.pytest_cache/*"
unzip -l "$out" | tail -1
