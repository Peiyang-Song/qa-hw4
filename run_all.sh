#!/usr/bin/env bash
# Reproduce every run file, top to bottom (see README.md). Needs LITELLM_API_KEY and LITELLM_BASE_URL.
# With the shipped cache/llm_responses.jsonl every generator call is replayed from disk, so the run files come
# out identical and nothing is spent; delete that file to query the gateway afresh.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
# The corpus is config.json["corpus"] (the Hugging Face dataset); CORPUS=data/corpus.csv uses the same file locally.
CORPUS_ARG=${CORPUS:+--corpus $CORPUS}

RUNS="closed_book baseline_rag multihop abstain cite improve_1 improve_2 final final_no_multihop final_no_abstain final_no_cite"

# Dev first. The two abstention thresholds in config.json come from these dev runs: re-derive them with
# src/calibrate.py (it reads the gate's scores from runs/traces/dev/), then re-run the runs that use them.
for run in $RUNS final_minilm; do
  $PY src/run.py --run "$run" --split dev $CORPUS_ARG
done
$PY src/calibrate.py --run abstain
$PY src/calibrate.py --run final
for run in abstain final final_no_multihop final_no_cite final_minilm; do
  $PY src/run.py --run "$run" --split dev $CORPUS_ARG
done

# Test: the required runs only, with everything fixed on dev.
for run in $RUNS; do
  $PY src/run.py --run "$run" --split test $CORPUS_ARG
done

for split in dev test; do
  for run in $RUNS; do
    echo "== $split/$run"
    $PY src/eval_generation.py "data/questions_$split.jsonl" "runs/$split/$run.jsonl"
  done
done
$PY src/analysis.py
pytest tests/test_metrics.py
