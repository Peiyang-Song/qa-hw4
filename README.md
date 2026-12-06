# HW4: End-to-end QA about Halet Çambel

Team: Peiyang Song, Weihua Du. Assigned person: **Halet Çambel** (Turkish archaeologist and 1936 Olympic fencer).

- **Context corpus (Hugging Face):** `VanishD/halet-cambel-qa` (`load_dataset("VanishD/halet-cambel-qa", split="train")`;
  the task questions are `questions_dev.jsonl` and `questions_test.jsonl` in the same repository)
- **Endpoint (base URL):** https://halet-cambel-qa-665648115752.us-central1.run.app
  - `curl -G "https://halet-cambel-qa-665648115752.us-central1.run.app/answer" --data-urlencode "question=<question>"`
  - the same URL in a browser opens the web UI
- **Generator:** Llama 3.1 8B Instruct (`us.meta.llama3-1-8b-instruct-v1:0`) through the course AI Gateway, for every run.

## Code

| File | What it does |
| --- | --- |
| `src/build_corpus.py`, `data/corpus_seeds.json` | Builds `data/corpus.csv` from Wikipedia article pages (tiers of linked articles; see the dataset card) |
| `src/find_mentions.py` | Lists Wikipedia articles that mention her, from a local dump (used to select the extra articles) |
| `src/build_questions.py`, `data/question_drafts.jsonl` | Turns the question drafts into the task schema, validates them, writes the stratified dev/test split |
| `src/corpus.py` | Loads the corpus (Hugging Face id or local CSV) and cuts it into 100-word chunks |
| `src/retrieval.py` | BM25 + dense retrieval fused by RRF, cross-encoder re-ranking (HW3) |
| `src/prompts.py`, `src/generate.py` | HW3's prompt `p1` (5 JSON candidates citing passage numbers), the closed-book prompt, parsing |
| `src/llm_client.py` | Gateway calls (disk cache, spend guard) and the Qwen likelihood scorer of `baseline_rag` |
| `src/answer_rerank.py` | Likelihood re-ranking (HW3) |
| `src/multihop.py` | Capability 1: decomposition and iterative retrieve-then-read |
| `src/abstain.py`, `src/calibrate.py` | Capability 2: NLI support + sample agreement gate, threshold calibrated on dev |
| `src/cite.py` | Capability 3: post-hoc attribution of the answer to chunks, with bridge attribution |
| `src/selection.py` | `improve_2`: self-consistency voting over sampled candidate lists |
| `src/system.py`, `src/run.py` | The pipeline for any run in `config.json["runs"]`, and the CLI that writes `runs/<split>/<run>.jsonl` |
| `src/metrics.py`, `src/eval_generation.py` | HW3 metrics (same four function names) and the HW3 scorer, unchanged |
| `src/analysis.py`, `src/retrieval_eval.py` | Report tables (incl. false abstention rate) and the dev retrieval diagnostics behind `improve_1` |
| `src/app.py`, `src/web/index.html`, `deploy/` | The endpoint, the web UI, and the container packaging |

`config.json` holds every setting: the generator and its decoding settings, chunking, retrieval, the two dense
encoders, the likelihood model, voting, multi-hop, abstention (with the two thresholds calibrated on dev),
citation, and one entry per run that switches components on (`defaults` + `runs`). `improve_1` is the e5
dense encoder, `improve_2` is voting; `final` combines everything; `final_minilm` is a dev-only check that the
e5 encoder still helps inside the final system.

No stage reads a question's `context`, `title`, `answers` or `type`: `src/run.py` passes only `question` to the
system and copies `id` and `type` into the output row for scoring. Gold fields are read only by the scorer,
`analysis.py`, `retrieval_eval.py` and `calibrate.py` (dev only).

## Setup

Python 3.12 on Linux. The runs that keep HW3's likelihood re-ranker (`closed_book`, `baseline_rag`, `multihop`,
`abstain`, `cite`, `improve_1`) load Qwen3-4B-Instruct-2507 and want a CUDA GPU (about 9 GB); the runs with
voting (`improve_2`, `final`, `final_no_*`) and the endpoint run on CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export LITELLM_API_KEY=...    # course AI Gateway key
export LITELLM_BASE_URL=...   # its OpenAI-compatible base URL
```

Optional: `HF_HOME` moves the Hugging Face cache (models take about 10 GB); `LLM_BUDGET_USD` (default 30)
makes the client refuse new gateway calls once the spend recorded in `cache/llm_responses.jsonl`, or reported by
the gateway for the key, reaches it.

## Reproduce every run file

```bash
./run_all.sh                         # corpus from Hugging Face (config.json["corpus"])
CORPUS=data/corpus.csv ./run_all.sh  # the same corpus from the local copy of the uploaded file
```

does the following, top to bottom (all commands from the repository root; `src/run.py --corpus data/corpus.csv`
selects the local copy). With the response cache below it takes about 25 minutes, almost all of it loading
models.

```bash
# 1. All runs on dev (the corpus is loaded from Hugging Face, config.json["corpus"])
for run in closed_book baseline_rag multihop abstain cite improve_1 improve_2 \
           final final_no_multihop final_no_abstain final_no_cite final_minilm; do
  python src/run.py --run $run --split dev
done

# 2. Calibrate the abstention thresholds on dev (reads the gate's scores from runs/traces/dev/) and re-run the
#    dev runs that use them. The calibrated values are already in config.json["abstain"]["thresholds"].
python src/calibrate.py --run abstain
python src/calibrate.py --run final
for run in abstain final final_no_multihop final_no_cite final_minilm; do python src/run.py --run $run --split dev; done

# 3. The required runs on test
for run in closed_book baseline_rag multihop abstain cite improve_1 improve_2 \
           final final_no_multihop final_no_abstain final_no_cite; do
  python src/run.py --run $run --split test
done

# 4. Scoring
for split in dev test; do for run in closed_book baseline_rag multihop abstain cite improve_1 improve_2 \
    final final_no_multihop final_no_abstain final_no_cite; do
  python src/eval_generation.py data/questions_$split.jsonl runs/$split/$run.jsonl
done; done
python src/analysis.py          # the report's tables, including the false abstention rate

# 5. Tests
pytest tests/test_metrics.py
```

`cache/llm_responses.jsonl` holds every generator response the runs used, keyed by model, prompt, temperature
and sample index, and `cache/embeddings_*.npy` the chunk embeddings of the two dense encoders. With them the
commands above reproduce the submitted run files exactly and spend nothing on the hardware class we used (an
NVIDIA L40S for the GPU runs; the `final` run also reproduces exactly on CPU). The six runs with the Qwen
likelihood re-ranker will not reproduce exactly on CPU (float32 instead of bfloat16 can flip a near-tie, and a
different top answer changes later prompts, which then miss the cache and call the gateway); likewise on other
GPUs a near-tie in a ranking can flip.
Delete it to query the gateway afresh (about $1 for all runs): the gateway's Llama endpoint takes no seed, so
the sampled candidates, and with them the scores, will then differ a little. Each run also writes
`runs/traces/<split>/<run>.jsonl` (retrieved chunk ids, multi-hop steps, gate scores, all candidates).

The other inputs can be rebuilt as well (not needed for the runs):

```bash
python src/build_corpus.py      # data/corpus.csv and data/corpus_provenance.jsonl from Wikipedia (pages cached in cache/wiki_html, not in the zip)
python src/build_questions.py   # data/questions_{dev,test}.jsonl from data/question_drafts.jsonl
python src/retrieval_eval.py    # dev retrieval diagnostics that chose improve_1
```

`build_corpus.py` reads today's Wikipedia, so a later rebuild can differ from the frozen corpus on Hugging Face,
which is what every run uses.

## Deployment

The endpoint runs on Google Cloud Run: a Docker container running `src/app.py` on the code in `src/` and the
`final` run of `config.json`. `deploy/build_space.sh VanishD/halet-cambel-qa` assembles the container folder in
`deploy/space/` (code, config pointing at the Hugging Face corpus, Dockerfile, the final encoder's chunk embeddings
and the response cache). It is deployed with

```bash
cd deploy/space && gcloud run deploy halet-cambel-qa --source . --region us-central1 --allow-unauthenticated \
  --memory 8Gi --cpu 8 --cpu-boost --min-instances 0 --max-instances 2 --concurrency 2 --timeout 120 --port 7860 \
  --set-env-vars OMP_NUM_THREADS=8,LITELLM_API_KEY=<key>,LITELLM_BASE_URL=<gateway url>
```

The gateway key and base URL are service environment variables (`LITELLM_API_KEY`, `LITELLM_BASE_URL`), never in
the code. On 8 vCPUs a question takes about 1 to 25 seconds (the endpoint skips the verifier's NLI step when the
sample agreement alone already decides the abstention gate, which never changes the answer); a question from
`questions_test.jsonl` returns exactly its answer in `runs/test/final.jsonl`. `deploy/build_dataset.sh` assembles the dataset
repository (`corpus.csv`, the two question files and the dataset card).
