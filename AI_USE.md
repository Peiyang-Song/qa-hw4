# AI Use Declaration

Every AI tool used for this assignment, what it was used for, and which files it touched.

## Tools used

| Tool (name + version/model) | What we used it for | Files it created or modified |
| --- | --- | --- |
| Claude Code (Claude Opus 5.5) | debug and formalize our first implementation of the code; chose the corpus seed and hub articles and the selected extra articles; drafted the 80 question drafts from the corpus articles; drafted the README | every file under `src/` except `eval_generation.py` (HW3 starter) and `metrics.py` (our HW3 file), both unchanged; `data/corpus_seeds.json`, `data/question_drafts.jsonl`, `config.json`, `requirements.txt`, `run_all.sh`, `make_zip.sh`, `deploy/`, `README.md`, `AI_USE.md`|
| Claude Code (Claude Opus 5.5) | Report: grammar and wording fixes, shortening sections 4–6 (content and numbers written by us; we reviewed every change) | report/Report.md, Report.pdf |
| Llama 3.1 8B Instruct (`us.meta.llama3-1-8b-instruct-v1:0`, course AI Gateway) | The generator inside the system (answer candidates, question decomposition, step reading, claims for the verifier); part of the system, not an assistant | none directly; its outputs are in `runs/` and `cache/llm_responses.jsonl` |
| Qwen3-4B-Instruct-2507 (local) | Likelihood answer re-ranker of the HW3 baseline inside the system | none directly |
| all-MiniLM-L6-v2, e5-small-v2, ms-marco-MiniLM-L-6-v2, DeBERTa-v3-base-mnli-fever-anli (local) | Dense retrieval, cross-encoder re-ranking and the NLI verifier inside the system | none directly |
| bge-small-en-v1.5, bge-base-en-v1.5, multi-qa-MiniLM-L6-cos-v1 (local) | Dense encoders compared in the dev retrieval diagnostics (`src/retrieval_eval.py`, report Appendix B); not part of any run | none |

## Notes

- The corpus text is English Wikipedia (see the dataset card), so no corpus text was written or edited by a language
  model. The question drafts were written with Claude Code and verified by human, and their gold answers and contexts are verbatim
  corpus text by construction (the build script rejects anything else).
- `src/metrics.py` is our HW3 file and `src/eval_generation.py`, `tests/test_metrics.py` and
  `tests/conftest.py` are the HW3 starter files, all unchanged; the retrieval, re-ranking, prompt and generation
  code adapts our HW3 implementation.
- We wrote the report; Claude Code fixed grammar and wording.

## What we did ourselves before using AI

We designed every experimental module and both Step 5 improvements, and wrote a first working
implementation of each before using Claude Code. Claude Code then debugged and formalized that code
(fixing bugs, refactoring, adding comments and tests); it did not design any component.