---
title: Halet Çambel QA
emoji: 🏺
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: cc-by-sa-4.0
short_description: RAG question answering about archaeologist Halet Çambel
---

# Halet Çambel QA (11-697 HW4)

The final system of our 11-697 Homework 4 (Peiyang Song, Weihua Du), served over HTTP.

- `GET /answer?question=<question>` returns `{"answer_candidate": "<short answer or unanswerable>", "sources": ["<title>", ...]}`
- `GET /` is a web UI that also shows how each answer was found.
- `GET /health` reports whether the indexes are loaded.

The corpus is the Hugging Face dataset named in `config.json` (`corpus`); the code in `src/` is the code of
the submission. The generator, Llama 3.1 8B Instruct, is called through the course AI Gateway with the
`LITELLM_API_KEY` and `LITELLM_BASE_URL` secrets of this Space. `cache/` holds the chunk embeddings and the
generator responses recorded while producing the submitted run files, so a question that was already answered
reproduces its recorded answer; any other question calls the gateway.
