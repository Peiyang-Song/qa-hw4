"""HTTP endpoint and web UI for the final system (deployed as a Hugging Face Space).

    GET /answer?question=...   -> {"answer_candidate": "...", "sources": ["<title>", ...]}
    GET /api/explain?question=... -> the same answer plus how it was found (steps, contexts, confidence)
    GET /health                -> {"ready": true|false}
    GET /                      -> web UI

Run locally:  uvicorn app:app --app-dir src --port 7860
Environment:  LITELLM_API_KEY, LITELLM_BASE_URL (generator), CORPUS (Hugging Face dataset id; default
config.json["corpus"]), RUN (default "final").
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

import abstain
from system import QASystem

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
RUN = os.environ.get("RUN", "final")
CORPUS = os.environ.get("CORPUS", CONFIG["corpus"])
READY_TIMEOUT_SECONDS = 50
RETRY_WITHIN_SECONDS = 20  # retry a failed question only if the first attempt failed fast

_system: dict[str, QASystem] = {}
_ready = threading.Event()


def _load() -> None:
    """Build the indexes and load every model (a first question does that); retry until it works, so a transient
    failure (the Hub or the gateway briefly unreachable) does not leave the endpoint down."""
    attempt = 0
    while not _ready.is_set():
        try:
            system = QASystem(CONFIG, RUN, CORPUS, decide_gate_early=True)
            system.answer("Who was Halet Çambel?")
            abstain.entailment(["Halet Çambel was an archaeologist."], "Halet Çambel was an archaeologist.",
                               CONFIG["abstain"]["nli_model_name"])  # the warm-up question may not need the NLI model
            _system["final"] = system
            _ready.set()
        except Exception:
            attempt += 1
            logging.exception("loading the system failed (attempt %d); retrying in 30 s", attempt)
            time.sleep(30)


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_load, daemon=True).start()  # build the indexes without blocking /health
    yield


app = FastAPI(title="Halet Çambel QA", lifespan=lifespan)


def _answer(question: str) -> dict:
    question = question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is empty")
    if not _ready.wait(READY_TIMEOUT_SECONDS):
        raise HTTPException(status_code=503, detail="the system is still loading; retry in a minute")
    start = time.time()
    last_error: Exception | None = None
    for attempt in range(2):  # one retry for a transient gateway error, if there is time left for it
        try:
            return _system["final"].answer(question)
        except Exception as error:
            logging.exception("answering failed (attempt %d)", attempt + 1)
            last_error = error
            if time.time() - start > RETRY_WITHIN_SECONDS:
                break
    raise HTTPException(status_code=500, detail=f"answering failed: {type(last_error).__name__}")


@app.get("/answer")
def answer(question: str = Query(..., description="the question")) -> dict:
    top = _answer(question)["answers"][0]
    return {"answer_candidate": top["answer_candidate"], "sources": top["sources"]}


@app.get("/api/explain")
def explain(question: str = Query(...)) -> dict:
    start = time.time()
    result = _answer(question)
    trace = result["trace"]
    scores = trace.get("abstain") or {}
    return {
        **{key: result["answers"][0][key] for key in ("answer_candidate", "sources")},
        "steps": [{"query": hop["query"], "answer": hop["answer"]} for hop in trace.get("hops", [])],
        "context_titles": list(dict.fromkeys(result["context_titles"])),
        "confidence": {key: scores[key] for key in ("support", "agreement", "confidence") if scores.get(key) is not None},
        "seconds": round(time.time() - start, 1),
    }


@app.get("/health")
def health() -> dict:
    return {"ready": _ready.is_set(), "run": RUN}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).resolve().parent / "web" / "index.html").read_text(encoding="utf-8")
