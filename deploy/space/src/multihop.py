"""Multi-hop capability: question decomposition + iterative retrieve-then-read.

1. decompose(): the generator (temperature 0) splits the question into at most max_hops steps; a later step
   refers to an earlier answer as #1, #2. A dependency check keeps a later step only if it refers to an earlier
   answer. A question that needs no intermediate fact comes back as a single step, and the system then answers
   it exactly as baseline_rag does.
2. For each sub-question in order, the #k references are replaced by the earlier answers, so every follow-up
   query is built from an intermediate answer; the filled-in sub-question is retrieved on (RRF + cross-encoder,
   hop_k chunks) and read by the generator (temperature 0) into a short answer with cited passages.
3. The chain is used only if some intermediate step found something new: an answer that is not "unanswerable"
   and not already named in the question ("Who is Halet Çambel?" -> "Halet Çambel" is not a hop). Otherwise the
   question is answered as in baseline_rag.
4. The final contexts are the chunks of every hop, last hop first, followed by the top chunks for the original
   question, deduplicated and cut to max_contexts. The final prompt is prompt_1 plus the informative steps of
   the chain (step -> intermediate answer) as notes.
"""

from __future__ import annotations

import re

from generate import extract_json, make_candidate, titles_from_numbers, UNANSWERABLE
from llm_client import call_llm
from metrics import normalize_answer
from prompts import numbered_passages

DECOMPOSE_PROMPT = """Decide whether the question can be answered in one step, and if not, break it into steps.

A question that names the person, place or thing it asks about is ONE step, even when it is long or mentions other names. Split it only when the question describes an entity without naming it (for example "his wife", "her teammate", "the company that hired him", "the town where she was buried") and then asks something about that entity. Each later step refers to the earlier answer as #1 or #2. Use at most {max_hops} steps.

Question: In what year did Marie Curie win her second Nobel Prize?
{{"steps": ["In what year did Marie Curie win her second Nobel Prize?"]}}
Question: Which instrument did the father of Wolfgang Amadeus Mozart teach?
{{"steps": ["Who was the father of Wolfgang Amadeus Mozart?", "Which instrument did #1 teach?"]}}
Question: Why did the Apollo 13 crew abort their Moon landing?
{{"steps": ["Why did the Apollo 13 crew abort their Moon landing?"]}}
Question: What is the population of the city where the inventor of the telephone was born?
{{"steps": ["Who invented the telephone?", "In which city was #1 born?", "What is the population of #2?"]}}
Question: How did Ada Lovelace describe the Analytical Engine's use for music in her 1843 notes?
{{"steps": ["How did Ada Lovelace describe the Analytical Engine's use for music in her 1843 notes?"]}}
Question: In what year was the club founded that signed Lionel Messi in 2021?
{{"steps": ["Which club signed Lionel Messi in 2021?", "In what year was #1 founded?"]}}

Question: {question}
Reply with only the JSON object."""

READ_PROMPT = """Answer the question using only the numbered passages below.

{passages}

Question: {question}

Reply with a JSON object: {{"answer": "...", "passages": [1]}}
- The answer is short (a name, number, date or short phrase) and copied from the passages.
- "passages" lists the numbers of the passages that state the answer.
- If the passages do not state the answer, reply {{"answer": "unanswerable", "passages": []}}.

Return only the JSON object."""

_REFERENCE_RE = re.compile(r"#(\d)")


def decompose(question: str, gen_cfg: dict, cfg: dict) -> list[str]:
    """Steps in order; [question] when the generator returns nothing usable.

    Dependency check: a step after the first is kept only if it refers to an earlier answer (#k); the chain is
    cut at the first step that does not, since such a step does not depend on the hop before it."""
    response = call_llm(
        DECOMPOSE_PROMPT.format(question=question, max_hops=cfg["max_hops"]),
        model_name=gen_cfg["model_name"],
        temperature=cfg["step_temperature"],
        max_tokens=cfg["decompose_max_tokens"],
    )
    data = extract_json(response)
    steps = data.get("steps") if isinstance(data, dict) else None
    if not isinstance(steps, list):
        return [question]
    steps = [step.strip() for step in steps if isinstance(step, str) and step.strip()][: cfg["max_hops"]]
    kept = steps[:1]
    for position, step in enumerate(steps[1:], start=1):
        references = [int(k) for k in _REFERENCE_RE.findall(step)]
        if not references or not all(1 <= k <= position for k in references):
            break
        kept.append(step)
    return kept or [question]


def fill_references(sub_question: str, answers: list[str]) -> str:
    """Replace #k with the k-th intermediate answer (left as is if that hop found none)."""

    def replace(match: re.Match) -> str:
        index = int(match.group(1)) - 1
        return answers[index] if 0 <= index < len(answers) and answers[index] != UNANSWERABLE else match.group(0)

    return _REFERENCE_RE.sub(replace, sub_question)


def read(sub_question: str, contexts: list[dict], gen_cfg: dict, cfg: dict) -> dict:
    """One short answer to a sub-question: {"answer_candidate", "sources", "passages"}."""
    response = call_llm(
        READ_PROMPT.format(passages=numbered_passages(contexts), question=sub_question),
        model_name=gen_cfg["model_name"],
        temperature=cfg["step_temperature"],
        max_tokens=cfg["read_max_tokens"],
    )
    data = extract_json(response)
    if isinstance(data, dict) and isinstance(data.get("answer"), (str, int, float)):
        passages = data.get("passages") if isinstance(data.get("passages"), list) else []
        candidate = make_candidate(str(data["answer"]), titles_from_numbers(passages, contexts), passages)
        if candidate:
            return candidate
    return {"answer_candidate": UNANSWERABLE, "sources": [], "passages": []}


def named_in(answer: str, question: str) -> bool:
    """Is the answer already named in the question (all of its words occur there)?"""
    question_words = set(normalize_answer(question).split())
    words = normalize_answer(answer).split()
    return bool(words) and all(word in question_words for word in words)


def run_hops(question: str, system, cfg: dict) -> dict | None:
    """Decompose and answer the chain. None when the question is a single step. Otherwise
    {"used", "sub_questions", "hops": [{"query", "answer", "contexts", "informative"}], "contexts", "notes"}:
    "used" is False when no intermediate step found anything new (every intermediate answer is "unanswerable"
    or already named in the question), and the system then answers the question as baseline_rag does; the hops
    are returned either way, since the generator read their chunks."""
    subs = decompose(question, system.gen_cfg, cfg)
    if len(subs) < 2:
        return None
    answers: list[str] = []
    hops = []
    for position, sub in enumerate(subs):
        query = fill_references(sub, answers)
        contexts = system.retrieve(query, cfg["hop_k"])
        hop_answer = read(query, contexts, system.gen_cfg, cfg)
        answer = hop_answer["answer_candidate"]
        answers.append(answer)
        informative = answer != UNANSWERABLE and not named_in(answer, question)
        hops.append({"query": query, "answer": hop_answer, "contexts": contexts, "informative": informative})
    if not any(hop["informative"] for hop in hops[:-1]):
        return {"used": False, "sub_questions": subs, "hops": hops, "contexts": [], "notes": ""}

    merged: dict[str, dict] = {}
    for hop in reversed(hops):
        for context in hop["contexts"]:
            merged.setdefault(context["chunk_id"], context)
    for context in system.retrieve(question):
        merged.setdefault(context["chunk_id"], context)
    contexts = list(merged.values())[: cfg["max_contexts"]]
    notes = "\n".join(
        f"- {hop['query']} -> {hop['answer']['answer_candidate']}" for hop in hops if hop["informative"]
    )
    return {"used": True, "sub_questions": subs, "hops": hops, "contexts": contexts, "notes": notes}


def evidence_chain(chain: dict) -> list[dict]:
    """The chunk each step's answer came from (its first cited chunk, else its top chunk), in step order."""
    evidence = []
    for hop in chain["hops"]:
        cited = [n for n in hop["answer"].get("passages", []) if 1 <= n <= len(hop["contexts"])]
        if hop["contexts"]:
            evidence.append(hop["contexts"][cited[0] - 1] if cited else hop["contexts"][0])
    return evidence
