"""Answer candidate generation (HW3's generate.py, pointed at the course generator).

One call asks for all candidates at once. If the response parses to fewer than num_candidates and does not
abstain, the prompt is sampled again (up to gen_cfg["max_attempts"] calls) and the longest list is kept. The top candidate
settles abstention (see settle_abstention), and the list is padded by repeating its last candidate. If nothing
ever parses, the generator abstains.
"""

from __future__ import annotations

import json
import re

from llm_client import call_llm
from metrics import normalize_answer

UNANSWERABLE = "unanswerable"


def titles_from_numbers(numbers: list, contexts: list[dict]) -> list[str]:
    """Map 1-based passage numbers to titles, skipping anything out of range."""
    titles = []
    for number in numbers:
        if isinstance(number, str) and number.strip().isdigit():
            number = int(number)
        if isinstance(number, int) and 1 <= number <= len(contexts):
            titles.append(contexts[number - 1]["title"])
    return titles


def extract_json(response: str):
    """The outermost {...} object in a response, or None."""
    start, end = response.find("{"), response.rfind("}")
    if not 0 <= start < end:
        return None
    try:
        return json.loads(response[start : end + 1])
    except json.JSONDecodeError:
        # Llama sometimes writes a trailing comma before a closing bracket.
        try:
            return json.loads(re.sub(r",\s*([\]}])", r"\1", response[start : end + 1]))
        except json.JSONDecodeError:
            return None


def parse_json_answers(response: str, contexts: list[dict]) -> list[dict]:
    """{"candidates": [{"answer": ..., "passages": [n, ...]}, ...]} -> [{"answer", "passages", "sources"}]."""
    data = extract_json(response)
    items = data.get("candidates") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    parsed = []
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("answer"), (str, int, float)):
            passages = item.get("passages")
            passages = [p for p in passages if isinstance(p, (int, str))] if isinstance(passages, list) else []
            parsed.append({"answer": str(item["answer"]), "passages": passages, "sources": titles_from_numbers(passages, contexts)})
    return parsed


def make_candidate(answer: str, sources: list[str], passages: list | None = None) -> dict | None:
    answer = answer.strip().strip("\"'`*").strip()
    if not normalize_answer(answer):
        return None
    if normalize_answer(answer) == UNANSWERABLE:
        return {"answer_candidate": UNANSWERABLE, "sources": [], "passages": []}
    numbers = [int(p) for p in (passages or []) if str(p).strip().isdigit()]
    return {"answer_candidate": answer, "sources": list(dict.fromkeys(sources)), "passages": list(dict.fromkeys(numbers))}


def settle_abstention(candidates: list[dict]) -> list[dict]:
    """The first candidate decides whether the model abstains. If it is "unanswerable", so is the whole list;
    otherwise "unanswerable" is dropped from the list, since the model only listed it to fill a slot."""
    if candidates and candidates[0]["answer_candidate"] == UNANSWERABLE:
        return [candidates[0]]
    return [candidate for candidate in candidates if candidate["answer_candidate"] != UNANSWERABLE]


def generate_candidates(prompt: str, contexts: list[dict], gen_cfg: dict, first_sample_index: int = 0) -> list[dict]:
    """Exactly gen_cfg["num_candidates"] {"answer_candidate", "sources", "passages"} dicts, best first.
    first_sample_index separates independent draws of the same prompt in the response cache."""
    num_candidates = gen_cfg["num_candidates"]
    best: list[dict] = []
    for attempt in range(gen_cfg["max_attempts"]):
        response = call_llm(
            prompt,
            model_name=gen_cfg["model_name"],
            temperature=gen_cfg["temperature"],
            max_tokens=gen_cfg["max_tokens"],
            sample_index=first_sample_index + attempt,
        )
        parsed = (make_candidate(item["answer"], item["sources"], item["passages"]) for item in parse_json_answers(response, contexts))
        candidates = [candidate for candidate in parsed if candidate]
        if len(candidates) > len(best):
            best = candidates[:num_candidates]
        if len(best) == num_candidates or (best and best[0]["answer_candidate"] == UNANSWERABLE):
            break

    best = settle_abstention(best) or [{"answer_candidate": UNANSWERABLE, "sources": [], "passages": []}]
    while len(best) < num_candidates:
        best.append({**best[-1], "sources": list(best[-1]["sources"]), "passages": list(best[-1]["passages"])})
    return best
