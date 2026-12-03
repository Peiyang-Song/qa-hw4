"""Every prompt the system sends to the generator.

prompt_1 is HW3's best prompt (p1), unchanged: baseline_rag uses it as is. closed_book_prompt is the same
instruction with the passages removed. The multi-hop prompts (decomposition, sub-question reading) belong to
src/multihop.py's mechanism.
"""

from __future__ import annotations

from corpus import chunk_heading


def numbered_passages(contexts: list[dict]) -> str:
    return "\n\n".join(f"[{number}] {chunk_heading(context)}\n{context['text']}" for number, context in enumerate(contexts, 1))


def chain_notes(notes: str | None) -> str:
    """The multi-hop chain (sub-question -> intermediate answer), placed between the passages and the question."""
    if not notes:
        return ""
    return f"Notes from answering the steps of the question (check them against the passages):\n{notes}\n\n"


def prompt_1(question: str, contexts: list[dict], notes: str | None = None) -> str:
    """HW3 p1: bare answers as JSON, citing passage numbers. notes is empty except in multi-hop runs."""
    return f"""Answer the question using only the numbered passages below.

{numbered_passages(contexts)}

{chain_notes(notes)}Question: {question}

Reply with a JSON object that holds 5 candidate answers, most likely first:
{{"candidates": [{{"answer": "...", "passages": [1, 3]}}, ...]}}

Rules:
- Copy each answer word for word from the passages and keep it short: a name, number, date or short phrase. For a why or how question, copy the clause that gives the reason. Never write a full sentence.
- Answer exactly what is asked: a "which" or "who" question wants a name, not a related date or number.
- If you are sure of the answer, make each other candidate the same answer plus a few of the words around it in the passage (still short). If you are unsure, make them the other plausible answers.
- "passages" lists the numbers of the passages that state the answer. If the answer combines facts from two passages, list both.
- If the passages do not state the answer, every answer must be exactly "unanswerable" (lowercase, no punctuation) with "passages": []. A passage on the right topic that does not give the answer does not count. Never mix "unanswerable" with real answers.

Return only the JSON object."""


def closed_book_prompt(question: str) -> str:
    """prompt_1 without passages: the generator answers from its own knowledge."""
    return f"""Answer the question from your own knowledge.

Question: {question}

Reply with a JSON object that holds 5 candidate answers, most likely first:
{{"candidates": [{{"answer": "..."}}, ...]}}

Rules:
- Keep each answer short: a name, number, date or short phrase. For a why or how question, give the clause that gives the reason. Never write a full sentence.
- Answer exactly what is asked: a "which" or "who" question wants a name, not a related date or number.
- If you are sure of the answer, make each other candidate the same answer with a few more words (still short). If you are unsure, make them the other plausible answers.
- If the answer is not known or not on record, every answer must be exactly "unanswerable" (lowercase, no punctuation). Never mix "unanswerable" with real answers.

Return only the JSON object."""
