"""Answer selection by self-consistency voting (improve_2; replaces the likelihood re-ranker).

draw_samples() samples the same prompt num_samples times (the generator's temperature, 0.7); sample 0 is the
generator call every run makes, the others are independent draws. vote() then:

1. Treats non-answers ("unknown", "not mentioned", ...) as abstentions, and abstains when most samples' top
   candidate is an abstention.
2. Pools the other candidates. A candidate at rank r of a sample has weight 1/r; a sample adds at most its best
   weight to any answer.
3. Drops candidates that only restate the question (all their words occur in it), unless nothing else is left.
4. Two answers agree when one normalized answer contains the other as whole words ("World War II" and "the
   outbreak of World War II"). An answer's score is, summed over samples, the sample's best weight among the
   answers it contains (itself included): a vote for "World War II" also supports "the outbreak of World War
   II", but a vote for "Istanbul University" does not support the vaguer "Istanbul", and rivals that share a
   part ("Mehmed II", "Mehmed V") do not pool their votes.
5. The answer with the highest score wins; ties go to an answer that occurs in a context, then to one of at most
   max_answer_words words, then to the longer one, so the most complete grounded span is reported.
The answers that disagree with the winner follow in score order, so the output is still a ranked list.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from generate import UNANSWERABLE, generate_candidates
from metrics import normalize_answer


def sample_index(sample: int) -> int:
    """Response-cache index of sample `sample`: 0 is the ordinary generator call."""
    return 0 if sample == 0 else 100 + 10 * (sample - 1)


def draw_samples(prompt: str, contexts: list[dict], gen_cfg: dict, num_samples: int) -> list[list[dict]]:
    """num_samples candidate lists for the same prompt, requested in parallel."""
    with ThreadPoolExecutor(max_workers=num_samples) as pool:
        return list(
            pool.map(
                lambda sample: generate_candidates(prompt, contexts, gen_cfg, first_sample_index=sample_index(sample)),
                range(num_samples),
            )
        )


def contains(outer: str, inner: str) -> bool:
    """Does the normalized `outer` contain the normalized `inner` as whole words?"""
    a, b = normalize_answer(outer), normalize_answer(inner)
    return bool(a) and bool(b) and f" {b} " in f" {a} "


def agrees(first: str, second: str) -> bool:
    return contains(first, second) or contains(second, first)


def restates_question(answer: str, question: str) -> bool:
    question_words = set(normalize_answer(question).split())
    words = normalize_answer(answer).split()
    return bool(words) and all(word in question_words for word in words)


def grounded(answer: str, contexts: list[dict]) -> bool:
    normalized = f" {normalize_answer(answer)} "
    return any(normalized in f" {normalize_answer(context['text'])} " for context in contexts)


def is_abstention(answer: str, non_answers: list[str]) -> bool:
    """"unanswerable", or a non-answer such as "unknown" (config "non_answers", given in normalized form)."""
    return normalize_answer(answer) in {UNANSWERABLE, *non_answers}


def vote(samples: list[list[dict]], question: str, contexts: list[dict], cfg: dict) -> list[dict]:
    abstaining = sum(is_abstention(sample[0]["answer_candidate"], cfg["non_answers"]) for sample in samples)
    if abstaining * 2 > len(samples):
        return [{"answer_candidate": UNANSWERABLE, "sources": [], "passages": [], "votes": abstaining}]

    weights: list[dict[str, float]] = []  # per sample: best weight of each distinct answer
    first_seen: dict[str, dict] = {}
    for sample in samples:
        best: dict[str, float] = {}
        for rank, candidate in enumerate(sample, start=1):
            answer = candidate["answer_candidate"]
            if is_abstention(answer, cfg["non_answers"]):
                continue
            best[answer] = max(best.get(answer, 0.0), 1.0 / rank)
            first_seen.setdefault(answer, candidate)
        weights.append(best)
    answers = [answer for answer in first_seen if not restates_question(answer, question)] or list(first_seen)
    if not answers:
        return [{"answer_candidate": UNANSWERABLE, "sources": [], "passages": [], "votes": abstaining}]

    parts = {answer: [other for other in answers if contains(answer, other)] for answer in answers}
    score = {
        answer: sum(max((best.get(part, 0.0) for part in parts[answer]), default=0.0) for best in weights)
        for answer in answers
    }

    def key(answer: str) -> tuple:
        words = len(normalize_answer(answer).split())
        return (round(score[answer], 9), grounded(answer, contexts), words <= cfg["max_answer_words"], words)

    ranked: list[str] = []
    for answer in sorted(answers, key=key, reverse=True):
        if not any(agrees(answer, chosen) for chosen in ranked):
            ranked.append(answer)
    return [{**first_seen[answer], "votes": score[answer]} for answer in ranked]
