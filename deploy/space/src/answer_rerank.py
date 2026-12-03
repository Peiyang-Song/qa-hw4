"""Answer re-ranking (HW3): sort candidates by their mean token log-probability under a local LM."""

from __future__ import annotations

from llm_client import score_sequence_likelihood


def likelihood_rerank(candidates: list[dict], prompt: str, model_name: str, length_normalize: bool = True) -> list[dict]:
    """Candidates sorted by score_sequence_likelihood(prompt, answer), highest first; a stable sort, so ties keep
    the generator's order. Each candidate gets its score as "likelihood"."""
    scored = [
        {**candidate, "likelihood": score_sequence_likelihood(prompt, candidate["answer_candidate"], model_name, length_normalize)}
        for candidate in candidates
    ]
    return sorted(scored, key=lambda candidate: -candidate["likelihood"])
