"""Metrics. Keep these names and signatures: tests/test_metrics.py imports them."""

from __future__ import annotations

import re
import string

UNANSWERABLE = "unanswerable"

_PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]")


def normalize_answer(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace (tabs, newlines, spaces)."""
    text = _PUNCT_RE.sub("", text.lower())
    return " ".join(text.split())


def _distinct(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def exact_match(prediction: str, gold_answers: list[str]) -> float:
    """Ignore blank gold answers (unanswerable rows store [""]). Then:
    - no gold answers left: 1.0 iff the normalized prediction == "unanswerable"
      (so "Unanswerable." also counts, but have your model write it exactly)
    - otherwise: 1.0 iff some normalized gold answer appears in the normalized
      prediction as whole words ("6" matches "6 people", not "1960").
    """
    prediction = normalize_answer(prediction or "")
    golds = [normalize_answer(gold) for gold in gold_answers or []]
    golds = [gold for gold in golds if gold]
    if not golds:
        return 1.0 if prediction == UNANSWERABLE else 0.0
    padded = f" {prediction} "
    return 1.0 if any(f" {gold} " in padded for gold in golds) else 0.0


def source_precision(predicted_sources: list[str], gold_titles: list[str]) -> float:
    """Fraction of distinct predicted titles that are gold. 0.0 if none predicted."""
    predicted = _distinct(predicted_sources)
    if not predicted:
        return 0.0
    gold = set(gold_titles)
    return sum(title in gold for title in predicted) / len(predicted)


def source_recall(predicted_sources: list[str], gold_titles: list[str]) -> float:
    """Fraction of distinct gold titles that were predicted. 0.0 if no gold titles."""
    gold = _distinct(gold_titles)
    if not gold:
        return 0.0
    predicted = set(predicted_sources)
    return sum(title in predicted for title in gold) / len(gold)
