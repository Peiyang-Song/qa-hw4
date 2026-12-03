"""Citation capability: post-hoc attribution of the final answer to numbered chunks.

baseline_rag cites whatever passage numbers the generator lists. Here the citations are rebuilt after the
answer is fixed:

1. Support test. A chunk supports the answer when its text contains the normalized answer as whole words, or,
   for an answer of min_content_words or more content words, at least min_token_recall of them.
2. One answer chunk is kept: the highest-ranked cited chunk that supports the answer; cited chunks that do not
   support it are dropped, and so are further supporting copies (Wikipedia repeats some paragraphs verbatim
   across articles). If none of the cited chunks supports the answer, the highest-ranked supporting chunk is
   used; if no chunk supports it at all (a paraphrased answer), the generator's first cited chunk.
3. Bridge attribution. An answer chunk often never names the question's subject (the club her teammate's
   father founded is in the teammate's article; the teammate is named in hers). A chunk from another article is
   added when it names the answer chunk's article title, and that title shares no word with the question (so
   the question needed a bridge to reach it).
The answer's sources are the distinct titles of the chosen chunks.
"""

from __future__ import annotations

import re

from generate import UNANSWERABLE
from metrics import normalize_answer
from retrieval import STOP_WORDS

_WORD_RE = re.compile(r"\w+")


def content_words(text: str) -> list[str]:
    return [word for word in normalize_answer(text).split() if word not in STOP_WORDS]


def supports(answer: str, context: dict, cfg: dict) -> bool:
    normalized_answer = normalize_answer(answer)
    text = f" {normalize_answer(context['text'])} "
    if normalized_answer and f" {normalized_answer} " in text:
        return True
    words = content_words(answer)
    if len(words) < cfg["min_content_words"]:
        return False
    return sum(f" {word} " in text for word in words) / len(words) >= cfg["min_token_recall"]


def _title_words(title: str) -> set[str]:
    return set(content_words(re.sub(r"\(.*?\)", " ", title)))


def names_title(context: dict, title: str) -> bool:
    """Does the chunk mention the article title (without any parenthetical qualifier)?"""
    name = normalize_answer(re.sub(r"\(.*?\)", " ", title))
    return bool(name) and f" {name} " in f" {normalize_answer(context['text'])} "


def attribute(answer: dict, contexts: list[dict], question: str, cfg: dict) -> list[str]:
    """Titles to cite for `answer` ({"answer_candidate", "passages", ...}) given the generator's contexts."""
    if answer["answer_candidate"] == UNANSWERABLE or not contexts:
        return []
    cited = [n - 1 for n in answer.get("passages", []) if 1 <= n <= len(contexts)]
    supporting = [i for i, context in enumerate(contexts) if supports(answer["answer_candidate"], context, cfg)]
    ranked_cited = sorted(i for i in cited if i in supporting)
    if ranked_cited:
        chosen = [ranked_cited[0]]
    elif supporting:
        chosen = [supporting[0]]
    elif cited:
        chosen = [cited[0]]
    else:
        return []

    question_words = set(content_words(question))
    titles = [contexts[i]["title"] for i in chosen]
    for i in chosen:
        answer_title = contexts[i]["title"]
        if _title_words(answer_title) & question_words:
            continue  # the question names this article's subject: no bridge needed
        for context in contexts:
            if context["title"] != answer_title and names_title(context, answer_title):
                titles.append(context["title"])
                break
    return list(dict.fromkeys(titles))
