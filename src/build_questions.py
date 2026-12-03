"""Turn the question drafts into the task corpus and split it into dev and test.

A draft (data/question_drafts.jsonl) names its evidence by article title and a short verbatim quote:
    {"id": ..., "type": ..., "question": ...,
     "answers": ["<gold answer>", ...],
     "evidence": [{"title": ..., "quote": ...}, ...],   # one per gold context, in order
     "answer_context": 2}                                # 1-based evidence index that holds the answers
("answer_contexts": [2, 3] instead gives each answer its own evidence index.)
Each quote is expanded to the whole corpus paragraph that contains it, which becomes a gold context. Every gold
answer must occur verbatim in the answer context; its character offset is answer_start. Unanswerable drafts have
no answers and one near-miss evidence paragraph, and are stored like the course question bank:
answers = {"answer_start": [-1], "text": [""], "context_index": [1]}.

Checks: schema, unique ids and questions, titles exist in the corpus, contexts are verbatim corpus paragraphs,
answers are verbatim at answer_start, multi_hop rows have at least two distinct articles, near-duplicate
questions (TF-IDF cosine >= 0.8). The split is stratified by type, half of each type to dev, with a fixed seed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from corpus import load_corpus

TYPES = ("factoid", "complex", "multi_hop", "unanswerable")


def paragraph_containing(text: str, quote: str, title: str) -> str:
    matches = [paragraph for paragraph in text.split("\n\n") if quote in paragraph]
    if len(matches) != 1:
        raise ValueError(f"quote found in {len(matches)} paragraphs of {title!r}: {quote[:80]!r}")
    return matches[0]


def build_row(draft: dict, by_title: dict[str, dict]) -> dict:
    qtype = draft["type"]
    if qtype not in TYPES:
        raise ValueError(f"{draft['id']}: unknown type {qtype}")
    contexts, titles = [], []
    for evidence in draft["evidence"]:
        if evidence["title"] not in by_title:
            raise ValueError(f"{draft['id']}: title not in corpus: {evidence['title']!r}")
        contexts.append(paragraph_containing(by_title[evidence["title"]]["text"], evidence["quote"], evidence["title"]))
        titles.append(evidence["title"])

    if qtype == "unanswerable":
        if draft.get("answers") or len(contexts) != 1:
            raise ValueError(f"{draft['id']}: an unanswerable draft has no answers and one near-miss context")
        answers = {"answer_start": [-1], "text": [""], "context_index": [1]}
    else:
        if not draft.get("answers"):
            raise ValueError(f"{draft['id']}: an answerable draft needs answers")
        indexes = draft.get("answer_contexts") or [draft.get("answer_context", 1)] * len(draft["answers"])
        starts = []
        for answer, index in zip(draft["answers"], indexes, strict=True):
            if not 1 <= index <= len(contexts):
                raise ValueError(f"{draft['id']}: answer context {index} out of range")
            start = contexts[index - 1].find(answer)
            if start < 0:
                raise ValueError(f"{draft['id']}: answer {answer!r} not verbatim in context {index}")
            starts.append(start)
        answers = {"answer_start": starts, "text": list(draft["answers"]), "context_index": list(indexes)}
        if qtype == "multi_hop" and len(set(titles)) < 2:
            raise ValueError(f"{draft['id']}: a multi_hop question needs evidence from two articles")
    return {
        "answers": answers,
        "context": contexts,
        "id": draft["id"],
        "question": draft["question"],
        "title": titles,
        "type": qtype,
    }


def near_duplicates(rows: list[dict], threshold: float) -> list[tuple[float, str, str]]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    questions = [row["question"] for row in rows]
    matrix = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(questions)
    similarity = cosine_similarity(matrix)
    pairs = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if similarity[i, j] >= threshold:
                pairs.append((float(similarity[i, j]), rows[i]["id"], rows[j]["id"]))
    return sorted(pairs, reverse=True)


def stratified_split(rows: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["type"]].append(row)
    rng = random.Random(seed)
    dev, test = [], []
    for qtype in TYPES:
        group = sorted(by_type[qtype], key=lambda row: row["id"])
        rng.shuffle(group)
        half = len(group) // 2
        dev.extend(group[:half])
        test.extend(group[half:])
    return sorted(dev, key=lambda row: row["id"]), sorted(test, key=lambda row: row["id"])


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drafts", type=Path, default=Path("data/question_drafts.jsonl"))
    parser.add_argument("--corpus", default="data/corpus.csv", help="local CSV or Hugging Face dataset id")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=11697)
    parser.add_argument("--duplicate-threshold", type=float, default=0.8)
    args = parser.parse_args(argv)

    by_title = {row["title"]: row for row in load_corpus(args.corpus)}
    with args.drafts.open(encoding="utf-8") as handle:
        drafts = [json.loads(line) for line in handle if line.strip()]
    rows = [build_row(draft, by_title) for draft in drafts]
    # Final ids are numbered in a shuffled order, so an id says nothing about the question's type.
    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)
    for number, position in enumerate(order, start=1):
        rows[position]["id"] = f"cambel_{number:03d}"

    ids = [row["id"] for row in rows]
    questions = [row["question"].strip().lower() for row in rows]
    if len(set(ids)) != len(ids) or len(set(questions)) != len(questions):
        raise ValueError("duplicate ids or questions")
    counts = {qtype: sum(row["type"] == qtype for row in rows) for qtype in TYPES}
    if len(set(counts.values())) != 1:
        raise ValueError(f"types are not evenly split: {counts}")
    duplicates = near_duplicates(rows, args.duplicate_threshold)
    for score, first, second in duplicates:
        print(f"near-duplicate {score:.2f}: {first} / {second}", file=sys.stderr)
    if duplicates:
        raise ValueError("near-duplicate questions; rewrite them")

    dev, test = stratified_split(rows, args.seed)
    write_jsonl(args.out_dir / "questions_dev.jsonl", dev)
    write_jsonl(args.out_dir / "questions_test.jsonl", test)
    print(f"{len(rows)} questions {counts} -> dev {len(dev)}, test {len(test)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
