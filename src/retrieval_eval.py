"""Retrieval diagnostics on the dev questions (no generator calls), used to choose the Step 5 changes.

For each answerable question and each configuration: is a gold answer string inside one of the top_k contexts
(answer recall), and are all gold articles among them (title recall)? The question text is the only retrieval
input; the gold fields are read only to score.

    python src/retrieval_eval.py --split dev
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from corpus import chunk_corpus, load_corpus
from eval_generation import gold_answer_list, normalize_answer
from retrieval import HybridRetriever, retrieve

ROOT = Path(__file__).resolve().parents[1]


def evaluate(questions: list[dict], retriever: HybridRetriever, top_k: int) -> dict:
    by_type: dict[str, list[tuple[bool, bool]]] = {}
    for row in questions:
        golds = [normalize_answer(gold) for gold in gold_answer_list(row["answers"]["text"])]
        if not golds:
            continue
        contexts = retrieve(row["question"], retriever, top_k)
        text = " ".join(f" {normalize_answer(context['text'])} " for context in contexts)
        answer_hit = any(f" {gold} " in text for gold in golds)
        title_hit = set(row["title"]) <= {context["title"] for context in contexts}
        by_type.setdefault(row["type"], []).append((answer_hit, title_hit))
    summary = {}
    for qtype, hits in by_type.items():
        summary[qtype] = (sum(a for a, _ in hits) / len(hits), sum(t for _, t in hits) / len(hits))
    every = [hit for hits in by_type.values() for hit in hits]
    summary["all"] = (sum(a for a, _ in every) / len(every), sum(t for _, t in every) / len(every))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="dev", choices=("dev",), help="retrieval choices are made on dev only")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--corpus", default=None, help="Hugging Face dataset id or local CSV (default: config)")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    questions = [json.loads(line) for line in (ROOT / "data" / f"questions_{args.split}.jsonl").open(encoding="utf-8")]
    articles = load_corpus(args.corpus or config["corpus"])

    words = {"method": "words", "chunk_words": 100}
    bge_query = "Represent this sentence for searching relevant passages: "
    variants = {
        "baseline (100-word windows, MiniLM)": (words, {}),
        "sections max 160, overlap 1": ({"method": "sections", "max_words": 160, "overlap_sentences": 1}, {}),
        "bge-small-en-v1.5": (words, {"dense_model_name": "BAAI/bge-small-en-v1.5", "dense_query_prefix": bge_query}),
        "bge-base-en-v1.5": (words, {"dense_model_name": "BAAI/bge-base-en-v1.5", "dense_query_prefix": bge_query}),
        "e5-small-v2": (words, {"dense_model_name": "intfloat/e5-small-v2", "dense_query_prefix": "query: ",
                                "dense_passage_prefix": "passage: "}),
        "multi-qa-MiniLM-L6-cos-v1": (words, {"dense_model_name": "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"}),
    }
    print(f"{'variant':45} {'chunks':>7}  answer@10 / titles@10 (all, factoid, complex, multi_hop)")
    for name, (chunking, overrides) in variants.items():
        chunks = chunk_corpus(articles, chunking)
        base = {**config["retrieval"], **config["dense_encoders"]["minilm"]}
        retriever = HybridRetriever(chunks, {**base, **overrides})
        summary = evaluate(questions, retriever, config["retrieval"]["top_k_contexts"])
        cells = "  ".join(f"{summary[t][0]:.2f}/{summary[t][1]:.2f}" for t in ("all", "factoid", "complex", "multi_hop"))
        print(f"{name:45} {len(chunks):7d}  {cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
