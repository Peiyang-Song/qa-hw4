"""Print the report's tables from the submitted run files.

Exact match and source precision/recall come from eval_generation.evaluate (the unchanged HW3 scorer). The false
abstention rate is computed here: the share of answerable questions (gold answers not blank) whose top answer
is exactly "unanswerable" after the scorer's normalization. Retrieval diagnostics use context_titles.

    python src/analysis.py                  # main table (test) and appendix table (dev)
    python src/analysis.py --split dev --details baseline_rag
"""

from __future__ import annotations

import argparse
from pathlib import Path

from eval_generation import evaluate, gold_answer_list, load_jsonl, normalize_answer

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    "closed_book",
    "baseline_rag",
    "multihop",
    "abstain",
    "cite",
    "improve_1",
    "improve_2",
    "final",
    "final_no_multihop",
    "final_no_abstain",
    "final_no_cite",
]
TYPES = ("factoid", "complex", "multi_hop", "unanswerable")


def false_abstention_rate(gold_rows: list[dict], run_rows: list[dict]) -> float:
    by_id = {row["id"]: row for row in run_rows}
    answerable = [gold for gold in gold_rows if gold_answer_list((gold.get("answers") or {}).get("text"))]
    abstained = sum(
        normalize_answer(by_id[gold["id"]]["answers"][0]["answer_candidate"]) == "unanswerable" for gold in answerable
    )
    return abstained / len(answerable)


def answerable_em(gold_rows: list[dict], run_rows: list[dict]) -> float:
    """Exact match over the answerable questions only (to see whether abstention removed correct answers)."""
    from eval_generation import exact_match

    by_id = {row["id"]: row for row in run_rows}
    scores = [
        exact_match(by_id[gold["id"]]["answers"][0]["answer_candidate"], golds)
        for gold in gold_rows
        if (golds := gold_answer_list((gold.get("answers") or {}).get("text")))
    ]
    return sum(scores) / len(scores)


def gold_title_coverage(gold_rows: list[dict], run_rows: list[dict]) -> tuple[float, float]:
    """Over answerable questions: share whose gold titles all appear in context_titles, and the mean share of
    gold titles that do."""
    by_id = {row["id"]: row for row in run_rows}
    full, partial = [], []
    for gold in gold_rows:
        if not gold_answer_list((gold.get("answers") or {}).get("text")):
            continue
        titles = set(gold["title"])
        seen = set(by_id[gold["id"]].get("context_titles", []))
        full.append(titles <= seen)
        partial.append(len(titles & seen) / len(titles))
    return sum(full) / len(full), sum(partial) / len(partial)


def table(split: str, runs: list[str]) -> str:
    gold_rows = load_jsonl(ROOT / "data" / f"questions_{split}.jsonl")
    header = "| Run | EM | factoid | complex | multi_hop | unanswerable | Src P | Src R | False abst. |"
    lines = [header, "|:--|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for run in runs:
        path = ROOT / "runs" / split / f"{run}.jsonl"
        if not path.exists():
            continue
        run_rows = load_jsonl(path)
        metrics = evaluate(gold_rows, run_rows)
        by_type = metrics["by_type"]
        cells = [
            f"{metrics['overall']['exact_match']:.3f}",
            *(f"{by_type[qtype]['exact_match']:.3f}" for qtype in TYPES),
            f"{metrics['overall']['mean_precision']:.3f}",
            f"{metrics['overall']['mean_recall']:.3f}",
            f"{false_abstention_rate(gold_rows, run_rows):.3f}",
        ]
        lines.append(f"| `{run}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def details(split: str, run: str) -> None:
    """Per question: type, gold, top answer, EM, sources vs gold titles, gold-title coverage of the contexts."""
    from eval_generation import exact_match, source_precision, source_recall

    gold_rows = load_jsonl(ROOT / "data" / f"questions_{split}.jsonl")
    run_rows = {row["id"]: row for row in load_jsonl(ROOT / "runs" / split / f"{run}.jsonl")}
    for gold in gold_rows:
        row = run_rows[gold["id"]]
        top = row["answers"][0]
        golds = gold_answer_list(gold["answers"]["text"])
        em = exact_match(top["answer_candidate"], golds)
        seen = set(row.get("context_titles", []))
        coverage = "".join("+" if title in seen else "-" for title in dict.fromkeys(gold["title"]))
        source_info = ""
        if golds:
            source_info = f" P={source_precision(top['sources'], gold['title']):.2f} R={source_recall(top['sources'], gold['title']):.2f}"
        print(f"{gold['id']} {gold['type']:12} EM={em:.0f}{source_info} ctx[{coverage}] Q: {gold['question']}")
        print(f"    gold={golds or ['unanswerable']} titles={list(dict.fromkeys(gold['title']))}")
        print(f"    pred={top['answer_candidate']!r} sources={top['sources']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test"), default=None)
    parser.add_argument("--details", default=None, help="print per-question details for one run")
    args = parser.parse_args(argv)
    if args.details:
        details(args.split or "dev", args.details)
        return 0
    for split in [args.split] if args.split else ["test", "dev"]:
        gold_rows = load_jsonl(ROOT / "data" / f"questions_{split}.jsonl")
        print(f"\n## {split} (n = {len(gold_rows)})\n")
        print(table(split, RUNS))
        print("\nEM on answerable questions:\n")
        for run in RUNS:
            path = ROOT / "runs" / split / f"{run}.jsonl"
            if path.exists():
                print(f"- `{run}`: {answerable_em(gold_rows, load_jsonl(path)):.3f}")
        print("\nGold-title coverage of context_titles (answerable questions: all gold titles seen / mean share):\n")
        for run in RUNS:
            path = ROOT / "runs" / split / f"{run}.jsonl"
            if path.exists() and run != "closed_book":
                full, partial = gold_title_coverage(gold_rows, load_jsonl(path))
                print(f"- `{run}`: {full:.3f} / {partial:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
