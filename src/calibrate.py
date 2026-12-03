"""Calibrate the abstention threshold on dev (never on test).

Reads runs/traces/dev/<run>.jsonl, where every question whose generator did not abstain has its pre-gate answer
and its support and agreement scores, and computes confidence = w * support + (1 - w) * agreement with the
fixed w = config["abstain"]["support_weight"]. The objective is dev exact match after gating: an abstention is
right on an unanswerable question and costs a point on an answerable question only if the answer it replaces
was right. The thresholds with the best EM form intervals between neighbouring dev confidences; the threshold is
the midpoint of the widest such interval, so it keeps the largest margin from the dev scores on both sides. The
result goes to config.json["abstain"]["thresholds"][<run>].

    python src/calibrate.py --run abstain
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_generation import exact_match, gold_answer_list, load_jsonl

ROOT = Path(__file__).resolve().parents[1]


def confidence(scores: dict, weight: float) -> float:
    return weight * scores["support"] + (1 - weight) * scores["agreement"]


def outcomes(gold_rows: list[dict], traces: dict[str, dict], weight: float, threshold: float) -> tuple[float, float]:
    """(EM, false abstention rate) on dev if the gate used this threshold."""
    em, answerable, false_abstentions = [], 0, 0
    for gold in gold_rows:
        golds = gold_answer_list(gold["answers"]["text"])
        scores = traces[gold["id"]].get("abstain")
        if scores is None:  # the generator abstained itself
            answer = "unanswerable"
        else:
            answer = scores["answer"] if confidence(scores, weight) >= threshold else "unanswerable"
        em.append(exact_match(answer, golds))
        if golds:
            answerable += 1
            false_abstentions += answer == "unanswerable"
    return sum(em) / len(em), false_abstentions / answerable


def calibrate(gold_rows: list[dict], traces: dict[str, dict], weight: float) -> dict:
    confidences = sorted({confidence(t["abstain"], weight) for t in traces.values() if t.get("abstain")})
    # A threshold t abstains when confidence < t, so the outcome is constant between neighbouring confidences.
    edges = [0.0, *confidences, 1.0]
    intervals = []
    for low, high in zip(edges, edges[1:]):
        if high > low:
            intervals.append((low, high, outcomes(gold_rows, traces, weight, (low + high) / 2)[0]))
    top_em = max(em for _, _, em in intervals)
    runs, current = [], None  # maximal runs of neighbouring intervals with the best EM
    for low, high, em in intervals:
        if em == top_em:
            current = [current[0], high] if current else [low, high]
        elif current:
            runs.append(current)
            current = None
    if current:
        runs.append(current)
    low, high = max(runs, key=lambda run: run[1] - run[0])
    threshold = (low + high) / 2
    em, far = outcomes(gold_rows, traces, weight, threshold)
    return {"threshold": round(threshold, 4), "dev_em": em, "dev_false_abstention": round(far, 4),
            "interval": [round(low, 4), round(high, 4)]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="the dev run whose traces hold the gate's scores")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    args = parser.parse_args(argv)

    gold_rows = load_jsonl(ROOT / "data" / "questions_dev.jsonl")
    traces = {row["id"]: row for row in load_jsonl(ROOT / "runs" / "traces" / "dev" / f"{args.run}.jsonl")}
    config = json.loads(args.config.read_text(encoding="utf-8"))
    chosen = calibrate(gold_rows, traces, config["abstain"]["support_weight"])
    config["abstain"]["thresholds"][args.run] = chosen["threshold"]
    args.config.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{args.run}: {chosen}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
