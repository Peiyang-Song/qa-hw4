"""Write one run file: runs/<split>/<run_name>.jsonl (and its trace under runs/traces/<split>/).

    python src/run.py --run baseline_rag --split dev
    python src/run.py --run final --split test --corpus <hf-user>/<corpus-name>

Only each question's "question" string is passed to the system; "id" and "type" are copied into the output row
for scoring.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from system import QASystem

ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="a run name from config.json['runs']")
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--corpus", default=None, help="Hugging Face dataset id or local CSV (default: config)")
    parser.add_argument("--questions", type=Path, default=None, help="default: data/questions_<split>.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    corpus = args.corpus or config["corpus"]
    questions = load_jsonl(args.questions or ROOT / "data" / f"questions_{args.split}.jsonl")
    system = QASystem(config, args.run, corpus)

    out_path = args.out_dir / args.split / f"{args.run}.jsonl"
    trace_path = args.out_dir / "traces" / args.split / f"{args.run}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with out_path.open("w", encoding="utf-8") as out, trace_path.open("w", encoding="utf-8") as traces:
        for number, row in enumerate(questions, start=1):
            result = system.answer(row["question"])
            out.write(
                json.dumps(
                    {
                        "answers": result["answers"],
                        "id": row["id"],
                        "question": row["question"],
                        "type": row["type"],
                        "context_titles": result["context_titles"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            traces.write(json.dumps({"id": row["id"], **result["trace"]}, ensure_ascii=False, default=float) + "\n")
            print(f"[{args.run}/{args.split}] {number}/{len(questions)} {result['answers'][0]['answer_candidate'][:60]!r}", file=sys.stderr)
    print(f"wrote {out_path} in {time.time() - start:.0f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
