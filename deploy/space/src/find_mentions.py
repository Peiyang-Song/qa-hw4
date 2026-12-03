"""List the English Wikipedia articles that mention a name, by scanning a local copy of the
wikimedia/wikipedia dump (20231101.en parquet files from Hugging Face).

Wikipedia's robots.txt disallows its search and backlink pages for generic clients, so this is how the corpus
finds articles that mention the person without linking from her article. The hits only nominate titles; the
corpus itself is built from the current article pages by build_corpus.py.

    hf download wikimedia/wikipedia --repo-type dataset --include "20231101.en/*" --local-dir <dir>
    python src/find_mentions.py <dir>/20231101.en --pattern "Çambel" --out data/mentions.tsv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parquet_dir", type=Path)
    parser.add_argument("--pattern", action="append", required=True, help="regex; repeatable")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    pattern = "|".join(f"(?:{p})" for p in args.pattern)
    regex = re.compile(pattern)
    hits = []
    for path in sorted(args.parquet_dir.glob("*.parquet")):
        table = pq.read_table(path, columns=["id", "title", "text"])
        mask = pc.match_substring_regex(table["text"], pattern)
        for row in table.filter(mask).to_pylist():
            count = len(regex.findall(row["text"]))
            hits.append((count, row["title"], row["id"]))
        print(f"{path.name}: {len(hits)} hits so far")
    hits.sort(key=lambda hit: (-hit[0], hit[1]))
    with args.out.open("w", encoding="utf-8") as handle:
        handle.write("mentions\ttitle\tpageid\n")
        for count, title, pageid in hits:
            handle.write(f"{count}\t{title}\t{pageid}\n")
    print(f"{len(hits)} articles -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
