"""Loading the context document corpus and cutting it into chunks.

Two chunkers:
- "words" (baseline_rag, from HW3): consecutive, non-overlapping 100-word windows sliced out of the raw text.
- "sections": structure-aware chunks, compared on dev by src/retrieval_eval.py and not used by any run. An article is split into blocks at blank lines; a short block
  without sentence punctuation is a section heading, and every chunk records the section it sits in. Paragraphs
  of one section are packed into chunks of at most max_words words, a paragraph longer than that is split at
  sentence boundaries with overlap_sentences sentences repeated between neighbours, and a chunk never crosses a
  section boundary. Encoders and the generator see "title (section)" before the chunk text.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

_WORD_RE = re.compile(r"\S+")
# A sentence ends at . ! or ? followed by whitespace and an upper-case letter, digit or quote.
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9ÇŞĞÜÖİ])")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    title: str
    text: str
    section: str = ""


def load_corpus(source: str) -> list[dict]:
    """Rows {"title", "pageid", "text"} from a local CSV/JSONL file or a Hugging Face dataset id."""
    path = Path(source)
    if path.suffix == ".csv" and path.exists():
        csv.field_size_limit(sys.maxsize)
        with path.open(encoding="utf-8", newline="") as handle:
            return [{**row, "pageid": int(row["pageid"])} for row in csv.DictReader(handle)]
    if path.suffix == ".jsonl" and path.exists():
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    from datasets import load_dataset

    return [dict(row) for row in load_dataset(source, split="train")]


# --- baseline: fixed word windows -----------------------------------------------------------------------


def split_words(text: str, words_per_chunk: int) -> list[str]:
    """Consecutive, non-overlapping windows of words_per_chunk words, sliced out of the original string."""
    spans = [match.span() for match in _WORD_RE.finditer(text)]
    passages = []
    for start in range(0, len(spans), words_per_chunk):
        window = spans[start : start + words_per_chunk]
        passages.append(text[window[0][0] : window[-1][1]])
    return passages


def word_chunks(articles: list[dict], words_per_chunk: int) -> list[Chunk]:
    chunks = []
    for article in articles:
        for index, passage in enumerate(split_words(article["text"], words_per_chunk)):
            chunks.append(Chunk(f"{article['pageid']}:{index}", article["title"], passage))
    return chunks


# --- section-aware chunks (dev diagnostics only) ---------------------------------------------------------------------


def _is_heading(block: str) -> bool:
    words = block.split()
    return "\n" not in block and 0 < len(words) <= 10 and not re.search(r"[.!?:;,]$", block) and block[0].isupper()


def split_sentences(paragraph: str) -> list[str]:
    return [sentence for sentence in _SENTENCE_END_RE.split(paragraph) if sentence.strip()]


def _windows(sentences: list[str], max_words: int, overlap: int) -> list[str]:
    """Pack sentences into windows of at most max_words words (a longer sentence stands alone), repeating the
    last `overlap` sentences of a window at the start of the next."""
    windows, start = [], 0
    while start < len(sentences):
        end, words = start, 0
        while end < len(sentences) and (end == start or words + len(sentences[end].split()) <= max_words):
            words += len(sentences[end].split())
            end += 1
        windows.append(" ".join(sentences[start:end]))
        if end >= len(sentences):
            break
        start = max(end - overlap, start + 1)
    return windows


def section_chunks(articles: list[dict], max_words: int, overlap_sentences: int) -> list[Chunk]:
    chunks = []
    for article in articles:
        section, pending, pending_words, index = "", [], 0, 0

        def flush() -> None:
            nonlocal pending, pending_words, index
            if pending:
                chunks.append(Chunk(f"{article['pageid']}:{index}", article["title"], "\n".join(pending), section))
                index += 1
            pending, pending_words = [], 0

        for block in (block.strip() for block in article["text"].split("\n\n")):
            if not block:
                continue
            if _is_heading(block):
                flush()
                section = block
                continue
            words = len(block.split())
            if words > max_words:
                flush()
                lines = block.split("\n")
                units = lines if len(lines) > 1 else split_sentences(block)  # list/table rows, else sentences
                for window in _windows(units, max_words, 0 if len(lines) > 1 else overlap_sentences):
                    pending = [window]
                    flush()
            else:
                if pending_words + words > max_words:
                    flush()
                pending.append(block)
                pending_words += words
        flush()
    return chunks


def chunk_corpus(articles: list[dict], chunking: dict) -> list[Chunk]:
    if chunking["method"] == "words":
        return word_chunks(articles, chunking["chunk_words"])
    if chunking["method"] == "sections":
        return section_chunks(articles, chunking["max_words"], chunking["overlap_sentences"])
    raise ValueError(f"unknown chunking method {chunking['method']}")


def chunk_heading(chunk: dict | Chunk) -> str:
    """The title, plus the section when the chunker recorded one."""
    title = chunk["title"] if isinstance(chunk, dict) else chunk.title
    section = (chunk.get("section") if isinstance(chunk, dict) else chunk.section) or ""
    return f"{title} ({section})" if section else title


def passage_text(chunk: dict | Chunk) -> str:
    """What every encoder sees for a chunk: its heading, then its text."""
    text = chunk["text"] if isinstance(chunk, dict) else chunk.text
    return f"{chunk_heading(chunk)}\n{text}"
