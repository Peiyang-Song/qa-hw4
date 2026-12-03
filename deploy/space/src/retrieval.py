"""Hybrid retrieval and context re-ranking (from HW3's retrieve_rrf.py and context_rerank.py).

BM25 (lowercase word tokens without English stop words) and a dense bi-encoder (FAISS inner product over unit
vectors) each rank every chunk; their top candidate_k lists are fused with reciprocal rank fusion
(1 / (rrf_k + rank)), the top pool_k form the pool, and a cross-encoder re-ranks the pool. Only the question
(or a query derived from it) is ever passed in.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from corpus import Chunk, passage_text

_TOKEN_RE = re.compile(r"\w+")
# The endpoint answers questions in parallel threads; Hugging Face fast tokenizers must not be used by two threads
# at once, so every local-model call takes this lock (gateway calls do not, and stay concurrent).
MODEL_LOCK = threading.Lock()
EMBEDDING_CACHE = Path(os.environ.get("EMBEDDING_CACHE_DIR", Path(__file__).resolve().parents[1] / "cache"))


def _stop_words() -> frozenset[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return frozenset(ENGLISH_STOP_WORDS)


STOP_WORDS = _stop_words()


def tokenize(text: str) -> list[str]:
    """BM25 analyzer: lowercase word tokens without English stop words."""
    return [token for token in _TOKEN_RE.findall(text.lower()) if token not in STOP_WORDS]


@lru_cache(maxsize=None)
def _sentence_encoder(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


@lru_cache(maxsize=None)
def _cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def embedding_cache_path(passages: list[str], model_name: str) -> Path:
    digest = hashlib.sha256(("\x00".join([model_name, *passages])).encode("utf-8")).hexdigest()[:16]
    return EMBEDDING_CACHE / f"embeddings_{digest}.npy"


def encoder_passages(chunks: list[Chunk], config: dict) -> list[str]:
    """What the dense encoder embeds for each chunk: its passage prefix (if any), heading and text."""
    return [config.get("dense_passage_prefix", "") + passage_text(chunk) for chunk in chunks]


class HybridRetriever:
    """Indexes are built once per (corpus, chunking); search() runs per query."""

    def __init__(self, chunks: list[Chunk], config: dict):
        import faiss
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.config = config
        passages = [passage_text(chunk) for chunk in chunks]
        self.bm25 = BM25Okapi([tokenize(passage) for passage in passages], k1=config["bm25_k1"], b=config["bm25_b"])
        self.encoder = _sentence_encoder(config["dense_model_name"])
        self.query_prefix = config.get("dense_query_prefix", "")
        vectors = self._embed(encoder_passages(chunks, config), config["dense_model_name"])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def _embed(self, passages: list[str], model_name: str) -> np.ndarray:
        """Chunk embeddings, cached on disk by a hash of the model and the passages."""
        path = embedding_cache_path(passages, model_name)
        if path.exists():
            return np.load(path)
        vectors = self.encoder.encode(passages, batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vectors)
        except OSError:
            pass
        return vectors

    def sparse_ranking(self, query: str, k: int) -> list[int]:
        """Positions of the top-k BM25 chunks; chunks sharing no term with the query are not retrieved."""
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")[:k]
        return [int(position) for position in order if scores[position] > 0]

    def dense_ranking(self, query: str, k: int) -> list[int]:
        with MODEL_LOCK:
            vector = self.encoder.encode([self.query_prefix + query], normalize_embeddings=True, convert_to_numpy=True)
        _, ids = self.index.search(np.ascontiguousarray(vector, dtype=np.float32), min(k, self.index.ntotal))
        return [int(position) for position in ids[0] if position >= 0]

    def rrf(self, query: str) -> list[dict]:
        """Top pool_k chunks by RRF over the two rankings, as {"chunk_id", "title", "section", "text", "rrf"}."""
        candidate_k, rrf_k, pool_k = self.config["candidate_k"], self.config["rrf_k"], self.config["pool_k"]
        fused: defaultdict[int, float] = defaultdict(float)
        for ranking in (self.sparse_ranking(query, candidate_k), self.dense_ranking(query, candidate_k)):
            for rank, position in enumerate(ranking, start=1):
                fused[position] += 1 / (rrf_k + rank)
        order = sorted(fused, key=lambda position: (-fused[position], position))[:pool_k]
        return [self._as_dict(position, rrf=fused[position]) for position in order]

    def _as_dict(self, position: int, **scores) -> dict:
        chunk = self.chunks[position]
        return {"chunk_id": chunk.chunk_id, "title": chunk.title, "section": chunk.section, "text": chunk.text, **scores}


def cross_encoder_rerank(query: str, contexts: list[dict], model_name: str) -> list[dict]:
    """Contexts sorted by cross-encoder relevance to the query, best first (stable on ties); adds "score"."""
    if not contexts:
        return []
    model = _cross_encoder(model_name)
    with MODEL_LOCK:
        scores = model.predict([(query, passage_text(context)) for context in contexts], convert_to_numpy=True)
    order = sorted(range(len(contexts)), key=lambda i: -float(scores[i]))
    return [{**contexts[i], "score": float(scores[i])} for i in order]


def retrieve(query: str, retriever: HybridRetriever, top_k: int) -> list[dict]:
    """RRF pool, re-ranked by the cross-encoder, cut to top_k."""
    pool = retriever.rrf(query)
    return cross_encoder_rerank(query, pool, retriever.config["cross_encoder_model_name"])[:top_k]
