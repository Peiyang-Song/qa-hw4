"""The QA system: one class that runs any configuration in config.json["runs"].

Per question (only the question string goes in):
  closed_book   prompt without passages -> candidates -> answer re-ranking
  otherwise     retrieve (BM25 + dense [MiniLM | e5: improve_1], RRF, cross-encoder) -> [multihop: decompose,
                retrieve-then-read per step, merge contexts] -> generate candidates (prompt_1) -> answer selection
                [likelihood re-ranking | self-consistency voting: improve_2] -> [abstain: calibrated confidence
                gate] -> [cite: post-hoc attribution]
"""

from __future__ import annotations

from functools import lru_cache

import abstain
import cite
import multihop
from answer_rerank import likelihood_rerank
from corpus import chunk_corpus, load_corpus
from generate import UNANSWERABLE, generate_candidates
from prompts import closed_book_prompt, prompt_1
from retrieval import HybridRetriever, retrieve
from selection import draw_samples, vote

OUTPUT_KEYS = ("answer_candidate", "sources")


def run_settings(config: dict, run_name: str) -> dict:
    """The component switches of one run: config["defaults"] overridden by config["runs"][run_name]."""
    if run_name not in config["runs"]:
        raise KeyError(f"unknown run {run_name!r}; choose from {sorted(config['runs'])}")
    return {**config["defaults"], **config["runs"][run_name]}


@lru_cache(maxsize=4)
def _cached_retriever(corpus_source: str, chunking_key: tuple, retrieval_key: tuple) -> HybridRetriever:
    chunks = chunk_corpus(load_corpus(corpus_source), dict(chunking_key))
    return HybridRetriever(chunks, dict(retrieval_key))


class QASystem:
    def __init__(self, config: dict, run_name: str, corpus_source: str, decide_gate_early: bool = False):
        """decide_gate_early (the endpoint): skip the abstention gate's support score when it cannot change the
        decision (see abstain.confidence); the answers are the same, only faster."""
        self.config = config
        self.run_name = run_name
        self.decide_gate_early = decide_gate_early
        self.settings = run_settings(config, run_name)
        self.gen_cfg = config["generation"]
        self.retriever = None
        if not self.settings["closed_book"]:
            chunking = config["chunking"][self.settings["chunking"]]
            retrieval = {**config["retrieval"], **config["dense_encoders"][self.settings["dense_encoder"]]}
            self.retriever = _cached_retriever(
                corpus_source, tuple(sorted(chunking.items())), tuple(sorted(retrieval.items()))
            )

    # --- stages ----------------------------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        return retrieve(query, self.retriever, top_k or self.config["retrieval"]["top_k_contexts"])

    def generate(self, question: str, prompt: str, contexts: list[dict]) -> list[dict]:
        """Candidates, best first, chosen by the run's answer selection: the likelihood re-ranker (HW3) or
        self-consistency voting (improve_2)."""
        if self.settings["answer_selection"] == "vote":
            selection_cfg = self.config["answer_selection"]
            samples = draw_samples(prompt, contexts, self.gen_cfg, selection_cfg["num_samples"])
            return vote(samples, question, contexts, selection_cfg)
        candidates = generate_candidates(prompt, contexts, self.gen_cfg)
        rerank_cfg = self.config["answer_rerank"]
        return likelihood_rerank(candidates, prompt, rerank_cfg["likelihood_model_name"], rerank_cfg["length_normalize"])

    # --- the whole pipeline ----------------------------------------------------------------------------

    def answer(self, question: str) -> dict:
        """{"answers": [{"answer_candidate", "sources"}, ...], "context_titles": [...], "trace": {...}}"""
        trace: dict = {}
        if self.settings["closed_book"]:
            candidates = self.generate(question, closed_book_prompt(question), [])
            for candidate in candidates:
                candidate["sources"] = []
            return self._result(candidates, [], trace)

        contexts = self.retrieve(question)
        notes, chain = None, None
        seen: dict[str, dict] = {}  # every chunk shown to a generator call, for context_titles
        if self.settings["multihop"]:
            chain = multihop.run_hops(question, self, self.config["multihop"])
            if chain is not None:
                for hop in chain["hops"]:  # the generator read these chunks even if the chain goes unused
                    seen.update((context["chunk_id"], context) for context in hop["contexts"])
                trace["hops"] = [
                    {"query": hop["query"], "answer": hop["answer"]["answer_candidate"],
                     "contexts": [context["chunk_id"] for context in hop["contexts"]]}
                    for hop in chain["hops"]
                ]
                trace["chain_used"] = chain["used"]
                if chain["used"]:
                    contexts, notes = chain["contexts"], chain["notes"]
                else:
                    chain = None
        seen.update((context["chunk_id"], context) for context in contexts)
        trace["contexts"] = [context["chunk_id"] for context in contexts]

        prompt = prompt_1(question, contexts, notes)
        candidates = self.generate(question, prompt, contexts)

        if self.settings["abstain"]:
            abstain_cfg = self.config["abstain"]
            # Before calibration (src/calibrate.py) the gate only records its scores and never fires.
            threshold = abstain_cfg["thresholds"].get(self.settings["abstain_calibration"] or self.run_name, -1.0)
            scores = None
            if candidates[0]["answer_candidate"] != UNANSWERABLE:
                scores = abstain.confidence(
                    question, candidates[0], prompt, contexts, self.gen_cfg, abstain_cfg, abstain_cfg["support_weight"],
                    multihop.evidence_chain(chain) if chain else None,
                    decide_only_below=threshold if self.decide_gate_early else None,
                )
                scores["answer"] = candidates[0]["answer_candidate"]
            trace["abstain"] = scores
            candidates = abstain.gate(candidates, scores, threshold)

        if self.settings["cite"]:
            for candidate in candidates:
                candidate["sources"] = cite.attribute(candidate, contexts, question, self.config["cite"])

        return self._result(candidates, list(seen.values()), trace)

    @staticmethod
    def _result(candidates: list[dict], seen: list[dict], trace: dict) -> dict:
        answers = []
        for candidate in candidates:
            answer = {key: candidate[key] for key in OUTPUT_KEYS}
            if answer["answer_candidate"] == UNANSWERABLE:
                answer["sources"] = []
            answer["sources"] = list(dict.fromkeys(answer["sources"]))
            answers.append(answer)
        trace["candidates"] = candidates
        return {"answers": answers, "context_titles": [context["title"] for context in seen], "trace": trace}
