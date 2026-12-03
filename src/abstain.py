"""Abstention capability: a confidence gate calibrated on dev.

The answer the pipeline settled on is checked against the evidence by two independent signals:

- support: the generator (temperature 0) restates the question and answer as one declarative claim, and a local
  NLI model (DeBERTa-v3 trained on MNLI/FEVER/ANLI) scores whether the retrieved passages entail it. support is
  the highest entailment probability over the top premise_top_k passages and the cited passages one by one, the
  cited passages joined, and, for a decomposed question, the evidence chain (the chunk each step's answer came
  from, joined).
- agreement: num_samples further samples of the same prompt (the generator's temperature, 0.7); agreement is the
  share whose top answer agrees with the chosen one (one normalized answer contains the other).

confidence = support_weight * support + (1 - support_weight) * agreement, with support_weight fixed at 0.5 (the
two signals count equally). The system answers "unanswerable" when confidence < threshold; the threshold is
calibrated on dev only (src/calibrate.py) and stored in config.json["abstain"]["thresholds"]. When the
generator itself abstains, the gate does not overrule it.
"""

from __future__ import annotations

from functools import lru_cache

from corpus import passage_text
from generate import UNANSWERABLE, generate_candidates
from llm_client import call_llm
from metrics import normalize_answer
from retrieval import MODEL_LOCK
from selection import agrees, sample_index

CLAIM_PROMPT = """Rewrite the question and its answer as one short declarative sentence that states the answer. Reply with the sentence only.

Question: Who designed the Eiffel Tower's structure?
Answer: Maurice Koechlin and Émile Nouguier
Sentence: Maurice Koechlin and Émile Nouguier designed the Eiffel Tower's structure.

Question: Why did the ship sink?
Answer: it struck an iceberg
Sentence: The ship sank because it struck an iceberg.

Question: {question}
Answer: {answer}
Sentence:"""


def parse_claim(response: str, answer: str) -> str | None:
    """The claim sentence in a response: lines that introduce something ("Here is the sentence:") are skipped,
    and a line that contains the answer is preferred."""
    lines = []
    for line in response.strip().splitlines():
        line = line.strip().strip('"*').removeprefix("Sentence:").strip().strip('"')
        if line and not line.endswith(":"):
            lines.append(line)
    answer_words = set(normalize_answer(answer).split())
    for line in lines:
        if answer_words and answer_words <= set(normalize_answer(line).split()):
            return line
    return lines[0] if lines else None


def make_claim(question: str, answer: str, gen_cfg: dict, cfg: dict) -> str:
    response = call_llm(
        CLAIM_PROMPT.format(question=question, answer=answer),
        model_name=gen_cfg["model_name"],
        temperature=cfg["claim_temperature"],
        max_tokens=cfg["claim_max_tokens"],
    )
    return parse_claim(response, answer) or f"{question} {answer}"


@lru_cache(maxsize=None)
def _nli(model_name: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    entail = next(i for i, label in model.config.id2label.items() if label.lower().startswith("entail"))
    return tokenizer, model, entail


def entailment(premises: list[str], hypothesis: str, model_name: str, max_length: int = 512) -> list[float]:
    """P(entailment) of the hypothesis given each premise."""
    if not premises:
        return []
    tokenizer, model, entail = _nli(model_name)
    with MODEL_LOCK:
        return _entailment(tokenizer, model, entail, premises, hypothesis, max_length)


def _entailment(tokenizer, model, entail: int, premises: list[str], hypothesis: str, max_length: int) -> list[float]:
    import torch

    batch = tokenizer(premises, [hypothesis] * len(premises), truncation="only_first", max_length=max_length,
                      padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        probs = model(**batch).logits.float().softmax(dim=-1)[:, entail]
    return probs.tolist()


def support(claim: str, contexts: list[dict], cited: list[int], cfg: dict, chain: list[dict] | None = None) -> float:
    """Highest entailment of the claim by: each of the top premise_top_k contexts and each cited context alone;
    the generator's cited contexts joined; and, for a multi-hop answer, the evidence chain (each step's cited
    chunk, joined), since no single passage states a bridged fact."""
    cited_contexts = [contexts[n - 1] for n in cited if 1 <= n <= len(contexts)]
    singles = {context["chunk_id"]: context for context in [*contexts[: cfg["premise_top_k"]], *cited_contexts]}
    premises = [passage_text(context) for context in singles.values()]
    if len(cited_contexts) > 1:
        premises.append("\n\n".join(passage_text(context) for context in cited_contexts))
    if chain:
        premises.append("\n\n".join(passage_text(evidence) for evidence in chain))
    return max(entailment(premises, claim, cfg["nli_model_name"], cfg["nli_max_length"]), default=0.0)


def agreement(answer: str, prompt: str, contexts: list[dict], gen_cfg: dict, num_samples: int) -> float:
    """Share of further samples of the prompt (samples 1..num_samples, shared with answer voting) whose top
    answer agrees with `answer`."""
    matches = 0
    for sample in range(1, num_samples + 1):
        sampled = generate_candidates(prompt, contexts, gen_cfg, first_sample_index=sample_index(sample))
        matches += agrees(sampled[0]["answer_candidate"], answer)
    return matches / num_samples if num_samples else 1.0


def confidence(
    question: str, top: dict, prompt: str, contexts: list[dict], gen_cfg: dict, cfg: dict, weight: float,
    chain: list[dict] | None = None, decide_only_below: float | None = None,
) -> dict:
    """{"claim", "support", "agreement", "confidence"} for a non-abstaining top candidate. chain: the evidence
    chunk of each multi-hop step, if the question was decomposed.

    decide_only_below (the endpoint passes its threshold): support is at most 1, so once (1 - weight) * agreement
    reaches the threshold the gate cannot fire whatever the support is; the claim and the NLI model are then
    skipped (support and confidence are None). Batch runs compute every score, since calibration needs them."""
    agreement_score = agreement(top["answer_candidate"], prompt, contexts, gen_cfg, cfg["num_samples"])
    if decide_only_below is not None and (1 - weight) * agreement_score >= decide_only_below:
        return {"claim": None, "support": None, "agreement": agreement_score, "confidence": None}
    claim = make_claim(question, top["answer_candidate"], gen_cfg, cfg)
    support_score = support(claim, contexts, top.get("passages", []), cfg, chain)
    return {
        "claim": claim,
        "support": support_score,
        "agreement": agreement_score,
        "confidence": weight * support_score + (1 - weight) * agreement_score,
    }


def gate(candidates: list[dict], scores: dict | None, threshold: float) -> list[dict]:
    """Abstain (a single "unanswerable" candidate) when the confidence is below the threshold."""
    if scores is None or candidates[0]["answer_candidate"] == UNANSWERABLE:
        return candidates
    if scores["confidence"] is None or scores["confidence"] >= threshold:  # None: decided without support
        return candidates
    return [{"answer_candidate": UNANSWERABLE, "sources": [], "passages": []}]
