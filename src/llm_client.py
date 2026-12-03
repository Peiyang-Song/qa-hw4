"""All LLM calls go here, so the rest of the system is provider-agnostic.

call_llm sends one chat completion to the course AI Gateway (an OpenAI-compatible LiteLLM proxy) and memoizes it
on disk; score_sequence_likelihood scores a completion under a local causal LM (baseline answer re-ranking).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Every API response is appended here with its token counts and LiteLLM's reported cost.
RESPONSE_CACHE = Path(os.environ.get("LLM_CACHE_PATH", ROOT / "cache" / "llm_responses.jsonl"))
DEFAULT_BUDGET_USD = 30.0  # refuse new requests once the recorded spend reaches this (override: LLM_BUDGET_USD)

_lock = threading.Lock()
_responses: dict[str, dict] | None = None  # the on-disk cache, loaded on first use
_spend = {"cache": 0.0, "key": 0.0}  # recorded spend of the cache; the key's total as last reported by the gateway


class BudgetExceeded(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _client():
    from openai import OpenAI

    return OpenAI(
        api_key=os.environ["LITELLM_API_KEY"],
        base_url=os.environ["LITELLM_BASE_URL"],
        max_retries=int(os.environ.get("LLM_MAX_RETRIES", 6)),
        timeout=float(os.environ.get("LLM_TIMEOUT_SECONDS", 60)),
    )


def _cached_responses() -> dict[str, dict]:
    global _responses
    with _lock:
        if _responses is None:
            _responses = {}
            if RESPONSE_CACHE.exists():
                with RESPONSE_CACHE.open(encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            record = json.loads(line)
                            _responses[record["key"]] = record
            _spend["cache"] = sum(record.get("cost") or 0.0 for record in _responses.values())
        return _responses


def total_spend() -> float:
    """US dollars spent on every response in the cache, as reported by the gateway."""
    _cached_responses()
    return _spend["cache"]


def spend_guard() -> float:
    """The larger of this cache's recorded spend and the key's total spend reported by the gateway."""
    return max(total_spend(), _spend["key"])


def call_llm(prompt: str, model_name: str, temperature: float = 0.0, max_tokens: int = 512, sample_index: int = 0) -> str:
    """Return the model's text reply to one user turn.

    The call is memoized on disk by (model, prompt, temperature, max_tokens, sample_index): re-running a step
    replays the stored text instead of paying for it again. sample_index separates independent samples of the
    same prompt (the gateway's Llama endpoint takes no seed). Thread-safe.
    """
    key_fields = [model_name, None, prompt, temperature, max_tokens, sample_index]
    key = hashlib.sha256(json.dumps(key_fields, ensure_ascii=False).encode("utf-8")).hexdigest()
    responses = _cached_responses()
    with _lock:
        if key in responses:
            return responses[key]["text"]

    budget = float(os.environ.get("LLM_BUDGET_USD", DEFAULT_BUDGET_USD))
    if spend_guard() >= budget:
        raise BudgetExceeded(f"LLM spend ${spend_guard():.2f} reached the ${budget:.2f} budget (LLM_BUDGET_USD)")

    raw = _client().chat.completions.with_raw_response.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    completion = raw.parse()
    usage = completion.usage
    record = {
        "key": key,
        "model": model_name,
        "temperature": temperature,
        "sample_index": sample_index,
        "text": completion.choices[0].message.content or "",
        "finish_reason": completion.choices[0].finish_reason,
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "cost": float(raw.headers.get("x-litellm-response-cost") or 0.0),
    }
    with _lock:
        if raw.headers.get("x-litellm-key-spend"):
            _spend["key"] = float(raw.headers["x-litellm-key-spend"])
        _spend["cache"] += record["cost"]
        responses[key] = record
        try:
            RESPONSE_CACHE.parent.mkdir(parents=True, exist_ok=True)
            with RESPONSE_CACHE.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass  # a read-only deployment still answers; it just does not persist the cache
    return record["text"]


# --- likelihood scoring (baseline answer re-ranker; needs torch + transformers) ----------------------------

# The scored answer follows this cue in the assistant turn.
ANSWER_CUE = "Answer:"


@lru_cache(maxsize=None)
def _scoring_model(model_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
    return tokenizer, model


@dataclass
class _PromptState:
    """KV cache and next-token logits of the most recently scored prompt: all candidates of a question are
    scored against the same prompt, so it is encoded once per question."""

    key: tuple[str, str] | None = None
    past: object = None
    next_logits: object = None


_last_prompt = _PromptState()


def _encode_prompt(prompt: str, model_name: str, tokenizer, model) -> _PromptState:
    import torch

    state = _last_prompt
    if state.key != (model_name, prompt):
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer(chat + ANSWER_CUE, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
        with torch.inference_mode():
            output = model(input_ids=ids, use_cache=True)
        state.key, state.past, state.next_logits = (model_name, prompt), output.past_key_values, output.logits[0, -1]
    return state


def score_sequence_likelihood(prompt: str, completion: str, model_name: str, length_normalize: bool = True) -> float:
    """Log-probability of `completion` after `prompt` under model_name (mean per token if length_normalize).

    The prompt is the user turn of the model's chat template; the assistant turn is ANSWER_CUE followed by the
    completion, and only the completion's tokens are scored.
    """
    import torch

    if not completion.strip():
        return float("-inf")
    tokenizer, model = _scoring_model(model_name)
    target = tokenizer(" " + completion.strip(), add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    state = _encode_prompt(prompt, model_name, tokenizer, model)
    with torch.inference_mode():
        output = model(input_ids=target, past_key_values=state.past, use_cache=True)
        state.past.crop(-target.shape[1])  # drop the completion again, so the next candidate sees only the prompt
        logits = torch.cat([state.next_logits[None], output.logits[0, :-1]]).float()
        token_logprobs = torch.log_softmax(logits, dim=-1).gather(1, target[0][:, None]).squeeze(1)
    total = token_logprobs.sum().item()
    return total / target.shape[1] if length_normalize else total
