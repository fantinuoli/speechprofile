"""Surprisal from an existing (pre-trained) causal language model.

No training is involved: the model is used only to score text. Any callable
``text -> list[float]`` returning per-word surprisal in bits can be plugged in,
which keeps the suite independent of a particular model family.
"""
from __future__ import annotations

import math
import re
from typing import Callable, List

SurprisalFn = Callable[[str], List[float]]


def hf_surprisal(model_name: str, device: str = "cpu", max_tokens: int = 1024) -> SurprisalFn:
    """Per-word surprisal (bits) with a Hugging Face causal LM (lazy import).

    Sub-word surprisals are summed to whitespace-delimited words. Long texts
    are scored in non-overlapping windows of ``max_tokens``; the first token of
    each window has no left context and is skipped.
    """
    import torch  # noqa: WPS433
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: WPS433

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()

    def _score(text: str) -> List[float]:
        words = text.split()
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        token_bits: List[float] = [float("nan")] * len(ids)
        for start in range(0, len(ids), max_tokens):
            chunk = ids[start:start + max_tokens]
            with torch.no_grad():
                logits = model(torch.tensor([chunk], device=device)).logits[0]
            logp = torch.log_softmax(logits, dim=-1)
            for k in range(1, len(chunk)):
                token_bits[start + k] = float(-logp[k - 1, chunk[k]] / math.log(2))
        # map tokens to whitespace words via character offsets
        spans, pos = [], 0
        for w in words:
            s = text.index(w, pos)
            spans.append((s, s + len(w)))
            pos = s + len(w)
        word_bits = [0.0] * len(words)
        wi = 0
        for (a, b), bits in zip(offsets, token_bits):
            while wi < len(spans) - 1 and a >= spans[wi][1]:
                wi += 1
            if not math.isnan(bits):
                word_bits[wi] += bits
        return [b for w, b in zip(words, word_bits) if re.search(r"\w", w)]

    return _score
