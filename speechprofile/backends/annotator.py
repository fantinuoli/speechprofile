"""LLM-as-annotator for rhetorical and pragmatic features.

Some features (contrastive pairs, three-part lists, irony, quotations) cannot
be counted reliably with word lists. The suite delegates them to an external
LLM through a vendor-neutral callable ``prompt -> str``. No model is trained.

Annotations must be validated against human annotators on a sample before
use; :func:`agreement` reports Cohen's kappa (presence/absence) and Spearman's
rho (counts) per category.
"""
from __future__ import annotations

import json
import re
from typing import Callable, Dict, List, Sequence

import numpy as np
from scipy import stats

CATEGORIES = {
    "enumerations": "Explicit lists of four or more parallel items, or a sequence of points introduced by ordinal markers (first, second, third...).",
    "three_part_lists": "Lists of exactly three parallel items used for rhetorical effect (e.g., 'jobs, growth and security').",
    "contrastive_pairs": "Explicit contrasts between two ideas within one or two sentences (e.g., 'not X but Y', 'X, whereas Y').",
    "rhetorical_questions": "Questions asked for effect, not expecting an answer from the audience.",
    "irony": "Statements whose intended meaning is the opposite of, or clearly different from, the literal meaning.",
    "quotations": "Direct or indirect quotations of other speakers, documents or sayings.",
}

PROMPT_TEMPLATE = """You are annotating a speech used for conference-interpreter training.
Count the occurrences of each category defined below in the speech.
Definitions:
{definitions}

Return ONLY a JSON object with these integer keys: {keys}.

Speech (language: {lang}):
\"\"\"
{text}
\"\"\"
"""

AnnotatorFn = Callable[[str], str]


def build_prompt(text: str, lang: str, categories: Dict[str, str] = CATEGORIES) -> str:
    defs = "\n".join(f"- {k}: {v}" for k, v in categories.items())
    return PROMPT_TEMPLATE.format(definitions=defs, keys=", ".join(categories), lang=lang, text=text)


def parse_response(response: str, categories: Sequence[str] = tuple(CATEGORIES)) -> Dict[str, float]:
    match = re.search(r"\{.*\}", response, flags=re.S)
    if not match:
        raise ValueError("Annotator response contains no JSON object")
    data = json.loads(match.group(0))
    return {k: float(data.get(k, float("nan"))) for k in categories}


def annotate(text: str, lang: str, call: AnnotatorFn, categories: Dict[str, str] = CATEGORIES) -> Dict[str, float]:
    """Annotate one speech with an LLM callable (``prompt -> response text``)."""
    return parse_response(call(build_prompt(text, lang, categories)), list(categories))


def agreement(a: List[Dict[str, float]], b: List[Dict[str, float]],
              categories: Sequence[str] = tuple(CATEGORIES)) -> Dict[str, Dict[str, float]]:
    """Agreement between two annotation sets (e.g., LLM vs human) per category."""
    out: Dict[str, Dict[str, float]] = {}
    for c in categories:
        x = np.array([d[c] for d in a], dtype=float)
        y = np.array([d[c] for d in b], dtype=float)
        out[c] = {"kappa_presence": cohen_kappa(x > 0, y > 0),
                  "spearman_counts": float(stats.spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else float("nan"),
                  "n": int(len(x))}
    return out


def cohen_kappa(x: Sequence[bool], y: Sequence[bool]) -> float:
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    po = float(np.mean(x == y))
    pe = float(np.mean(x) * np.mean(y) + np.mean(~x) * np.mean(~y))
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)
