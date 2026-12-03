"""Measure registry: every measure carries its link to the construct and theory."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

# Requirements a measure may have, beyond plain text:
#   "ud"    - a Universal Dependencies parse (any parser, or CoNLL-U files)
#   "lm"    - per-word surprisal from an existing language model
#   "llm"   - annotations from an LLM annotator (validated on a human sample)
#   "ref"   - a reference corpus of authentic speeches (same language)
#   "meta"  - request metadata (requested length, rate, glossary)
#   "audio" - word timestamps (and optionally a waveform) of the voiced speech
REQUIREMENTS = ("ud", "lm", "llm", "ref", "meta", "audio")


@dataclass(frozen=True)
class Measure:
    id: str
    label: str
    construct: str          # controllability | genre authenticity | deliverability | adherence
    dimension: str          # e.g. lexical, syntactic, informational, rhetorical, orality, delivery
    layer: int              # validation layer (Table 2 of the paper) the measure informs
    unit: str
    description: str
    theory: str             # short pointer to the literature
    requires: Tuple[str, ...] = ()
    direction: str = ""     # how to read higher values
    fn: Optional[Callable] = field(default=None, compare=False, repr=False)


_REGISTRY: Dict[str, Measure] = {}


def measure(**meta) -> Callable:
    """Decorator registering a function ``ctx -> float | None`` as a measure."""
    def deco(fn: Callable) -> Callable:
        m = Measure(fn=fn, **meta)
        if m.id in _REGISTRY:
            raise ValueError(f"duplicate measure id {m.id}")
        for r in m.requires:
            if r not in REQUIREMENTS:
                raise ValueError(f"unknown requirement {r}")
        _REGISTRY[m.id] = m
        return fn
    return deco


def all_measures() -> List[Measure]:
    return list(_REGISTRY.values())


def get(measure_id: str) -> Measure:
    return _REGISTRY[measure_id]


def catalogue_markdown() -> str:
    """The measure catalogue as a Markdown table (used for documentation and the paper)."""
    rows = ["| ID | Measure | Construct / dimension | Layer | Requires | Theory |",
            "|---|---|---|---|---|---|"]
    for m in all_measures():
        req = ", ".join(m.requires) or "text only"
        rows.append(f"| `{m.id}` | {m.label} ({m.unit}) | {m.construct} / {m.dimension} | {m.layer} | {req} | {m.theory} |")
    return "\n".join(rows)
