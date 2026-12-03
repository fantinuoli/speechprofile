"""The context object passed to every measure."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .backends.ud import UDDocument
from .text import Speech, tokenize, split_sentences

DEFAULT_CONFIG = {
    "mattr_window": 50,         # Covington & McFall (2010); 50 suits speeches of a few hundred words
    "zipf_rare": 4.0,           # < 10 occurrences per million words
    "zipf_very_rare": 3.0,      # < 1 occurrence per million words
    "ngram_n": 3,
    "ref_min_count": 2,
    "pause_threshold": 0.25,    # seconds; silent pauses in speech-rate research typically 0.2-0.3 s
    "list_max_item_tokens": 5,
}


def ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


class ReferenceCorpus:
    """N-gram counts of authentic speeches, per language, with leave-one-out support."""

    def __init__(self, n: int = 3):
        self.n = n
        self.counts: Dict[str, Counter] = {}
        self.by_id: Dict[str, Counter] = {}

    def add(self, text: str, lang: str, id: Optional[str] = None) -> None:
        c = Counter()
        for s in split_sentences(text, lang):
            c.update(ngrams(tokenize(s, lang), self.n))
        self.counts.setdefault(lang, Counter()).update(c)
        if id is not None:
            self.by_id[id] = c

    @classmethod
    def from_records(cls, records: Iterable[dict], n: int = 3) -> "ReferenceCorpus":
        ref = cls(n)
        for r in records:
            ref.add(r["text"], r.get("lang", "en"), r.get("id"))
        return ref

    def counts_excluding(self, lang: str, id: Optional[str]) -> Counter:
        base = self.counts.get(lang, Counter())
        if id is not None and id in self.by_id:
            return base - self.by_id[id]
        return base


@dataclass
class Context:
    speech: Speech
    ud: Optional[UDDocument] = None
    surprisal: Optional[List[float]] = None          # bits per word
    annotations: Optional[Dict[str, float]] = None   # LLM annotator output
    reference: Optional[ReferenceCorpus] = None
    audio_words: Optional[List[dict]] = None         # [{"word", "start", "end"}] in seconds
    pitch_hz: Optional[List[float]] = None           # voiced F0 samples
    config: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CONFIG))

    @property
    def meta(self) -> dict:
        return self.speech.meta

    def available(self) -> set:
        av = set()
        if self.ud is not None:
            av.add("ud")
        if self.surprisal is not None:
            av.add("lm")
        if self.annotations is not None:
            av.add("llm")
        if self.reference is not None:
            av.add("ref")
        if self.meta:
            av.add("meta")
        if self.audio_words:
            av.add("audio")
        return av
