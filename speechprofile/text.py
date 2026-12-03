"""Text preprocessing: language resources, sentence splitting and tokenisation.

Everything here is deterministic and model-free. Tokenisation relies on
``wordfreq.tokenize`` so that tokens are consistent with the frequency lists
used by the lexical measures.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Dict, List, Optional, Sequence

import wordfreq

SUPPORTED_LEXICON_LANGS = ("en", "de", "fr", "es", "it")

_ABBREV = {
    "en": ["mr", "mrs", "ms", "dr", "prof", "e.g", "i.e", "etc", "vs", "no", "art", "para"],
    "de": ["z.b", "d.h", "usw", "bzw", "dr", "prof", "nr", "art", "abs"],
    "fr": ["m", "mme", "dr", "p.ex", "etc", "art", "n°"],
    "es": ["sr", "sra", "dr", "dra", "p.ej", "etc", "art", "núm"],
    "it": ["sig", "dott", "prof", "ecc", "art", "n"],
}

_NUMBER_RE = re.compile(r"\d+(?:[.,  ]\d{3})*(?:[.,]\d+)?\s?%?")


@lru_cache(maxsize=None)
def load_lexicon(lang: str) -> Dict[str, object]:
    """Load the lexical resources for a language (empty dict if unavailable).

    Researchers can add languages by placing a ``<lang>.json`` file with the
    same keys in ``speechprofile/resources`` or by calling
    :func:`register_lexicon`.
    """
    if lang in _CUSTOM_LEXICA:
        return _CUSTOM_LEXICA[lang]
    try:
        data = resources.files("speechprofile.resources").joinpath(f"{lang}.json").read_text("utf-8")
    except (FileNotFoundError, ModuleNotFoundError):
        return {}
    return json.loads(data)


_CUSTOM_LEXICA: Dict[str, Dict[str, object]] = {}


def register_lexicon(lang: str, lexicon: Dict[str, object]) -> None:
    """Register (or override) lexical resources for a language at runtime."""
    _CUSTOM_LEXICA[lang] = lexicon
    load_lexicon.cache_clear()


def split_sentences(text: str, lang: str = "en") -> List[str]:
    """Rule-based sentence splitter (punctuation + abbreviation list).

    Works for alphabetic languages and for Chinese/Japanese full-width
    punctuation. For research use with parsed input, sentences are taken
    from the parse instead.
    """
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    if lang in ("zh", "ja"):
        parts = re.split(r"(?<=[。！？!?])", text)
        return [p.strip() for p in parts if p.strip()]
    abbrev = set(_ABBREV.get(lang, []))
    candidates = re.split(r"(?<=[.!?…])\s+(?=[\"'«“(\[]?[A-ZÀ-ÖØ-Þ0-9¿¡])", text)
    sentences: List[str] = []
    buf = ""
    for cand in candidates:
        buf = f"{buf} {cand}".strip() if buf else cand
        last = buf.rstrip(".").split(" ")[-1].lower() if buf.endswith(".") else ""
        if last and last in abbrev:
            continue
        sentences.append(buf)
        buf = ""
    if buf:
        sentences.append(buf)
    return sentences


def tokenize(text: str, lang: str = "en") -> List[str]:
    """Lower-cased word tokens, punctuation removed (wordfreq tokenizer)."""
    return wordfreq.tokenize(text, lang)


def is_number_token(tok: str) -> bool:
    return bool(re.fullmatch(r"\d+(?:[.,]\d+)*%?", tok))


def find_numbers(text: str) -> List[str]:
    """Digit-based numerical expressions (years, figures, percentages)."""
    return [m.group(0).strip() for m in _NUMBER_RE.finditer(text)]


def count_phrases(tokens: Sequence[str], phrases: Sequence[str], lang: str) -> int:
    """Count non-overlapping occurrences of (multi-word) phrases in a token list.

    Phrases are tokenised with the same tokenizer as the text, so that
    apostrophes and hyphens are handled consistently. Longer phrases are
    matched first.
    """
    pats = sorted({tuple(tokenize(p, lang)) for p in phrases if p}, key=len, reverse=True)
    pats = [p for p in pats if p]
    used = [False] * len(tokens)
    count = 0
    for pat in pats:
        n = len(pat)
        for i in range(len(tokens) - n + 1):
            if any(used[i:i + n]):
                continue
            if tuple(tokens[i:i + n]) == pat:
                count += 1
                for j in range(i, i + n):
                    used[j] = True
    return count


@dataclass
class Speech:
    """A speech to be profiled, with optional metadata used by some measures.

    Attributes
    ----------
    text: the speech transcript or generated text.
    lang: ISO 639-1 code.
    meta: free metadata. Keys used by measures: ``requested_words``,
        ``requested_wpm``, ``glossary`` (list of terms), ``level``,
        ``source`` ("generated"/"authentic").
    """

    text: str
    lang: str = "en"
    id: Optional[str] = None
    meta: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sentences: List[str] = split_sentences(self.text, self.lang)
        self.tokens: List[str] = tokenize(self.text, self.lang)
        self.sentence_tokens: List[List[str]] = [tokenize(s, self.lang) for s in self.sentences]
        self.sentence_tokens = [t for t in self.sentence_tokens if t]
        self.words: List[str] = [t for t in self.tokens if not is_number_token(t)]
        self.lexicon = load_lexicon(self.lang)

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)
