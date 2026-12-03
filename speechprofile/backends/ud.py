"""Universal Dependencies representation and parser adapters.

Syntactic and part-of-speech measures operate on a minimal UD structure so
that any parser can be used: Stanza, spaCy, UDPipe, or pre-computed CoNLL-U
files. Using UD keeps measures comparable across languages.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional


@dataclass
class UDToken:
    id: int            # 1-based position in sentence
    form: str
    lemma: str
    upos: str
    head: int          # 0 = root
    deprel: str
    feats: str = "_"


@dataclass
class UDSentence:
    tokens: List[UDToken]

    def children(self, idx: int) -> List[UDToken]:
        return [t for t in self.tokens if t.head == idx]


@dataclass
class UDDocument:
    sentences: List[UDSentence]
    entities: Optional[List[str]] = None   # named-entity spans, if the parser provides them


def parse_conllu(text: str) -> UDDocument:
    """Parse CoNLL-U text. Multi-word token ranges and empty nodes are skipped."""
    sentences: List[UDSentence] = []
    cur: List[UDToken] = []
    for line in text.splitlines():
        line = line.rstrip("\n")
        if not line.strip():
            if cur:
                sentences.append(UDSentence(cur))
                cur = []
            continue
        if line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 8 or "-" in cols[0] or "." in cols[0]:
            continue
        cur.append(UDToken(id=int(cols[0]), form=cols[1], lemma=cols[2], upos=cols[3],
                           head=int(cols[6]) if cols[6] != "_" else 0, deprel=cols[7], feats=cols[5]))
    if cur:
        sentences.append(UDSentence(cur))
    return UDDocument(sentences)


def read_conllu(path: str) -> UDDocument:
    with open(path, encoding="utf-8") as fh:
        return parse_conllu(fh.read())


def stanza_parser(lang: str, **kwargs) -> Callable[[str], UDDocument]:
    """Return a callable text -> UDDocument backed by Stanza (lazy import).

    Requires ``pip install stanza`` and the language model
    (``stanza.download(lang)``).
    """
    import stanza  # noqa: WPS433 (optional dependency)

    nlp = stanza.Pipeline(lang, processors="tokenize,mwt,pos,lemma,depparse,ner", verbose=False, **kwargs)

    def _parse(text: str) -> UDDocument:
        doc = nlp(text)
        sents = []
        for s in doc.sentences:
            toks = [UDToken(id=int(w.id), form=w.text, lemma=w.lemma or w.text, upos=w.upos,
                            head=int(w.head), deprel=w.deprel, feats=w.feats or "_") for w in s.words]
            sents.append(UDSentence(toks))
        ents = [e.text for e in getattr(doc, "ents", [])]
        return UDDocument(sents, entities=ents)

    return _parse


def spacy_parser(model: str) -> Callable[[str], UDDocument]:
    """Return a callable text -> UDDocument backed by a spaCy pipeline (lazy import).

    spaCy's dependency labels are UD-like for many but not all models; check
    the model documentation before comparing across languages.
    """
    import spacy  # noqa: WPS433 (optional dependency)

    nlp = spacy.load(model)

    def _parse(text: str) -> UDDocument:
        doc = nlp(text)
        sents = []
        for s in doc.sents:
            start = s.start
            toks = []
            for t in s:
                head = 0 if t.head.i == t.i else t.head.i - start + 1
                toks.append(UDToken(id=t.i - start + 1, form=t.text, lemma=t.lemma_, upos=t.pos_,
                                    head=head, deprel=t.dep_.lower() if t.dep_ != "ROOT" else "root"))
            sents.append(UDSentence(toks))
        return UDDocument(sents, entities=[e.text for e in doc.ents])

    return _parse


def to_conllu(doc: UDDocument) -> str:
    """Serialise a UDDocument (for caching parses alongside a corpus)."""
    out: List[str] = []
    for s in doc.sentences:
        for t in s.tokens:
            out.append("\t".join([str(t.id), t.form, t.lemma, t.upos, "_", t.feats or "_",
                                  str(t.head), t.deprel, "_", "_"]))
        out.append("")
    return "\n".join(out) + "\n"


def iter_words(doc: UDDocument, skip_punct: bool = True) -> Iterable[UDToken]:
    for s in doc.sentences:
        for t in s.tokens:
            if skip_punct and t.upos in ("PUNCT", "SYM"):
                continue
            yield t
