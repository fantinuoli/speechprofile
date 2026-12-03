"""The measure catalogue.

Each measure is a small, transparent function ``ctx -> float | None`` with
metadata linking it to the construct (controllability, genre authenticity,
deliverability), the validation layer it informs, and the literature that
motivates it. ``None`` means "not computable for this speech" (e.g., no
lexicon for the language, or division by zero).
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from statistics import mean, pstdev
from typing import List, Optional

import wordfreq

from .backends.ud import UDDocument, UDSentence, iter_words
from .context import Context, ngrams
from .registry import measure
from .text import count_phrases, find_numbers, is_number_token, tokenize


# ----------------------------------------------------------------- helpers
def _per(count: Optional[float], base: float, k: float = 100.0) -> Optional[float]:
    if count is None or not base:
        return None
    return k * count / base


def _lex(ctx: Context, key: str) -> Optional[list]:
    val = ctx.speech.lexicon.get(key)
    return list(val) if val else None


@lru_cache(maxsize=None)
def _pyphen(code: str):
    import pyphen
    return pyphen.Pyphen(lang=code)


def syllables(word: str, lang: str, code: Optional[str] = None) -> Optional[int]:
    """Syllable count via hyphenation patterns (approximation)."""
    if lang in ("zh", "ja"):
        return len(word)
    try:
        dic = _pyphen(code or lang)
    except (KeyError, ImportError):
        return None
    return len(dic.positions(word)) + 1


def detect_lists(sentence: str, lang: str, coords: List[str], max_item: int = 5) -> List[int]:
    """Heuristic detection of coordinated lists ("A, B and C"); returns item counts.

    Precision is limited (lead-in phrases can be counted as items); use the
    LLM-annotated measures for validated counts.
    """
    found: List[int] = []
    coords = set(coords)
    for chunk in re.split(r"[;:()–—]", sentence):
        segs = [tokenize(s, lang) for s in chunk.split(",")]
        for i in range(1, len(segs)):
            seg = segs[i]
            ci = next((k for k, t in enumerate(seg) if t in coords), None)
            if ci is None:
                continue
            left, right = seg[:ci], seg[ci + 1:]
            # the last item may be followed by the predicate ("..., food and energy must ..."),
            # so only its presence is required
            if not right or len(left) > max_item:
                continue
            items = (1 if left else 0) + 1
            prior = 0
            j = i - 1
            while j >= 0:
                n = len(segs[j])
                limit = 3 * max_item if j == 0 else max_item
                if 1 <= n <= limit:
                    prior += 1
                    j -= 1
                else:
                    break
            k = prior + items
            if k >= 3:
                found.append(k)
                break
    return found


def _speech_rate_inputs(ctx: Context):
    wpm = ctx.meta.get("requested_wpm")
    return float(wpm) if wpm else None


# ======================================================== ADHERENCE & DELIVERY (text)
@measure(id="ADH.WORDS", label="Length", construct="controllability", dimension="delivery", layer=1,
         unit="words", description="Number of word tokens (numbers included).",
         theory="Speech length as level descriptor (EC DG SCIC, n.d.)", direction="longer = more demanding")
def m_words(ctx: Context):
    return float(ctx.speech.n_tokens)


@measure(id="ADH.LENGTH_DEV", label="Length deviation", construct="controllability", dimension="delivery",
         layer=1, unit="proportion", requires=("meta",),
         description="(actual - requested words) / requested words.",
         theory="Specification fidelity (Section 7)", direction="0 = exact")
def m_length_dev(ctx: Context):
    req = ctx.meta.get("requested_words")
    if not req:
        return None
    return (ctx.speech.n_tokens - float(req)) / float(req)


@measure(id="ADH.GLOSSARY", label="Glossary coverage", construct="controllability", dimension="content",
         layer=1, unit="proportion", requires=("meta",),
         description="Share of requested glossary terms that occur in the speech (token match).",
         theory="Preparation-based practice (Setton & Dawrant 2016)", direction="1 = all terms used")
def m_glossary(ctx: Context):
    terms = ctx.meta.get("glossary")
    if not terms:
        return None
    hits = sum(1 for t in terms if count_phrases(ctx.speech.tokens, [t], ctx.speech.lang) > 0)
    return hits / len(terms)


@measure(id="DEL.DURATION", label="Duration at requested rate", construct="controllability", dimension="delivery",
         layer=1, unit="minutes", requires=("meta",),
         description="Word count divided by the requested delivery rate (wpm).",
         theory="Length and rate descriptors (EC DG SCIC, n.d.)")
def m_duration(ctx: Context):
    wpm = _speech_rate_inputs(ctx)
    return ctx.speech.n_tokens / wpm if wpm else None


@measure(id="DEL.SYLL_PER_WORD", label="Syllables per word", construct="controllability", dimension="delivery",
         layer=1, unit="syllables/word",
         description="Mean syllables per word (hyphenation-based); converts word rate into articulatory rate.",
         theory="Delivery rate (Gerver 1969; Pio 2003)")
def m_syll_per_word(ctx: Context):
    code = ctx.speech.lexicon.get("pyphen")
    counts = [syllables(w, ctx.speech.lang, code) for w in ctx.speech.words]
    counts = [c for c in counts if c is not None]
    return mean(counts) if counts else None


@measure(id="DEL.SYLL_RATE", label="Syllable rate at requested speed", construct="controllability",
         dimension="delivery", layer=1, unit="syllables/s", requires=("meta",),
         description="Requested wpm x syllables per word / 60.",
         theory="Delivery rate (Gerver 1969; Pio 2003; Seeber 2017)", direction="higher = faster")
def m_syll_rate(ctx: Context):
    wpm = _speech_rate_inputs(ctx)
    spw = m_syll_per_word(ctx)
    return wpm * spw / 60.0 if wpm and spw else None


@measure(id="DEL.INFO_RATE", label="Information rate", construct="controllability", dimension="informational",
         layer=1, unit="bits/s", requires=("lm", "meta"),
         description="Mean surprisal per word x requested words per second.",
         theory="Input load as information per unit time (Gile 2009; Plevoets & Defrancq 2016)",
         direction="higher = more demanding")
def m_info_rate(ctx: Context):
    wpm = _speech_rate_inputs(ctx)
    s = m_surprisal(ctx)
    return s * wpm / 60.0 if wpm and s is not None else None


# ======================================================== LEXICAL
@measure(id="LEX.MATTR", label="Lexical diversity (MATTR)", construct="controllability", dimension="lexical",
         layer=1, unit="ratio",
         description="Moving-average type-token ratio over a sliding window (default 50 tokens); plain TTR if shorter.",
         theory="Covington & McFall 2010", direction="higher = more varied vocabulary")
def m_mattr(ctx: Context):
    toks = ctx.speech.words
    w = int(ctx.config["mattr_window"])
    if not toks:
        return None
    if len(toks) <= w:
        return len(set(toks)) / len(toks)
    from collections import Counter
    c = Counter(toks[:w])
    ttrs = [len(c) / w]
    for i in range(w, len(toks)):
        out = toks[i - w]
        c[out] -= 1
        if c[out] == 0:
            del c[out]
        c[toks[i]] += 1
        ttrs.append(len(c) / w)
    return mean(ttrs)


def _zipfs(ctx: Context) -> List[float]:
    return [wordfreq.zipf_frequency(t, ctx.speech.lang) for t in ctx.speech.words]


@measure(id="LEX.ZIPF_MEAN", label="Mean word frequency", construct="controllability", dimension="lexical",
         layer=1, unit="Zipf",
         description="Mean Zipf frequency of word tokens (wordfreq); numbers excluded.",
         theory="Lexical load (Plevoets & Defrancq 2016, 2018)", direction="lower = rarer vocabulary")
def m_zipf_mean(ctx: Context):
    z = _zipfs(ctx)
    return mean(z) if z else None


@measure(id="LEX.RARE_SHARE", label="Rare-word share", construct="controllability", dimension="lexical",
         layer=1, unit="proportion",
         description="Share of word tokens with Zipf < 4 (fewer than 10 per million words).",
         theory="Lexical load; vocabulary difficulty descriptor (EC DG SCIC, n.d.)", direction="higher = harder")
def m_rare(ctx: Context):
    z = _zipfs(ctx)
    return sum(v < ctx.config["zipf_rare"] for v in z) / len(z) if z else None


@measure(id="LEX.VERY_RARE_SHARE", label="Very-rare-word share", construct="controllability", dimension="lexical",
         layer=1, unit="proportion",
         description="Share of word tokens with Zipf < 3 (fewer than 1 per million); proxy for terminology.",
         theory="Specialisation descriptor (EC DG SCIC, n.d.)", direction="higher = more specialised")
def m_very_rare(ctx: Context):
    z = _zipfs(ctx)
    return sum(v < ctx.config["zipf_very_rare"] for v in z) / len(z) if z else None


CONTENT_UPOS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}


@measure(id="LEX.DENSITY", label="Lexical density", construct="controllability", dimension="lexical",
         layer=1, unit="proportion", requires=("ud",),
         description="Content words (NOUN, PROPN, VERB, ADJ, ADV) / all non-punctuation tokens.",
         theory="Plevoets & Defrancq 2016, 2018", direction="higher = denser")
def m_lex_density(ctx: Context):
    words = list(iter_words(ctx.ud))
    return sum(t.upos in CONTENT_UPOS for t in words) / len(words) if words else None


@measure(id="LEX.NOMINALISATION", label="Nominalisation rate", construct="genre authenticity", dimension="lexical",
         layer=3, unit="per 100 words", requires=("ud",),
         description="Nouns whose lemma ends in a language-specific nominal suffix, per 100 words.",
         theory="LLM nominal style (Reinhart et al. 2025); informational density",
         direction="higher = more nominal/written style")
def m_nominalisation(ctx: Context):
    suf = _lex(ctx, "nominal_suffixes")
    if not suf:
        return None
    words = list(iter_words(ctx.ud))
    n = sum(1 for t in words if t.upos == "NOUN" and any(t.lemma.lower().endswith(s) for s in suf)
            and len(t.lemma) > max(len(s) for s in suf) + 1)
    return _per(n, len(words))


@measure(id="LEX.NOUN_VERB", label="Noun/verb ratio", construct="genre authenticity", dimension="lexical",
         layer=3, unit="ratio", requires=("ud",),
         description="NOUN+PROPN tokens / VERB tokens.",
         theory="Nominal vs verbal style; orality (Déjean Le Féal 1982; Reinhart et al. 2025)",
         direction="higher = more nominal")
def m_noun_verb(ctx: Context):
    words = list(iter_words(ctx.ud))
    v = sum(t.upos == "VERB" for t in words)
    n = sum(t.upos in ("NOUN", "PROPN") for t in words)
    return n / v if v else None


# ======================================================== SYNTACTIC
@measure(id="SYN.SENT_LEN", label="Mean sentence length", construct="controllability", dimension="syntactic",
         layer=1, unit="words",
         description="Mean number of word tokens per sentence.",
         theory="Liu & Chiu 2009", direction="higher = more demanding")
def m_sent_len(ctx: Context):
    lens = [len(s) for s in ctx.speech.sentence_tokens]
    return mean(lens) if lens else None


def _sent_dd(s: UDSentence):
    pairs = [(t.id, t.head) for t in s.tokens if t.head != 0 and t.upos not in ("PUNCT", "SYM")]
    return [abs(a - b) for a, b in pairs]


@measure(id="SYN.MDD", label="Mean dependency distance", construct="controllability", dimension="syntactic",
         layer=1, unit="words", requires=("ud",),
         description="Mean linear distance between dependents and heads (root and punctuation excluded).",
         theory="Gibson 1998; Liu 2008; Liang et al. 2017", direction="higher = more working-memory load")
def m_mdd(ctx: Context):
    d = [x for s in ctx.ud.sentences for x in _sent_dd(s)]
    return mean(d) if d else None


@measure(id="SYN.NDD", label="Normalised dependency distance", construct="controllability", dimension="syntactic",
         layer=1, unit="index", requires=("ud",),
         description="|ln(MDD / sqrt(root position x sentence length))| per sentence, averaged; less length-sensitive than MDD.",
         theory="Lei & Jockers 2020", direction="higher = more complex")
def m_ndd(ctx: Context):
    vals = []
    for s in ctx.ud.sentences:
        words = [t for t in s.tokens if t.upos not in ("PUNCT", "SYM")]
        d = _sent_dd(s)
        root = next((t.id for t in s.tokens if t.head == 0), None)
        if len(words) < 2 or not d or root is None:
            continue
        mdd = mean(d)
        vals.append(abs(math.log(mdd / math.sqrt(root * len(words)))))
    return mean(vals) if vals else None


def _depths(s: UDSentence) -> List[int]:
    heads = {t.id: t.head for t in s.tokens}
    out = []
    for t in s.tokens:
        d, h, guard = 1, t.head, 0
        while h != 0 and guard < 200:
            d += 1
            h = heads.get(h, 0)
            guard += 1
        out.append(d)
    return out


@measure(id="SYN.TREE_DEPTH", label="Mean maximal tree depth", construct="controllability", dimension="syntactic",
         layer=1, unit="levels", requires=("ud",),
         description="Maximal depth of the dependency tree per sentence, averaged.",
         theory="Embedding depth and syntactic load (Seeber 2011)", direction="higher = more embedded")
def m_tree_depth(ctx: Context):
    v = [max(_depths(s)) for s in ctx.ud.sentences if s.tokens]
    return mean(v) if v else None


CLAUSAL = {"ccomp", "xcomp", "advcl", "acl", "csubj", "parataxis"}
SUBORD = {"ccomp", "advcl", "acl", "csubj"}


def _clauses(s: UDSentence):
    by_id = {t.id: t for t in s.tokens}
    total, sub, heads = 1, 0, []
    for t in s.tokens:
        base = t.deprel.split(":")[0]
        if base in CLAUSAL:
            total += 1
        elif base == "conj" and t.upos in ("VERB", "AUX") and by_id.get(t.head) and by_id[t.head].upos in ("VERB", "AUX"):
            total += 1
        if base in SUBORD:
            sub += 1
            heads.append(t)
    return total, sub, heads


@measure(id="SYN.CLAUSES", label="Clauses per sentence", construct="controllability", dimension="syntactic",
         layer=1, unit="clauses", requires=("ud",),
         description="1 + clausal dependents (ccomp, xcomp, advcl, acl, csubj, parataxis, verbal conj) per sentence.",
         theory="Syntactic complexity (Liu, Cheung & Liu 2023)", direction="higher = more complex")
def m_clauses(ctx: Context):
    v = [_clauses(s)[0] for s in ctx.ud.sentences]
    return mean(v) if v else None


@measure(id="SYN.SUBORDINATION", label="Subordination ratio", construct="controllability", dimension="syntactic",
         layer=1, unit="proportion", requires=("ud",),
         description="Subordinate clauses (ccomp, advcl, acl, csubj) / all clauses.",
         theory="Syntactic complexity; structure descriptor (EC DG SCIC, n.d.)", direction="higher = more hypotactic")
def m_subord(ctx: Context):
    tot = sub = 0
    for s in ctx.ud.sentences:
        a, b, _ = _clauses(s)
        tot += a
        sub += b
    return sub / tot if tot else None


@measure(id="SYN.VERB_FINAL", label="Verb-final subordinate clauses", construct="controllability",
         dimension="syntactic", layer=1, unit="proportion", requires=("ud",),
         description="Share of verbal subordinate clauses whose verb (or its auxiliary) closes the clause; relevant for German and Dutch sources.",
         theory="Structural asymmetry and load peaks (Seeber 2011; Seeber & Kerzel 2012)",
         direction="higher = more delayed verbs")
def m_verb_final(ctx: Context):
    n = vf = 0
    for s in ctx.ud.sentences:
        _, _, heads = _clauses(s)
        for h in heads:
            if h.upos not in ("VERB", "AUX"):
                continue
            sub_ids = _subtree(s, h.id)
            content = [t for t in s.tokens if t.id in sub_ids and t.upos not in ("PUNCT", "SYM")]
            if not content:
                continue
            last = max(content, key=lambda t: t.id)
            n += 1
            if last.id == h.id or (last.head == h.id and last.upos in ("AUX", "VERB")):
                vf += 1
    return vf / n if n else None


def _subtree(s: UDSentence, root: int) -> set:
    ids, frontier = {root}, [root]
    while frontier:
        cur = frontier.pop()
        for t in s.tokens:
            if t.head == cur and t.id not in ids:
                ids.add(t.id)
                frontier.append(t.id)
    return ids


# ======================================================== INFORMATIONAL
@measure(id="INF.NUMBERS", label="Numbers", construct="controllability", dimension="informational",
         layer=1, unit="per 100 words",
         description="Digit expressions plus spelled-out number words, per 100 words.",
         theory="Problem triggers (Gile 2009); factual density descriptor (EC DG SCIC, n.d.)",
         direction="higher = more demanding")
def m_numbers(ctx: Context):
    n = len(find_numbers(ctx.speech.text))
    nw = _lex(ctx, "number_words")
    if nw:
        n += count_phrases(ctx.speech.words, nw, ctx.speech.lang)
    return _per(n, ctx.speech.n_tokens)


@measure(id="INF.NAMES", label="Proper names", construct="controllability", dimension="informational",
         layer=1, unit="per 100 words", requires=("ud",),
         description="Named entities (if the parser provides NER) or runs of PROPN tokens, per 100 words.",
         theory="Problem triggers (Gile 2009)", direction="higher = more demanding")
def m_names(ctx: Context):
    words = list(iter_words(ctx.ud))
    if ctx.ud.entities is not None:
        n = len(ctx.ud.entities)
    else:
        n = 0
        for s in ctx.ud.sentences:
            prev = False
            for t in s.tokens:
                cur = t.upos == "PROPN"
                if cur and not prev:
                    n += 1
                prev = cur
    return _per(n, len(words))


@measure(id="INF.IDEA_DENSITY", label="Idea density", construct="controllability", dimension="informational",
         layer=1, unit="propositions/word", requires=("ud",),
         description="(VERB + ADJ + ADV + ADP + CCONJ + SCONJ) / words, a POS-based approximation of propositional density.",
         theory="Brown et al. 2008; information density (Liu & Chiu 2009)", direction="higher = denser")
def m_idea_density(ctx: Context):
    words = list(iter_words(ctx.ud))
    props = sum(t.upos in ("VERB", "ADJ", "ADV", "ADP", "CCONJ", "SCONJ") for t in words)
    return props / len(words) if words else None


@measure(id="INF.SURPRISAL", label="Mean surprisal", construct="controllability", dimension="informational",
         layer=1, unit="bits/word", requires=("lm",),
         description="Mean per-word surprisal under an existing language model (predictability of the text).",
         theory="Anticipation (Chernov 2004); information density", direction="higher = less predictable")
def m_surprisal(ctx: Context):
    s = [x for x in (ctx.surprisal or []) if x is not None and not math.isnan(x)]
    return mean(s) if s else None


# ======================================================== RHETORICAL
@measure(id="RHE.QUESTIONS", label="Questions", construct="genre authenticity", dimension="rhetorical",
         layer=3, unit="per 100 sentences",
         description="Sentences ending in a question mark; in monologic speeches nearly all are rhetorical.",
         theory="Rhetorical questions as structural signals (Section 3.3)", direction="higher = more oral/rhetorical")
def m_questions(ctx: Context):
    sents = ctx.speech.sentences
    q = sum(1 for s in sents if s.rstrip().endswith(("?", "？")) or s.lstrip().startswith("¿"))
    return _per(q, len(sents))


@measure(id="RHE.DISCOURSE_MARKERS", label="Discourse markers", construct="genre authenticity",
         dimension="rhetorical", layer=3, unit="per 100 words",
         description="Structuring and connective markers from a language lexicon, per 100 words.",
         theory="Signposting supports segmentation and anticipation (Chernov 2004)",
         direction="higher = more explicit structure")
def m_dm(ctx: Context):
    lex = _lex(ctx, "discourse_markers")
    return _per(count_phrases(ctx.speech.tokens, lex, ctx.speech.lang), ctx.speech.n_tokens) if lex else None


@measure(id="RHE.CONTRAST", label="Contrast markers", construct="controllability", dimension="rhetorical",
         layer=1, unit="per 100 words",
         description="Contrastive connectives (but, however, whereas ...) per 100 words.",
         theory="Contrastive pairs (Atkinson 1984); changes of direction descriptor (EC DG SCIC, n.d.)")
def m_contrast(ctx: Context):
    lex = _lex(ctx, "contrast_markers")
    return _per(count_phrases(ctx.speech.tokens, lex, ctx.speech.lang), ctx.speech.n_tokens) if lex else None


@measure(id="RHE.ORDINAL_OPENERS", label="Ordinal openers", construct="controllability", dimension="rhetorical",
         layer=1, unit="per 100 sentences",
         description="Sentences opening with an ordinal marker (firstly, secondly, finally ...).",
         theory="Enumeration as problem trigger and structure signal (Gile 2009; Chernov 2004)")
def m_ordinal(ctx: Context):
    lex = _lex(ctx, "ordinal_markers")
    if not lex:
        return None
    pats = [tuple(tokenize(p, ctx.speech.lang)) for p in lex]
    n = 0
    for sent in ctx.speech.sentences:
        # an ordinal marker opening the sentence or one of its comma/colon-delimited segments
        segs = [tokenize(seg, ctx.speech.lang) for seg in re.split(r"[,;:]", sent)]
        if any(tuple(toks[i:i + len(p)]) == p for toks in segs for p in pats for i in range(0, 2)):
            n += 1
    return _per(n, len(ctx.speech.sentences))


def _lists(ctx: Context) -> Optional[List[int]]:
    coords = _lex(ctx, "coordinators")
    if not coords:
        return None
    out: List[int] = []
    for s in ctx.speech.sentences:
        out += detect_lists(s, ctx.speech.lang, coords, int(ctx.config["list_max_item_tokens"]))
    return out


@measure(id="RHE.TRIADS", label="Three-part lists (heuristic)", construct="genre authenticity",
         dimension="rhetorical", layer=3, unit="per 100 sentences",
         description="Coordinated lists of exactly three short items ('A, B and C'); pattern-based.",
         theory="Atkinson 1984; redundancy and anticipation (Chernov 2004)")
def m_triads(ctx: Context):
    l = _lists(ctx)
    return None if l is None else _per(sum(k == 3 for k in l), len(ctx.speech.sentences))


@measure(id="RHE.LONG_LISTS", label="Enumerations of 4+ items (heuristic)", construct="controllability",
         dimension="rhetorical", layer=1, unit="per 100 sentences",
         description="Coordinated lists of four or more short items; pattern-based.",
         theory="Enumerations as problem triggers (Gile 2009); descriptor (EC DG SCIC, n.d.)",
         direction="higher = more memory load")
def m_long_lists(ctx: Context):
    l = _lists(ctx)
    return None if l is None else _per(sum(k >= 4 for k in l), len(ctx.speech.sentences))


_LLM_META = {
    "enumerations": ("controllability", "Enumerations (LLM)", "Gile 2009"),
    "three_part_lists": ("genre authenticity", "Three-part lists (LLM)", "Atkinson 1984"),
    "contrastive_pairs": ("genre authenticity", "Contrastive pairs (LLM)", "Atkinson 1984"),
    "rhetorical_questions": ("genre authenticity", "Rhetorical questions (LLM)", "Section 3.3"),
    "irony": ("controllability", "Irony (LLM)", "Implicit content descriptor (EC DG SCIC, n.d.)"),
    "quotations": ("controllability", "Quotations (LLM)", "Quotation descriptor (EC DG SCIC, n.d.)"),
}


def _make_llm_measure(cat: str, construct: str, label: str, theory: str) -> None:
    @measure(id=f"RHE.LLM_{cat.upper()}", label=label, construct=construct, dimension="rhetorical/pragmatic",
             layer=1 if construct == "controllability" else 3, unit="per 1000 words", requires=("llm",),
             description=f"LLM-annotated count of '{cat}' per 1000 words; validate against human annotation.",
             theory=theory)
    def _fn(ctx: Context, _cat=cat):
        v = (ctx.annotations or {}).get(_cat)
        return None if v is None or math.isnan(v) else _per(v, ctx.speech.n_tokens, 1000)


for _c, (_k, _l, _t) in _LLM_META.items():
    _make_llm_measure(_c, _k, _l, _t)


# ======================================================== ORALITY
@measure(id="ORA.PRON_1P", label="First-person pronouns", construct="genre authenticity", dimension="orality",
         layer=3, unit="per 100 words",
         description="First-person singular and plural pronouns and possessives, per 100 words.",
         theory="Speaker involvement; impromptu vs written style (Déjean Le Féal 1982)")
def m_pron1(ctx: Context):
    lex = _lex(ctx, "pronouns_1p")
    return _per(count_phrases(ctx.speech.tokens, lex, ctx.speech.lang), ctx.speech.n_tokens) if lex else None


@measure(id="ORA.FIRST_PERSON_VERBS", label="First-person finite verbs", construct="genre authenticity",
         dimension="orality", layer=3, unit="proportion", requires=("ud",),
         description="Share of finite verbs/auxiliaries marked Person=1; complements ORA.PRON_1P in pro-drop languages (es, it, pl, pt ...).",
         theory="Speaker involvement (Déjean Le Féal 1982)")
def m_first_person_verbs(ctx: Context):
    fin = [t for t in iter_words(ctx.ud) if t.upos in ("VERB", "AUX") and "VerbForm=Fin" in (t.feats or "")]
    return sum("Person=1" in t.feats for t in fin) / len(fin) if fin else None


@measure(id="ORA.PRON_2P", label="Second-person pronouns", construct="genre authenticity", dimension="orality",
         layer=3, unit="per 100 words",
         description="Second-person pronouns and possessives, per 100 words (ambiguous formal forms excluded).",
         theory="Audience orientation of speeches (Atkinson 1984)")
def m_pron2(ctx: Context):
    lex = _lex(ctx, "pronouns_2p")
    return _per(count_phrases(ctx.speech.tokens, lex, ctx.speech.lang), ctx.speech.n_tokens) if lex else None


@measure(id="ORA.DIRECT_ADDRESS", label="Direct address", construct="genre authenticity", dimension="orality",
         layer=3, unit="per 1000 words",
         description="Forms of address ('ladies and gentlemen', 'Mr President' ...), per 1000 words.",
         theory="Conference-speech genre conventions (Setton & Dawrant 2016)")
def m_address(ctx: Context):
    lex = _lex(ctx, "direct_address")
    return _per(count_phrases(ctx.speech.tokens, lex, ctx.speech.lang), ctx.speech.n_tokens, 1000) if lex else None


@measure(id="ORA.SENT_LEN_CV", label="Sentence-length variability", construct="genre authenticity",
         dimension="orality", layer=3, unit="CV",
         description="Coefficient of variation of sentence length; spoken discourse alternates short and long units.",
         theory="Oral vs written texture (Déjean Le Féal 1982)")
def m_cv(ctx: Context):
    lens = [len(s) for s in ctx.speech.sentence_tokens]
    if len(lens) < 2 or not mean(lens):
        return None
    return pstdev(lens) / mean(lens)


@measure(id="ORA.FORMULAICITY", label="Formulaicity", construct="genre authenticity", dimension="orality",
         layer=3, unit="proportion", requires=("ref",),
         description="Share of the speech's word trigrams that recur (>= 2 times) in a reference corpus of authentic speeches (leave-one-out).",
         theory="Plevoets & Defrancq 2018", direction="higher = more conventional phrasing")
def m_formulaicity(ctx: Context):
    n = int(ctx.config["ngram_n"])
    ref = ctx.reference.counts_excluding(ctx.speech.lang, ctx.speech.id)
    if not ref:
        return None
    grams = [g for toks in ctx.speech.sentence_tokens for g in ngrams(toks, n)]
    if not grams:
        return None
    return sum(ref.get(g, 0) >= ctx.config["ref_min_count"] for g in grams) / len(grams)


# ======================================================== AUDIO (deliverability, layer 4)
def _audio(ctx: Context):
    w = sorted(ctx.audio_words, key=lambda x: x["start"])
    thr = ctx.config["pause_threshold"]
    gaps = [b["start"] - a["end"] for a, b in zip(w, w[1:])]
    pauses = [g for g in gaps if g >= thr]
    total = w[-1]["end"] - w[0]["start"]
    return w, pauses, total


@measure(id="AUD.WPM", label="Realised speech rate", construct="deliverability", dimension="delivery",
         layer=4, unit="words/min", requires=("audio",),
         description="Words per minute over the whole recording (pauses included), from word timestamps.",
         theory="Gerver 1969; Seeber 2017")
def m_wpm(ctx: Context):
    w, _, total = _audio(ctx)
    return 60.0 * len(w) / total if total > 0 else None


@measure(id="AUD.RATE_DEV", label="Rate deviation", construct="deliverability", dimension="delivery",
         layer=4, unit="proportion", requires=("audio", "meta"),
         description="(realised - requested wpm) / requested wpm.",
         theory="Specification fidelity of delivery (Section 7)", direction="0 = exact")
def m_rate_dev(ctx: Context):
    req = _speech_rate_inputs(ctx)
    r = m_wpm(ctx)
    return (r - req) / req if req and r else None


@measure(id="AUD.ARTIC_RATE", label="Articulation rate", construct="deliverability", dimension="delivery",
         layer=4, unit="words/min", requires=("audio",),
         description="Words per minute of speaking time, excluding silent pauses >= threshold.",
         theory="Rate and prosody (Ahrens 2005)")
def m_artic(ctx: Context):
    w, pauses, total = _audio(ctx)
    t = total - sum(pauses)
    return 60.0 * len(w) / t if t > 0 else None


@measure(id="AUD.PAUSE_RATE", label="Pause rate", construct="deliverability", dimension="delivery",
         layer=4, unit="pauses/min", requires=("audio",),
         description="Silent pauses >= threshold (default 250 ms) per minute.",
         theory="Pauses as segmentation cues (Ahrens 2005; Déjean Le Féal 1982)")
def m_pause_rate(ctx: Context):
    _, pauses, total = _audio(ctx)
    return 60.0 * len(pauses) / total if total > 0 else None


@measure(id="AUD.PAUSE_MEAN", label="Mean pause duration", construct="deliverability", dimension="delivery",
         layer=4, unit="s", requires=("audio",),
         description="Mean duration of silent pauses >= threshold.",
         theory="Ahrens 2005")
def m_pause_mean(ctx: Context):
    _, pauses, _ = _audio(ctx)
    return mean(pauses) if pauses else None


@measure(id="AUD.F0_SD", label="Pitch variability", construct="deliverability", dimension="delivery",
         layer=4, unit="semitones", requires=("audio",),
         description="Standard deviation of F0 in semitones re. the speaker median (requires pitch samples).",
         theory="Prosody and information structure (Ahrens 2005)", direction="low = monotonous")
def m_f0(ctx: Context):
    f = [x for x in (ctx.pitch_hz or []) if x and x > 0]
    if len(f) < 2:
        return None
    f_sorted = sorted(f)
    med = f_sorted[len(f) // 2]
    st = [12 * math.log2(x / med) for x in f]
    return pstdev(st)


def pitch_from_wav(path: str) -> List[float]:
    """Extract voiced F0 samples (Hz) with Praat via parselmouth (optional dependency)."""
    import parselmouth  # noqa: WPS433
    pitch = parselmouth.Sound(path).to_pitch()
    return [float(v) for v in pitch.selected_array["frequency"] if v > 0]
