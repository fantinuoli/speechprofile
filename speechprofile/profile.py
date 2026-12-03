"""Profiling single speeches and corpora."""
from __future__ import annotations

import json
import math
import os
from typing import Callable, Dict, Iterable, List, Optional

import pandas as pd

from . import measures as _measures  # noqa: F401  (registers the catalogue)
from .backends.annotator import AnnotatorFn, annotate
from .backends.ud import UDDocument, read_conllu
from .context import DEFAULT_CONFIG, Context, ReferenceCorpus
from .registry import Measure, all_measures
from .text import Speech

META_COLUMNS = ["id", "lang", "source", "level", "requested_level", "topic", "condition", "model",
                "requested_words", "requested_wpm"]


def profile(speech: Speech,
            ud: Optional[UDDocument] = None,
            surprisal: Optional[List[float]] = None,
            annotations: Optional[Dict[str, float]] = None,
            reference: Optional[ReferenceCorpus] = None,
            audio_words: Optional[List[dict]] = None,
            pitch_hz: Optional[List[float]] = None,
            select: Optional[Iterable[str]] = None,
            config: Optional[dict] = None) -> Dict[str, float]:
    """Compute all applicable measures for one speech.

    Measures whose requirements are not met return NaN, so that the output
    has the same columns for every speech.
    """
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config or {})
    ctx = Context(speech, ud=ud, surprisal=surprisal, annotations=annotations, reference=reference,
                  audio_words=audio_words, pitch_hz=pitch_hz, config=cfg)
    avail = ctx.available()
    wanted = set(select) if select else None
    out: Dict[str, float] = {}
    for m in all_measures():
        if wanted and m.id not in wanted:
            continue
        if not set(m.requires) <= avail:
            out[m.id] = math.nan
            continue
        val = m.fn(ctx)
        out[m.id] = math.nan if val is None else float(val)
    return out


def load_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def profile_corpus(records: List[dict],
                   parser: Optional[Callable[[str], UDDocument]] = None,
                   conllu_dir: Optional[str] = None,
                   surprisal_fn: Optional[Callable[[str], List[float]]] = None,
                   annotator: Optional[AnnotatorFn] = None,
                   reference: Optional[ReferenceCorpus] = None,
                   config: Optional[dict] = None,
                   select: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Profile a list of speech records and return a tidy DataFrame.

    Record keys: ``id``, ``text``, ``lang`` (required); ``source``
    ("generated"/"authentic"), ``level`` (authentic level),
    ``requested_level``, ``topic``, ``condition``, ``model``,
    ``requested_words``, ``requested_wpm``, ``glossary`` (list),
    ``conllu`` (path), ``audio_words`` (path to JSON list of
    {word,start,end}), ``pitch_hz`` (list) are optional.

    Parses are taken, in order of precedence, from the record's ``conllu``
    path, from ``conllu_dir/<id>.conllu``, or from ``parser``.
    """
    rows = []
    for r in records:
        meta = {k: r[k] for k in ("requested_words", "requested_wpm", "glossary", "level", "requested_level", "source")
                if r.get(k) is not None}
        sp = Speech(r["text"], r.get("lang", "en"), id=r.get("id"), meta=meta)
        ud = None
        if r.get("conllu"):
            ud = read_conllu(r["conllu"])
        elif conllu_dir and os.path.exists(os.path.join(conllu_dir, f"{r.get('id')}.conllu")):
            ud = read_conllu(os.path.join(conllu_dir, f"{r['id']}.conllu"))
        elif parser is not None:
            ud = parser(r["text"])
        audio = None
        if r.get("audio_words"):
            with open(r["audio_words"], encoding="utf-8") as fh:
                audio = json.load(fh)
        vals = profile(sp, ud=ud,
                       surprisal=surprisal_fn(r["text"]) if surprisal_fn else None,
                       annotations=annotate(r["text"], sp.lang, annotator) if annotator else None,
                       reference=reference, audio_words=audio, pitch_hz=r.get("pitch_hz"),
                       config=config, select=select)
        row = {k: r.get(k) for k in META_COLUMNS}
        row.update(vals)
        rows.append(row)
    return pd.DataFrame(rows)


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Share of speeches for which each measure could be computed."""
    cols = measure_columns(df)
    return pd.DataFrame({"measure": cols, "coverage": [float(df[c].notna().mean()) for c in cols]})


def measure_columns(df: pd.DataFrame) -> List[str]:
    ids = {m.id for m in all_measures()}
    return [c for c in df.columns if c in ids]


def catalogue_frame() -> pd.DataFrame:
    return pd.DataFrame([{k: getattr(m, k) for k in Measure.__dataclass_fields__ if k != "fn"} for m in all_measures()])
