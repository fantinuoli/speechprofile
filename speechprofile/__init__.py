"""speechprofile: mechanical evaluation of practice speeches for interpreter training.

Quick start::

    from speechprofile import Speech, profile
    values = profile(Speech(text, lang="en", meta={"requested_wpm": 120}))

See README.md for the measure catalogue and the validation workflow.
"""
from . import measures as _measures  # noqa: F401  (registers the catalogue)
from .analysis import calibration, controllability, diversity, fidelity
from .backends.ud import UDDocument, parse_conllu, read_conllu
from .context import ReferenceCorpus
from .profile import catalogue_frame, coverage, load_jsonl, profile, profile_corpus
from .registry import all_measures, catalogue_markdown
from .report import build_report
from .text import Speech, register_lexicon

__version__ = "0.1.0"

__all__ = [
    "Speech", "profile", "profile_corpus", "load_jsonl", "coverage", "catalogue_frame",
    "controllability", "calibration", "fidelity", "diversity", "build_report",
    "ReferenceCorpus", "UDDocument", "parse_conllu", "read_conllu",
    "all_measures", "catalogue_markdown", "register_lexicon",
]
