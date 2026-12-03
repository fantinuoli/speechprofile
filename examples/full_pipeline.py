"""Full pipeline with the optional back-ends (parser, language model, LLM annotator).

Install extras first:  pip install "speechprofile[parse,lm]"
and download parser models, e.g.  python -c "import stanza; stanza.download('en')"

All back-ends are pluggable callables, so any parser, model or LLM provider can be used.
"""
from speechprofile import (ReferenceCorpus, build_report, calibration, controllability, coverage,
                           diversity, fidelity, load_jsonl, profile_corpus)
from speechprofile.backends.lm import hf_surprisal
from speechprofile.backends.ud import stanza_parser

records = load_jsonl("my_corpus.jsonl")          # generated + authentic speeches, one JSON object per line
authentic = [r for r in records if r["source"] == "authentic"]
reference = ReferenceCorpus.from_records(authentic)   # for formulaicity (leave-one-out)


def my_llm(prompt: str) -> str:
    """Call any LLM here and return its text response (the prompt asks for JSON counts).

    Use a model different from the generator, and validate its annotations against two
    human annotators on a sample with speechprofile.backends.annotator.agreement().
    """
    raise NotImplementedError


parsers = {}
frames = []
for lang in sorted({r["lang"] for r in records}):
    parsers[lang] = stanza_parser(lang)
    subset = [r for r in records if r["lang"] == lang]
    frames.append(profile_corpus(subset, parser=parsers[lang],
                                 surprisal_fn=hf_surprisal("Qwen/Qwen2.5-0.5B"),   # any causal LM
                                 annotator=None,          # set to my_llm once validated
                                 reference=reference))

import pandas as pd  # noqa: E402

df = pd.concat(frames, ignore_index=True)
df.to_csv("features.csv", index=False)
gen, ref = df[df.source == "generated"], df[df.source == "authentic"]
report = build_report(controllability(gen), calibration(gen, ref), fidelity(gen, ref),
                      diversity([r for r in records if r["source"] == "generated"]), coverage(df))
open("report.md", "w", encoding="utf-8").write(report)
