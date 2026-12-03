"""Command-line interface.

    speechprofile measures                         # print the measure catalogue
    speechprofile profile corpus.jsonl -o features.csv [--conllu-dir DIR] [--reference ref.jsonl] [--stanza]
    speechprofile analyse features.csv -o report.md   # generated + authentic rows in one file
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .analysis import calibration, controllability, diversity, fidelity
from .context import ReferenceCorpus
from .profile import coverage, load_jsonl, profile_corpus
from .registry import catalogue_markdown
from .report import build_report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="speechprofile", description="Mechanical evaluation of practice speeches for interpreter training.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("measures", help="print the measure catalogue (Markdown)")

    p = sub.add_parser("profile", help="compute measures for a JSONL corpus")
    p.add_argument("corpus")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--conllu-dir", help="directory with <id>.conllu parses")
    p.add_argument("--reference", help="JSONL of authentic speeches for formulaicity (default: authentic rows of the corpus)")
    p.add_argument("--stanza", action="store_true", help="parse with Stanza (pip install stanza; models must be downloaded)")
    p.add_argument("--surprisal-model", help="Hugging Face causal LM for surprisal (pip install transformers torch)")

    a = sub.add_parser("analyse", help="run layer 1-3 analyses on a feature table")
    a.add_argument("features")
    a.add_argument("-o", "--out", required=True)
    a.add_argument("--corpus", help="original JSONL (enables the diversity analysis)")
    a.add_argument("--by", default="lang,condition,model", help="grouping columns for controllability")

    args = ap.parse_args(argv)

    if args.cmd == "measures":
        print(catalogue_markdown())
        return 0

    if args.cmd == "profile":
        records = load_jsonl(args.corpus)
        ref_records = load_jsonl(args.reference) if args.reference else [r for r in records if r.get("source") == "authentic"]
        reference = ReferenceCorpus.from_records(ref_records) if ref_records else None
        parsers = {}  # one Stanza pipeline per language, created on first use

        def parser_for(lang):
            if not args.stanza:
                return None
            if lang not in parsers:
                from .backends.ud import stanza_parser
                parsers[lang] = stanza_parser(lang)
            return parsers[lang]

        surprisal_fn = None
        if args.surprisal_model:
            from .backends.lm import hf_surprisal
            surprisal_fn = hf_surprisal(args.surprisal_model)
        frames = []
        for r in records:  # per record so the parser can follow the record's language
            frames.append(profile_corpus([r], parser=parser_for(r.get("lang", "en")), conllu_dir=args.conllu_dir,
                                         surprisal_fn=surprisal_fn, reference=reference))
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(args.out, index=False)
        print(f"profiled {len(df)} speeches -> {args.out}", file=sys.stderr)
        return 0

    if args.cmd == "analyse":
        df = pd.read_csv(args.features)
        gen = df[df["source"] == "generated"]
        ref = df[df["source"] == "authentic"]
        by = [b for b in args.by.split(",") if b]
        ctrl = controllability(gen, by=by) if not gen.empty else None
        calib = calibration(gen, ref) if not gen.empty and not ref.empty else None
        fid = fidelity(gen, ref) if not gen.empty and not ref.empty else None
        div = diversity([r for r in load_jsonl(args.corpus) if r.get("source") == "generated"]) if args.corpus else None
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(build_report(ctrl, calib, fid, div, coverage(df)))
        print(f"report -> {args.out}", file=sys.stderr)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
