"""Plain Markdown report of a validation run (no extra dependencies)."""
from __future__ import annotations

import math
from typing import Dict, Optional

import pandas as pd

from .registry import get


def md_table(df: pd.DataFrame, max_rows: int = 40, digits: int = 3) -> str:
    if df is None or df.empty:
        return "_no data_\n"
    df = df.head(max_rows)

    def fmt(v):
        if isinstance(v, float):
            return "" if math.isnan(v) else f"{v:.{digits}f}"
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body]) + "\n"


def _label(mid: str) -> str:
    try:
        return get(mid).label
    except KeyError:
        return mid


def build_report(ctrl: Optional[pd.DataFrame] = None, calib: Optional[Dict[str, pd.DataFrame]] = None,
                 fid: Optional[pd.DataFrame] = None, div: Optional[pd.DataFrame] = None,
                 coverage: Optional[pd.DataFrame] = None, title: str = "Practice-speech validation report") -> str:
    parts = [f"# {title}\n"]
    if coverage is not None:
        parts += ["## Measure coverage\n", md_table(coverage, max_rows=200)]
    if ctrl is not None and not ctrl.empty:
        c = ctrl.copy()
        c.insert(c.columns.get_loc("measure") + 1, "label", c["measure"].map(_label))
        c = c.drop(columns=["medians"])
        parts += ["## Layer 1 - Controllability\n",
                  "Association between requested level and each indicator (Spearman rho; Jonckheere-Terpstra trend test, Holm-adjusted).\n",
                  md_table(c.sort_values("rho", key=abs, ascending=False), max_rows=200)]
    if calib is not None:
        parts += ["## Layer 2 - Calibration against authentic speeches\n", md_table(calib.get("summary")),
                  "\nShare of generated speeches within the authentic [q10, q90] range, per feature and level:\n",
                  md_table(calib.get("envelope"), max_rows=200)]
    if fid is not None and not fid.empty:
        f = fid.copy()
        f.insert(f.columns.get_loc("measure") + 1, "label", f["measure"].map(_label))
        parts += ["## Layer 3 - Genre fidelity\n",
                  "Cliff's delta > 0: higher in generated speeches. Sorted by |delta|.\n", md_table(f, max_rows=200)]
    if div is not None and not div.empty:
        parts += ["## Diversity\n", md_table(div, max_rows=200)]
    return "\n".join(parts)
