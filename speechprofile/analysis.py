"""Analyses for validation layers 1-3, without training any model.

* controllability(): do indicators move monotonically with the requested level?  (Layer 1)
* calibration():     do generated speeches fall within the range of authentic
                     speeches of the requested level?                            (Layer 2)
* fidelity():        where do generated and authentic speeches differ?          (Layer 3)
* diversity():       are generated speeches varied or template-like?
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .context import ngrams
from .profile import measure_columns
from .text import tokenize


# ------------------------------------------------------------------ statistics
def holm(pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (NaNs are kept)."""
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    idx = [i for i in np.argsort(p) if not np.isnan(p[i])]
    m = len(idx)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Cliff's delta: P(x > y) - P(x < y). |d| < .147 negligible, < .33 small, < .474 medium."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return math.nan
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def jonckheere(groups: Sequence[Sequence[float]]) -> Dict[str, float]:
    """Jonckheere-Terpstra test for ordered alternatives (normal approximation, no tie correction)."""
    groups = [np.asarray(g, float) for g in groups if len(g)]
    if len(groups) < 2:
        return {"jt_z": math.nan, "jt_p": math.nan}
    s = 0.0
    for i, j in itertools.combinations(range(len(groups)), 2):
        d = groups[j][:, None] - groups[i][None, :]
        s += np.sum(d > 0) - np.sum(d < 0)
    n = np.array([len(g) for g in groups])
    N = n.sum()
    var = (N ** 2 * (2 * N + 3) - np.sum(n ** 2 * (2 * n + 3))) / 18.0
    z = s / math.sqrt(var) if var > 0 else math.nan
    p = 2 * (1 - stats.norm.cdf(abs(z))) if not math.isnan(z) else math.nan
    return {"jt_z": float(z), "jt_p": float(p)}


def quadratic_weighted_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) != len(b):
        raise ValueError("rating sequences must have the same length")
    cats = np.union1d(a, b)
    k = len(cats)
    if k < 2:
        return math.nan
    pos = {c: i for i, c in enumerate(cats)}
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[pos[x], pos[y]] += 1
    W = (cats[:, None] - cats[None, :]) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = np.sum(W * E)
    return float(1 - np.sum(W * O) / den) if den else math.nan


def _features(df: pd.DataFrame, features: Optional[Iterable[str]]) -> List[str]:
    cols = list(features) if features else measure_columns(df)
    return [c for c in cols if df[c].notna().sum() > 0]


def _groups(df: pd.DataFrame, by: Optional[Sequence[str]]):
    by = [b for b in (by or []) if b in df.columns and df[b].notna().any()]
    if not by:
        yield {}, df
        return
    for key, sub in df.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        yield dict(zip(by, key)), sub


# ------------------------------------------------------------------ Layer 1
def controllability(df: pd.DataFrame, features: Optional[Iterable[str]] = None,
                    level_col: str = "requested_level",
                    by: Sequence[str] = ("lang", "condition", "model")) -> pd.DataFrame:
    """Association between requested level and each indicator, per group.

    Returns Spearman's rho, the Jonckheere-Terpstra test for an ordered trend,
    epsilon-squared (Kruskal-Wallis effect size), whether level medians are
    monotonic, and Holm-adjusted p-values across all tests.
    """
    rows = []
    for key, sub in _groups(df, by):
        sub = sub[sub[level_col].notna()]
        levels = sorted(sub[level_col].unique())
        if len(levels) < 2:
            continue
        for f in _features(sub, features):
            d = sub[[level_col, f]].dropna()
            if d[f].nunique() < 2:
                continue
            grp = [d.loc[d[level_col] == lv, f].values for lv in levels]
            rho = stats.spearmanr(d[level_col], d[f])
            kw = stats.kruskal(*[g for g in grp if len(g)]) if sum(len(g) > 0 for g in grp) > 1 else None
            n = len(d)
            k = sum(len(g) > 0 for g in grp)
            eps2 = float((kw.statistic - k + 1) / (n - k)) if kw is not None and n > k else math.nan
            meds = [float(np.median(g)) if len(g) else math.nan for g in grp]
            diffs = np.diff([m for m in meds if not math.isnan(m)])
            mono = bool(np.all(diffs >= 0) or np.all(diffs <= 0))
            jt = jonckheere(grp)
            rows.append({**key, "measure": f, "n": n, "rho": float(rho.statistic), "rho_p": float(rho.pvalue),
                         **jt, "epsilon2": eps2, "monotonic_medians": mono,
                         "medians": dict(zip([int(l) if float(l).is_integer() else l for l in levels], meds))})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["jt_p_holm"] = holm(out["jt_p"].values)
    return out


# ------------------------------------------------------------------ Layer 2
def calibration(gen: pd.DataFrame, ref: pd.DataFrame, features: Optional[Iterable[str]] = None,
                gen_level_col: str = "requested_level", ref_level_col: str = "level",
                by: Sequence[str] = ("lang",), quantiles=(0.10, 0.90), shrinkage: float = 0.2) -> Dict[str, pd.DataFrame]:
    """Compare generated speeches with authentic speeches of the requested level.

    * ``envelope``: per feature and level, the share of generated speeches
      inside the authentic [q10, q90] range (expected ~.80 if calibrated).
    * ``speeches``: per generated speech, the share of features inside the
      envelope ("profile match") and the authentic level whose centroid is
      nearest in standardised feature space (Mahalanobis distance with
      covariance shrinkage).
    * ``summary``: quadratic weighted kappa between requested and nearest
      level, and mean level gap (nearest - requested), per group.

    Envelopes need enough authentic speeches per level (we suggest >= 20);
    ``n_authentic`` is reported so that thin cells can be identified.
    """
    env_rows, sp_rows, sum_rows = [], [], []
    for key, g in _groups(gen, by):
        r = ref
        for k, v in key.items():
            r = r[r[k] == v]
        feats = [f for f in _features(g, features) if f in r.columns and r[f].notna().sum() >= 3]
        if not feats or r.empty:
            continue
        r = r.dropna(subset=[ref_level_col])
        levels = sorted(r[ref_level_col].unique())
        mu = r[feats].mean()
        sd = r[feats].std(ddof=1).replace(0, np.nan)
        feats = [f for f in feats if not math.isnan(sd[f])]
        if not feats:
            continue
        Z = lambda X: ((X[feats] - mu[feats]) / sd[feats])  # noqa: E731
        zr = Z(r)
        centroids, inv = {}, {}
        pooled = zr.fillna(0).cov().values
        cov = (1 - shrinkage) * pooled + shrinkage * np.eye(len(feats))
        icov = np.linalg.pinv(cov)
        for lv in levels:
            centroids[lv] = zr[r[ref_level_col] == lv].mean().fillna(0).values
        envs = {lv: (r.loc[r[ref_level_col] == lv, feats].quantile(quantiles[0]),
                     r.loc[r[ref_level_col] == lv, feats].quantile(quantiles[1])) for lv in levels}
        for f in feats:
            for lv in levels:
                gg = g.loc[g[gen_level_col] == lv, f].dropna()
                if gg.empty:
                    continue
                lo, hi = envs[lv][0][f], envs[lv][1][f]
                n_auth = int(r.loc[r[ref_level_col] == lv, f].notna().sum())
                env_rows.append({**key, "measure": f, "level": lv, "n": len(gg), "n_authentic": n_auth,
                                 "share_within": float(((gg >= lo) & (gg <= hi)).mean()),
                                 "share_below": float((gg < lo).mean()), "share_above": float((gg > hi).mean()),
                                 "authentic_q_low": float(lo), "authentic_q_high": float(hi)})
        zg = Z(g).fillna(0)
        req, near = [], []
        for idx, row in g.iterrows():
            lv = row[gen_level_col]
            vec = zg.loc[idx].values
            dists = {l: float(np.sqrt((vec - c) @ icov @ (vec - c))) for l, c in centroids.items()}
            nearest = min(dists, key=dists.get)
            match = math.nan
            if lv in envs:
                vals = row[feats]
                ok = [(envs[lv][0][f] <= vals[f] <= envs[lv][1][f]) for f in feats if not pd.isna(vals[f])]
                match = float(np.mean(ok)) if ok else math.nan
            sp_rows.append({**key, "id": row.get("id"), "requested_level": lv, "nearest_authentic_level": nearest,
                            "distance_to_requested": dists.get(lv, math.nan), "profile_match": match})
            if not pd.isna(lv):
                req.append(int(lv))
                near.append(int(nearest))
        if req:
            sum_rows.append({**key, "n": len(req), "qwk": quadratic_weighted_kappa(req, near),
                             "exact_agreement": float(np.mean(np.array(req) == np.array(near))),
                             "mean_level_gap": float(np.mean(np.array(near) - np.array(req))),
                             "n_features": len(feats)})
    return {"envelope": pd.DataFrame(env_rows), "speeches": pd.DataFrame(sp_rows), "summary": pd.DataFrame(sum_rows)}


# ------------------------------------------------------------------ Layer 3
def fidelity(gen: pd.DataFrame, ref: pd.DataFrame, features: Optional[Iterable[str]] = None,
             by: Sequence[str] = ("lang",), match_level: bool = True,
             gen_level_col: str = "requested_level", ref_level_col: str = "level") -> pd.DataFrame:
    """Feature-wise differences between generated and authentic speeches.

    Reports Cliff's delta (positive = higher in generated speeches), the
    Mann-Whitney U test and Holm-adjusted p-values, sorted by |delta|. With
    ``match_level`` the comparison is made within each level and pooled as
    the mean delta across levels.
    """
    rows = []
    for key, g in _groups(gen, by):
        r = ref
        for k, v in key.items():
            r = r[r[k] == v]
        for f in _features(g, features):
            if f not in r.columns or r[f].notna().sum() < 2:
                continue
            if match_level and gen_level_col in g and ref_level_col in r:
                deltas, ps, n_g, n_r = [], [], 0, 0
                for lv in sorted(set(g[gen_level_col].dropna()) & set(r[ref_level_col].dropna())):
                    x = g.loc[g[gen_level_col] == lv, f].dropna()
                    y = r.loc[r[ref_level_col] == lv, f].dropna()
                    if len(x) and len(y):
                        deltas.append(cliffs_delta(x, y))
                        n_g += len(x)
                        n_r += len(y)
                        ps.append(stats.mannwhitneyu(x, y).pvalue)
                if not deltas:
                    continue
                # combine level-wise p-values with Fisher's method
                chi = -2 * np.sum(np.log(np.clip(ps, 1e-300, 1)))
                p = float(stats.chi2.sf(chi, 2 * len(ps)))
                rows.append({**key, "measure": f, "delta": float(np.mean(deltas)), "p": p, "n_generated": n_g,
                             "n_authentic": n_r, "levels": len(deltas)})
            else:
                x, y = g[f].dropna(), r[f].dropna()
                if len(x) and len(y):
                    rows.append({**key, "measure": f, "delta": cliffs_delta(x, y),
                                 "p": float(stats.mannwhitneyu(x, y).pvalue), "n_generated": len(x),
                                 "n_authentic": len(y), "levels": 1,
                                 "median_generated": float(x.median()), "median_authentic": float(y.median())})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(out["p"].values)
        out["magnitude"] = pd.cut(out["delta"].abs(), [-1, 0.147, 0.33, 0.474, 1.01],
                                  labels=["negligible", "small", "medium", "large"])
        out = out.reindex(out["delta"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return out


# ------------------------------------------------------------------ diversity
def diversity(records: List[dict], by: Sequence[str] = ("lang", "requested_level", "condition", "model"),
              n: int = 3) -> pd.DataFrame:
    """Distinct-n and mean pairwise n-gram Jaccard overlap within groups of speeches."""
    df = pd.DataFrame(records)
    rows = []
    for key, sub in _groups(df, by):
        grams = []
        for _, r in sub.iterrows():
            toks = tokenize(r["text"], r.get("lang", "en"))
            grams.append(ngrams(toks, n))
        all_g = [x for g in grams for x in g]
        sets = [set(g) for g in grams]
        pairs = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2) if a | b]
        rows.append({**key, "n_speeches": len(sub), f"distinct_{n}": len(set(all_g)) / len(all_g) if all_g else math.nan,
                     "mean_pairwise_jaccard": float(np.mean(pairs)) if pairs else math.nan})
    return pd.DataFrame(rows)
