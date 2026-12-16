"""Adjustment-set multiverse ("vibration of effects") for one exposure-outcome pair.

Every subset of optional covariate blocks is added to a fixed base set; each block is a list of columns
(for example the dummies of one categorical variable) that enter or leave the model together.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .survey import coef_summary, logit, separated_indicators


def multiverse(data: pd.DataFrame, exposure: str, outcome: str, base: Sequence[str],
               blocks: dict[str, Sequence[str]], weight: str | None = None, psu: str | None = None,
               strata: str | None = None, common_sample: bool = True) -> pd.DataFrame:
    """One row per subset of ``blocks`` (2^k models) with OR, CI and p for the exposure.

    With ``common_sample`` every model uses the people with complete data on all blocks, so estimates differ
    only by adjustment set (not by sample).
    """
    if len(blocks) > 12:
        raise ValueError("at most 12 optional blocks (4,096 models)")
    design = [x for x in (weight, psu, strata) if x]
    all_cols = [exposure, outcome, *base, *itertools.chain.from_iterable(blocks.values()), *design]
    missing = [c for c in all_cols if c not in data.columns]
    if missing:
        raise KeyError(f"columns not in data: {', '.join(sorted(set(missing)))}")
    for col in (exposure, outcome):
        v = pd.to_numeric(data[col], errors="coerce").dropna().unique()
        if not np.isin(v, (0, 1)).all():
            raise ValueError(f"column {col!r} must be coded 0/1 (NaN = missing)")
    d = data
    if common_sample:
        d = data.loc[data[all_cols].notna().all(axis=1)]
    w = None if weight is None else d[weight].to_numpy(dtype=float)
    c = None if psu is None else d[psu].to_numpy()
    h = None if strata is None else d[strata].to_numpy()
    y = d[outcome].to_numpy(dtype=float)
    names = list(blocks)
    rows = []
    for r in range(len(names) + 1):
        for combo in itertools.combinations(names, r):
            cols = [exposure, *base, *itertools.chain.from_iterable(blocks[b] for b in combo)]
            Z = d[cols[1:]].to_numpy(dtype=float)
            drop = set(separated_indicators(Z, y))
            Z = Z[:, [j for j in range(Z.shape[1]) if j not in drop]]
            X = np.column_stack([np.ones(len(d)), d[exposure].to_numpy(dtype=float), Z])
            fit = logit(X, y, w, c, h)
            rows.append({"blocks": "+".join(combo) if combo else "(base)", "k": len(combo), "n": fit.n,
                         **coef_summary(fit, 1), **{f"has_{b}": b in combo for b in names}})
    return pd.DataFrame(rows)


def summarise_multiverse(mv: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Range and share of significant / positive estimates over the multiverse, plus each block's median shift."""
    ok = mv.dropna(subset=["or"])
    if ok.empty:
        raise ValueError("no estimable model in the multiverse")
    out = {"models": len(mv), "estimable": len(ok), "median_or": float(ok["or"].median()),
           "min_or": float(ok["or"].min()), "max_or": float(ok["or"].max()),
           "pct_p05": 100 * float((ok["p"] < alpha).mean()), "pct_or_gt1": 100 * float((ok["or"] > 1).mean()),
           "base_or": float(ok.loc[ok["k"] == 0, "or"].iloc[0]) if (ok["k"] == 0).any() else np.nan,
           "full_or": float(ok.loc[ok["k"] == mv["k"].max(), "or"].iloc[0]) if (ok["k"] == mv["k"].max()).any()
           else np.nan, "block_shift_log_or": {}}
    for col in [c for c in mv.columns if c.startswith("has_")]:
        with_b = ok.loc[ok[col], "log_or"].median()
        without = ok.loc[~ok[col], "log_or"].median()
        out["block_shift_log_or"][col[4:]] = float(with_b - without)
    return out


__all__ = ["multiverse", "summarise_multiverse"]
