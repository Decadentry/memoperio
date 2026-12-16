"""Is a group of exposures (e.g. periodontal measures) special, or one part of a general disease-disease pattern?

Three read-outs on an association table from :func:`memoperio.matrix.association_matrix`:

1. ``group_summary``: median adjusted OR (Q1, Q3), % positive, % significant before and after FDR control,
   by exposure group.
2. ``additive_effects``: an inverse-variance weighted two-way model ``log OR_ij = mu + a_i + b_j + e_ij``.
   ``a_i`` is how strongly exposure i predicts conditions in general ("row effect"), ``b_j`` how strongly
   outcome j is predicted by conditions in general. The residual ``e_ij`` is the association left over
   once the general pattern is removed ("excess log OR"); its z uses the cell standard error only.
3. ``group_permutation``: compares the mean row effect of a group with the other exposures against all
   re-drawings of group membership (exact when the number of subsets is small). It treats the estimated row
   effects as fixed and exchangeable, ignoring their sampling error and correlation (nested or mirror
   exposures), so read its p value as descriptive.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
import pandas as pd


def group_summary(table: pd.DataFrame, groups: dict[str, str], alpha: float = 0.05) -> pd.DataFrame:
    """Per-group summary of estimable cells. ``groups`` maps exposure name -> group label."""
    t = table.dropna(subset=["or"]).copy()
    t["group"] = t["exposure"].map(groups)
    if t["group"].isna().any():
        raise KeyError("every exposure in the table needs a group")
    rows = []
    for g, d in [("all", t), *t.groupby("group", sort=False)]:
        rows.append({"group": g, "models": len(d), "exposures": d["exposure"].nunique(),
                     "median_or": float(d["or"].median()), "q1_or": float(d["or"].quantile(0.25)),
                     "q3_or": float(d["or"].quantile(0.75)),
                     "pct_positive": 100 * float((d["or"] > 1).mean()),
                     "pct_p05": 100 * float((d["p"] < alpha).mean()),
                     "pct_p05_positive": 100 * float(((d["p"] < alpha) & (d["or"] > 1)).mean()),
                     "pct_p05_inverse": 100 * float(((d["p"] < alpha) & (d["or"] < 1)).mean()),
                     "pct_fdr": 100 * float((d["q"] < alpha).mean()),
                     "pct_fdr_positive": 100 * float(((d["q"] < alpha) & (d["or"] > 1)).mean())})
    return pd.DataFrame(rows)


def additive_effects(table: pd.DataFrame, max_iter: int = 500, tol: float = 1e-10) -> dict:
    """Weighted two-way additive fit of log ORs (alternating weighted means; sum-to-zero row/column effects).

    Returns ``{"mu", "row": Series, "col": Series, "cells": DataFrame}`` where ``cells`` has the fitted
    log OR, the excess (residual) log OR, ``excess_or = exp(excess)`` and ``excess_z = excess / se``.
    """
    t = table.dropna(subset=["log_or", "se"]).copy()
    if t.empty:
        raise ValueError("no estimable cells")
    if (t["se"] <= 0).any():
        raise ValueError("standard errors must be > 0")
    wv = 1 / t["se"].to_numpy() ** 2
    y = t["log_or"].to_numpy()
    ri, rows = pd.factorize(t["exposure"])
    ci, cols = pd.factorize(t["outcome"])
    a, b = np.zeros(len(rows)), np.zeros(len(cols))
    mu = float(np.average(y, weights=wv))
    for _ in range(max_iter):
        a_new = np.bincount(ri, wv * (y - mu - b[ci]), len(rows)) / np.bincount(ri, wv, len(rows))
        b_new = np.bincount(ci, wv * (y - mu - a_new[ri]), len(cols)) / np.bincount(ci, wv, len(cols))
        mu_new = mu + float(np.average(y - mu - a_new[ri] - b_new[ci], weights=wv))
        delta = max(np.max(np.abs(a_new - a)), np.max(np.abs(b_new - b)), abs(mu_new - mu))
        a, b, mu = a_new, b_new, mu_new
        if delta < tol:
            break
    # identify with unweighted sum-to-zero effects; the fitted values do not change
    ma, mb = float(a.mean()), float(b.mean())
    a, b, mu = a - ma, b - mb, mu + ma + mb
    fitted = mu + a[ri] + b[ci]
    t["fitted_log_or"] = fitted
    t["excess_log_or"] = y - fitted
    t["excess_or"] = np.exp(t["excess_log_or"])
    t["excess_z"] = t["excess_log_or"] / t["se"]
    return {"mu": mu, "row": pd.Series(a, index=rows, name="row_effect"),
            "col": pd.Series(b, index=cols, name="col_effect"), "cells": t.reset_index(drop=True)}


def group_permutation(row_effects: pd.Series, members: Sequence[str], n_perm: int = 20000, seed: int = 0,
                      exact_limit: int = 200000) -> dict:
    """Difference in mean row effect (members minus the rest) with a two-sided permutation p value."""
    members = list(dict.fromkeys(members))
    if not np.all(np.isfinite(row_effects.to_numpy(dtype=float))):
        raise ValueError("row effects must be finite")
    missing = [m for m in members if m not in row_effects.index]
    if missing:
        raise KeyError(f"not in row effects: {', '.join(missing)}")
    vals = row_effects.to_numpy(dtype=float)
    k, n = len(members), len(vals)
    if not 0 < k < n:
        raise ValueError("members must be a non-empty proper subset")
    idx = np.array([row_effects.index.get_loc(m) for m in members])
    total = vals.sum()

    def diff(ix):
        s = vals[list(ix)].sum()
        return s / k - (total - s) / (n - k)

    obs = diff(idx)
    n_sub = _comb(n, k)
    if n_sub <= exact_limit:
        null = np.array([diff(c) for c in itertools.combinations(range(n), k)])
        method = "exact"
    else:
        rng = np.random.default_rng(seed)
        null = np.array([diff(rng.choice(n, k, replace=False)) for _ in range(n_perm)])
        method = f"monte carlo ({n_perm})"
    p = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    return {"difference": float(obs), "p": p, "method": method, "n_exposures": n, "n_members": k,
            "null_draws_at_or_above_observed": int(np.sum(null >= obs - 1e-12)), "n_null_draws": len(null)}


def _comb(n: int, k: int) -> int:
    from math import comb
    return comb(n, k)


def outcome_ranks(table: pd.DataFrame, members: Sequence[str]) -> pd.DataFrame:
    """For each outcome: percentile rank (0-100, 100 = largest OR) of each member exposure among all exposures."""
    t = table.dropna(subset=["or"])
    out = []
    for o, d in t.groupby("outcome", sort=False):
        r = d["or"].rank(pct=True)
        for m in members:
            sel = d["exposure"] == m
            if sel.any():
                out.append({"outcome": o, "exposure": m, "or": float(d.loc[sel, "or"].iloc[0]),
                            "percentile": 100 * float(r[sel].iloc[0]), "n_exposures": len(d)})
    return pd.DataFrame(out)


__all__ = ["additive_effects", "group_permutation", "group_summary", "outcome_ranks"]
