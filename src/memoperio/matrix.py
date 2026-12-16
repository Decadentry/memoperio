"""Many-exposure, many-outcome association matrix: one adjusted model per exposure-outcome pair."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from .survey import bh, coef_summary, logit, separated_indicators


def _binary(s: pd.Series, name: str) -> np.ndarray:
    a = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    vals = np.unique(a[~np.isnan(a)])
    if not np.isin(vals, (0, 1)).all():
        raise ValueError(f"column {name!r} must be coded 0/1 (NaN = missing)")
    return a


def association_matrix(data: pd.DataFrame, exposures: Sequence[str], outcomes: Sequence[str],
                       covariates: Sequence[str] = (), weight: str | None = None, psu: str | None = None,
                       strata: str | None = None, skip_pairs: Iterable[tuple[str, str]] = (),
                       min_cases: int = 20) -> pd.DataFrame:
    """Fit ``logit(outcome) ~ exposure + covariates`` for every exposure-outcome pair.

    ``covariates`` are numeric columns already coded for regression (dummies, centred terms). Pairs where
    exposure == outcome and pairs in ``skip_pairs`` are left out. Each model uses complete cases for its own
    exposure, outcome and covariates (so n differs by pair, as in a many-exposure, many-outcome study).
    0/1 covariates that are constant or have no outcome variation where they equal 1 are dropped for that
    model (listed in ``dropped_covariates``). Cells with fewer than ``min_cases`` exposed outcome cases are
    reported with ``note`` and NaN estimates.
    Adds Benjamini-Hochberg q values over all estimable pairs.
    """
    missing = [c for c in [*exposures, *outcomes, *covariates, *(x for x in (weight, psu, strata) if x)]
               if c not in data.columns]
    if missing:
        raise KeyError(f"columns not in data: {', '.join(sorted(set(missing)))}")
    if not exposures or not outcomes:
        raise ValueError("need at least one exposure and one outcome")
    skip = {tuple(p) for p in skip_pairs}
    cov = data[list(covariates)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float) if covariates else \
        np.empty((len(data), 0))
    w = None if weight is None else data[weight].to_numpy(dtype=float)
    if w is not None and np.any(w < 0):
        raise ValueError("weights must be >= 0")
    c = None if psu is None else data[psu].to_numpy()
    h = None if strata is None else data[strata].to_numpy()
    usable = np.ones(len(data), dtype=bool)
    if w is not None:
        usable &= ~np.isnan(w) & (w > 0)
    for a in (c, h):
        if a is not None:
            usable &= ~pd.isna(pd.Series(a)).to_numpy()
    ex = {e: _binary(data[e], e) for e in exposures}
    oc = {o: _binary(data[o], o) for o in outcomes}
    rows = []
    for e in exposures:
        for o in outcomes:
            if e == o or (e, o) in skip:
                continue
            x, y = ex[e], oc[o]
            k = usable & ~np.isnan(cov).any(axis=1) & ~np.isnan(x) & ~np.isnan(y)
            drop = separated_indicators(cov[k], y[k])
            keep_cols = [j for j in range(cov.shape[1]) if j not in drop]
            X = np.column_stack([np.ones(len(data)), x, cov[:, keep_cols]])
            n_exp_cases = int(np.sum((x[k] == 1) & (y[k] == 1)))
            row = {"exposure": e, "outcome": o, "n": int(k.sum()), "n_exposed": int(np.sum(x[k] == 1)),
                   "n_cases": int(np.sum(y[k] == 1)), "n_exposed_cases": n_exp_cases, "note": "",
                   "dropped_covariates": ";".join(covariates[j] for j in drop)}
            if not k.any():
                row.update({"or": np.nan, "lo": np.nan, "hi": np.nan, "log_or": np.nan, "se": np.nan,
                            "p": np.nan, "note": "no complete rows", "dropped_covariates": ""})
            elif n_exp_cases < min_cases or int(np.sum(x[k] == 0)) < min_cases:
                row.update({"or": np.nan, "lo": np.nan, "hi": np.nan, "log_or": np.nan, "se": np.nan,
                            "p": np.nan, "note": f"fewer than {min_cases} exposed cases or unexposed people"})
            else:
                fit = logit(X, y, w, c, h)
                row.update(coef_summary(fit, 1))
                row["note"] = fit.note
            rows.append(row)
    if not rows:
        raise ValueError("no exposure-outcome pairs left (all pairs are self-pairs or skipped)")
    out = pd.DataFrame(rows)
    out["q"] = bh(out["p"].to_numpy())
    return out


__all__ = ["association_matrix"]
