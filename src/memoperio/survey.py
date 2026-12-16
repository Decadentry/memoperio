"""Survey-weighted logistic regression with a design-based (linearisation) covariance, and FDR control.

The fit maximises the weighted pseudo-likelihood by Newton steps. The covariance is the sandwich
``H^-1 M H^-1`` where the meat ``M`` sums score contributions within PSUs and centres them within strata
(with-replacement PSU approximation, as in Stata ``svy`` / R ``survey``). Confidence intervals use t with
(PSUs - strata) degrees of freedom when a design is given, otherwise the normal distribution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class Fit:
    """Result of :func:`logit`. ``ok`` is False when the fit is degenerate; ``note`` says why."""

    beta: np.ndarray
    cov: np.ndarray
    df: int | None
    n: int
    ok: bool
    note: str = ""


def _meat(u: np.ndarray, psu: np.ndarray, strata: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(u)
    df["_h"], df["_c"] = strata, psu
    tot = df.groupby(["_h", "_c"], sort=False).sum()
    meat = np.zeros((u.shape[1], u.shape[1]))
    for _, g in tot.groupby(level="_h", sort=False):
        k = len(g)
        if k < 2:
            continue
        z = g.to_numpy()
        z = z - z.mean(axis=0)
        meat += k / (k - 1) * z.T @ z
    return meat


def logit(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, psu=None, strata=None,
          max_iter: int = 50, tol: float = 1e-9) -> Fit:
    """Weighted logistic regression. ``X`` must already contain an intercept column.

    Rows with any NaN in X or y are dropped. Without ``psu`` each row is its own PSU (robust sandwich).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n0 = len(y)
    if X.ndim != 2 or X.shape[0] != n0:
        raise ValueError("X must be a 2-D array with one row per observation")
    w = np.ones(n0) if w is None else np.asarray(w, dtype=float)
    if len(w) != n0:
        raise ValueError("w must have one value per observation")
    if strata is not None and psu is None:
        raise ValueError("strata needs psu")
    if np.any(w < 0):
        raise ValueError("weights must be >= 0")
    keep = ~np.isnan(X).any(axis=1) & ~np.isnan(y) & (w > 0) & ~np.isnan(w)
    if psu is not None:
        keep &= ~pd.isna(pd.Series(psu)).to_numpy()
    if strata is not None:
        keep &= ~pd.isna(pd.Series(strata)).to_numpy()
    X, y, w = X[keep], y[keep], w[keep]
    psu = np.arange(len(y)) if psu is None else np.asarray(psu)[keep]
    strata = np.zeros(len(y)) if strata is None else np.asarray(strata)[keep]
    n = len(y)
    p_dim = X.shape[1]
    bad = Fit(np.full(p_dim, np.nan), np.full((p_dim, p_dim), np.nan), None, n, False)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y must be 0/1 (NaN = missing)")
    if n <= p_dim or len(np.unique(y)) < 2:
        bad.note = "too few rows or a single outcome class"
        return bad
    w = w / w.mean()
    beta = np.zeros(p_dim)
    converged = False
    try:
        for _ in range(max_iter):
            p = 1 / (1 + np.exp(-np.clip(X @ beta, -35, 35)))
            grad = X.T @ (w * (y - p))
            H = (X * (w * p * (1 - p))[:, None]).T @ X
            step = np.linalg.solve(H, grad)
            beta = beta + step
            if np.max(np.abs(step)) < tol:
                converged = True
                break
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -35, 35)))
        H = (X * (w * p * (1 - p))[:, None]).T @ X
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        bad.note = "singular information matrix (collinearity or separation)"
        return bad
    u = X * (w * (y - p))[:, None]
    cov = Hinv @ _meat(u, psu, strata) @ Hinv
    per = pd.DataFrame({"h": strata, "c": psu}).drop_duplicates().groupby("h").size()
    n_psu, lonely = int(per.sum()), int((per < 2).sum())
    df = None if n_psu == n else max(n_psu - len(per), 1)
    ok = converged and np.all(np.isfinite(beta)) and np.max(np.abs(beta)) < 25
    note = "" if ok else "no stable fit (non-convergence or separation)"
    if ok and lonely and n_psu != n:
        if lonely == len(per):
            ok, note = False, "every stratum has a single PSU: no design-based variance"
        else:
            note = f"{lonely} stratum/strata with a single PSU contribute no variance"
    return Fit(beta, cov, df, n, bool(ok), note)


def separated_indicators(cov: np.ndarray, y: np.ndarray) -> list[int]:
    """Indices of 0/1 covariate columns that are constant or perfectly predict y where they equal 1.

    Such columns (e.g. a 'BMI missing' indicator with no outcome cases) make the pseudo-likelihood diverge;
    dropping them leaves the other coefficients as in a model without that indicator.
    """
    out = []
    k = ~np.isnan(y)
    for j in range(cov.shape[1]):
        c = cov[:, j]
        kk = k & ~np.isnan(c)
        vals = np.unique(c[kk])
        if len(vals) < 2:
            out.append(j)
            continue
        if not np.isin(vals, (0, 1)).all():
            continue
        yy = y[kk][c[kk] == 1]
        if len(np.unique(yy)) < 2:
            out.append(j)
    return out


def coef_summary(fit: Fit, j: int = 1) -> dict:
    """Odds ratio, 95% CI and p value for coefficient ``j``."""
    nan = {"or": np.nan, "lo": np.nan, "hi": np.nan, "log_or": np.nan, "se": np.nan, "p": np.nan}
    if not fit.ok:
        return nan
    b = float(fit.beta[j])
    se = float(np.sqrt(fit.cov[j, j])) if fit.cov[j, j] > 0 else np.nan
    if not np.isfinite(se) or se == 0:
        return nan
    if fit.df is None:
        q, p = stats.norm.ppf(0.975), 2 * stats.norm.sf(abs(b / se))
    else:
        q, p = stats.t.ppf(0.975, fit.df), 2 * stats.t.sf(abs(b / se), fit.df)
    return {"or": float(np.exp(b)), "lo": float(np.exp(b - q * se)), "hi": float(np.exp(b + q * se)),
            "log_or": b, "se": se, "p": float(p)}


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p values (q values); NaN stays NaN."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return out
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(q, 1.0)
    out[ok] = res
    return out


def weighted_prevalence(x, w=None) -> float:
    """Weighted % of 1s among non-missing values."""
    x = np.asarray(x, dtype=float)
    w = np.ones(len(x)) if w is None else np.asarray(w, dtype=float)
    k = ~np.isnan(x)
    return 100 * float(np.sum(w[k] * x[k]) / np.sum(w[k])) if k.any() and np.sum(w[k]) > 0 else np.nan


__all__ = ["Fit", "bh", "coef_summary", "logit", "separated_indicators", "weighted_prevalence"]
