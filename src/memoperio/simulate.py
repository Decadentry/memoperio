"""Synthetic many-condition populations with a shared latent frailty and no causal links between conditions.

Each person has a latent frailty ``L ~ N(0, 1)`` (standing in for shared biology, deprivation, health care
contact and reporting propensity) and observed covariates (age, sex). Condition j is present with
``logit P = a_j + lambda_j * L + g_j * age + s_j * sex``. No condition affects another, so every adjusted
association between conditions is non-causal. Optionally one planted causal edge (exposure -> outcome)
adds ``log(edge_or)`` to the outcome's logit when the exposure is present, and a noisy frailty proxy
(correlation r with the frailty: ``proxy = r * L + sqrt(1 - r^2) * noise``, an analogue of self-rated health) can be adjusted for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate(n: int = 10000, n_conditions: int = 20, loading: float = 0.8, prevalence=(0.03, 0.35),
             proxy_reliability: float = 0.6, edge: tuple[int, int] | None = None, edge_or: float = 1.0,
             seed: int = 0) -> pd.DataFrame:
    """Data frame with columns c0..c{k-1} (0/1), age_z, male, proxy and (hidden) frailty."""
    if n < 100 or n_conditions < 3:
        raise ValueError("need n >= 100 and at least 3 conditions")
    if not 0 <= proxy_reliability <= 1:
        raise ValueError("proxy_reliability must be in [0, 1]")
    if edge_or <= 0:
        raise ValueError("edge_or must be > 0")
    if not (0 < prevalence[0] < 1 and 0 < prevalence[1] < 1):
        raise ValueError("prevalence bounds must be in (0, 1)")
    rng = np.random.default_rng(seed)
    L = rng.standard_normal(n)
    age = rng.standard_normal(n)
    male = rng.integers(0, 2, n).astype(float)
    prev = np.linspace(prevalence[0], prevalence[1], n_conditions)
    lam = np.full(n_conditions, float(loading)) if np.isscalar(loading) else np.asarray(loading, dtype=float)
    if len(lam) != n_conditions:
        raise ValueError("loading must be a scalar or one value per condition")
    if not np.all(np.isfinite(lam)):
        raise ValueError("loading must be finite")
    g = rng.uniform(0.2, 0.8, n_conditions)
    s = rng.uniform(-0.3, 0.3, n_conditions)
    a = np.log(prev / (1 - prev))
    lin = a + np.outer(L, lam) + np.outer(age, g) + np.outer(male, s)
    if edge is not None:
        e, o = edge
        if e == o or not (0 <= e < n_conditions and 0 <= o < n_conditions):
            raise ValueError("edge must name two different conditions")
        x_e = (rng.random(n) < 1 / (1 + np.exp(-lin[:, e]))).astype(float)
        lin[:, o] += np.log(edge_or) * x_e
    else:
        x_e = None
    Y = (rng.random((n, n_conditions)) < 1 / (1 + np.exp(-lin))).astype(float)
    if edge is not None:
        Y[:, edge[0]] = x_e
    df = pd.DataFrame(Y, columns=[f"c{j}" for j in range(n_conditions)])
    df["age_z"], df["male"] = age, male
    df["proxy"] = proxy_reliability * L + np.sqrt(1 - proxy_reliability ** 2) * rng.standard_normal(n)
    df["frailty"] = L
    return df


__all__ = ["simulate"]
