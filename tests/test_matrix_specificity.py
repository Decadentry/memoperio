import numpy as np
import pandas as pd
import pytest

from memoperio import additive_effects, association_matrix, group_permutation, group_summary, outcome_ranks, simulate


def _sim(**kw):
    return simulate(n=4000, n_conditions=8, seed=3, **kw)


def test_matrix_shape_and_skips():
    d = _sim()
    cs = [f"c{j}" for j in range(8)]
    t = association_matrix(d, cs, cs, ["age_z", "male"], skip_pairs=[("c0", "c1")], min_cases=5)
    assert len(t) == 8 * 7 - 1
    assert not ((t.exposure == t.outcome).any())
    assert {"or", "lo", "hi", "p", "q", "n"} <= set(t.columns)
    assert (t["q"].dropna() >= t["p"].dropna() - 1e-12).all()


def test_frailty_makes_associations_positive():
    d = _sim(loading=1.0)
    cs = [f"c{j}" for j in range(8)]
    t = association_matrix(d, cs, cs, ["age_z", "male"], min_cases=5)
    assert (t["or"] > 1).mean() > 0.9
    d0 = _sim(loading=0.0)
    t0 = association_matrix(d0, cs, cs, ["age_z", "male"], min_cases=5)
    assert abs(np.log(t0["or"]).median()) < 0.1


def test_min_cases_and_missing_columns():
    d = _sim()
    t = association_matrix(d, ["c0"], ["c1"], min_cases=10**6)
    assert np.isnan(t["or"].iloc[0]) and "fewer" in t["note"].iloc[0]
    with pytest.raises(KeyError):
        association_matrix(d, ["nope"], ["c1"])
    with pytest.raises(ValueError):
        association_matrix(d.assign(c0=2.0), ["c0"], ["c1"])
    with pytest.raises(ValueError):
        association_matrix(d, [], ["c1"])


def test_additive_effects_exact_on_additive_table():
    rows, cols = ["a", "b", "c"], ["x", "y", "z", "w"]
    ra, cb = {"a": 0.3, "b": -0.1, "c": -0.2}, {"x": 0.2, "y": 0.0, "z": -0.1, "w": -0.1}
    t = pd.DataFrame([{"exposure": r, "outcome": c, "log_or": 0.25 + ra[r] + cb[c], "se": 0.1 + 0.01 * i}
                      for i, (r, c) in enumerate((r, c) for r in rows for c in cols)])
    t["or"] = np.exp(t["log_or"])
    res = additive_effects(t)
    assert res["mu"] == pytest.approx(0.25, abs=1e-6)
    for r in rows:
        assert res["row"][r] == pytest.approx(ra[r], abs=1e-6)
    assert np.allclose(res["cells"]["excess_log_or"], 0, atol=1e-6)


def test_additive_effects_flags_planted_excess():
    rng = np.random.default_rng(0)
    rows, cols = [f"e{i}" for i in range(6)], [f"o{j}" for j in range(6)]
    recs = []
    for r in rows:
        for c in cols:
            v = 0.3 + rng.normal(0, 0.01) + (0.5 if (r, c) == ("e2", "o4") else 0)
            recs.append({"exposure": r, "outcome": c, "log_or": v, "se": 0.05})
    t = pd.DataFrame(recs)
    cells = additive_effects(t)["cells"]
    top = cells.sort_values("excess_z", ascending=False).iloc[0]
    assert (top.exposure, top.outcome) == ("e2", "o4")


def test_group_permutation_exact_and_mc():
    s = pd.Series([1.0, 0.9, 0.0, 0.1, -0.1, 0.05], index=list("abcdef"))
    r = group_permutation(s, ["a", "b"])
    assert r["method"] == "exact" and r["p"] == pytest.approx(1 / 15)
    r2 = group_permutation(s, ["a", "b"], exact_limit=1, n_perm=2000)
    assert r2["method"].startswith("monte") and 0 < r2["p"] < 0.2
    with pytest.raises(KeyError):
        group_permutation(s, ["zz"])
    with pytest.raises(ValueError):
        group_permutation(s, list("abcdef"))


def test_group_summary_and_ranks():
    t = pd.DataFrame({"exposure": ["p1", "p1", "s1", "s1"], "outcome": ["o1", "o2", "o1", "o2"],
                      "or": [1.5, 0.8, 1.2, 2.0], "p": [0.01, 0.5, 0.2, 0.001], "q": [0.02, 0.5, 0.27, 0.004]})
    g = group_summary(t, {"p1": "perio", "s1": "systemic"})
    perio = g[g.group == "perio"].iloc[0]
    assert perio["pct_positive"] == 50 and perio["pct_fdr"] == 50 and perio["median_or"] == pytest.approx(1.15)
    with pytest.raises(KeyError):
        group_summary(t, {"p1": "perio"})
    r = outcome_ranks(t, ["p1"])
    assert set(r["percentile"]) == {100.0, 50.0}


def test_simulate_validation_and_edge():
    with pytest.raises(ValueError):
        simulate(n=10)
    with pytest.raises(ValueError):
        simulate(n=200, edge=(1, 1), edge_or=2)
    with pytest.raises(ValueError):
        simulate(n=200, proxy_reliability=2)
    d = simulate(n=20000, n_conditions=5, loading=0.0, edge=(0, 1), edge_or=3.0, seed=1)
    t = association_matrix(d, ["c0"], ["c1"], ["age_z", "male"])
    assert t["or"].iloc[0] == pytest.approx(3.0, rel=0.25)


def test_matrix_drops_separating_indicator():
    d = _sim()
    d["flag"] = 0.0
    d.loc[d.index[:30], "flag"] = 1.0
    d.loc[d.index[:30], "c1"] = 0.0  # no outcome cases where flag == 1 -> separation
    t = association_matrix(d, ["c0"], ["c1"], ["age_z", "flag"], min_cases=5)
    assert t["dropped_covariates"].iloc[0] == "flag" and np.isfinite(t["or"].iloc[0])


def test_review_edge_cases():
    d = _sim()
    with pytest.raises(ValueError):
        association_matrix(d, ["c0"], ["c0"])
    with pytest.raises(ValueError):
        association_matrix(d.assign(w=-1.0), ["c0"], ["c1"], weight="w")
    d2 = d.assign(w=1.0)
    d2.loc[d2.index[:1000], "w"] = 0.0
    t = association_matrix(d2, ["c0"], ["c1"], ["age_z"], weight="w", min_cases=5)
    assert t["n"].iloc[0] == len(d) - 1000
    s = pd.Series([0.1, 0.2, 0.3], index=list("abc"))
    r = group_permutation(s, ["a", "a"])
    assert r["n_members"] == 1 and r["p"] > 0
    with pytest.raises(ValueError):
        group_permutation(pd.Series([np.nan, 0.2, 0.3], index=list("abc")), ["a"])
    with pytest.raises(ValueError):
        simulate(n=200, prevalence=(0, 0.5))
    with pytest.raises(ValueError):
        simulate(n=200, loading=float("nan"))


def test_missing_psu_rows_dropped_and_lonely_note():
    from memoperio.survey import logit
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.integers(0, 2, n).astype(float)
    y = (rng.random(n) < 0.3 + 0.1 * x).astype(float)
    psu = np.tile([1.0, 2.0], n // 2)
    strata = np.repeat(np.arange(10), n // 10).astype(float)
    psu2 = psu.copy()
    psu2[:500] = np.nan
    f = logit(np.column_stack([np.ones(n), x]), y, None, psu2, strata)
    assert f.n == n - 500
    strata3 = strata.copy()
    psu3 = psu.copy()
    psu3[strata3 == 0] = 1.0
    f3 = logit(np.column_stack([np.ones(n), x]), y, None, psu3, strata3)
    assert "single PSU" in f3.note
