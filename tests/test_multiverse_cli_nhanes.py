import numpy as np
import pandas as pd
import pytest

from memoperio import multiverse, simulate, summarise_multiverse
from memoperio.cli import main
from memoperio.nhanes import COVARIATE_BLOCKS, covariates, phq9, yes_no


def test_multiverse_counts_and_summary():
    d = simulate(n=3000, n_conditions=4, seed=2)
    d["noise"] = np.random.default_rng(0).standard_normal(len(d))
    mv = multiverse(d, "c0", "c1", ["age_z"], {"sex": ["male"], "proxy": ["proxy"], "noise": ["noise"]})
    assert len(mv) == 8 and (mv["n"] == len(d)).all()
    s = summarise_multiverse(mv)
    assert s["models"] == 8 and s["min_or"] <= s["median_or"] <= s["max_or"]
    # adjusting for the frailty proxy pulls the OR toward 1
    assert s["block_shift_log_or"]["proxy"] < 0
    with pytest.raises(KeyError):
        multiverse(d, "c0", "c1", [], {"x": ["missing"]})


def test_cli_matrix_specificity_simulate(tmp_path, capsys):
    d = simulate(n=3000, n_conditions=5, seed=4)
    f = tmp_path / "d.csv"
    d.to_csv(f, index=False)
    out = tmp_path / "t.csv"
    assert main(["matrix", str(f), "--exposures", "c0,c1,c2,c3,c4", "--outcomes", "c0,c1,c2,c3,c4",
                 "--covariates", "age_z,male", "--min-cases", "5", "--out", str(out)]) == 0
    t = pd.read_csv(out)
    assert len(t) == 20
    assert main(["specificity", str(out), "--group", "c0,c1"]) == 0
    assert '"permutation"' in capsys.readouterr().out
    assert main(["specificity", str(out), "--group", "zz"]) == 2
    assert main(["matrix", str(tmp_path / "missing.csv"), "--exposures", "a", "--outcomes", "b"]) == 2
    assert main(["simulate", "--n", "2000", "--conditions", "4"]) == 0


def test_nhanes_helpers():
    assert np.array_equal(yes_no([1, 2, 7, 9, np.nan]), [1, 0, np.nan, np.nan, np.nan], equal_nan=True)
    dpq = pd.DataFrame({f"DPQ0{i}0": [1, 3, 7] for i in range(1, 10)})
    tot = phq9(dpq)
    assert tot[0] == 9 and tot[1] == 27 and np.isnan(tot[2])
    assert covariates(["sex", "smoking"]) == ["male", "smoke_former", "smoke_current"]
    assert len(covariates()) == sum(len(v) for v in COVARIATE_BLOCKS.values())
