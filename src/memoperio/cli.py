"""Command line: ``memoperio matrix | specificity | simulate``."""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd


def _list(s: str | None) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="memoperio", description="Many-exposure, many-outcome association matrices "
                                 "(research and education use only; not a medical device).")
    from . import __version__
    ap.add_argument("--version", action="version", version=f"memoperio {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("matrix", help="fit one adjusted logistic model per exposure-outcome pair of a CSV file")
    m.add_argument("csv")
    m.add_argument("--exposures", required=True, help="comma-separated 0/1 columns")
    m.add_argument("--outcomes", required=True, help="comma-separated 0/1 columns")
    m.add_argument("--covariates", default="", help="comma-separated numeric columns")
    m.add_argument("--weight")
    m.add_argument("--psu")
    m.add_argument("--strata")
    m.add_argument("--min-cases", type=int, default=20)
    m.add_argument("--out", help="output CSV (default: print)")
    s = sub.add_parser("specificity", help="group summary + additive row effects + permutation test")
    s.add_argument("table", help="CSV written by 'memoperio matrix'")
    s.add_argument("--group", required=True, help="comma-separated exposures forming the group of interest")
    s.add_argument("--seed", type=int, default=0)
    g = sub.add_parser("simulate", help="latent-frailty population with no causal links; prints the matrix summary")
    g.add_argument("--n", type=int, default=5000)
    g.add_argument("--conditions", type=int, default=12)
    g.add_argument("--loading", type=float, default=0.8)
    g.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "matrix":
            from .matrix import association_matrix
            data = pd.read_csv(a.csv)
            t = association_matrix(data, _list(a.exposures), _list(a.outcomes), _list(a.covariates), a.weight,
                                   a.psu, a.strata, min_cases=a.min_cases)
            if a.out:
                t.to_csv(a.out, index=False)
                print(f"wrote {len(t)} models to {a.out}")
            else:
                print(t.to_string(index=False))
        elif a.cmd == "specificity":
            from .specificity import additive_effects, group_permutation, group_summary
            t = pd.read_csv(a.table)
            members = _list(a.group)
            unknown = [x for x in members if x not in set(t["exposure"])]
            if unknown:
                raise KeyError(f"not exposures in the table: {', '.join(unknown)}")
            groups = {e: ("group" if e in members else "other") for e in t["exposure"].unique()}
            add = additive_effects(t)
            out = {"summary": group_summary(t, groups).to_dict(orient="records"),
                   "row_effects": add["row"].sort_values(ascending=False).round(4).to_dict(),
                   "permutation": group_permutation(add["row"], [x for x in members if x in add["row"].index],
                                                    seed=a.seed)}
            print(json.dumps(out, indent=2))
        else:
            from .matrix import association_matrix
            from .simulate import simulate
            from .specificity import group_summary
            d = simulate(a.n, a.conditions, a.loading, seed=a.seed)
            cs = [f"c{j}" for j in range(a.conditions)]
            t = association_matrix(d, cs, cs, ["age_z", "male"], min_cases=5)
            print(json.dumps(group_summary(t, dict.fromkeys(cs, "conditions")).iloc[0].to_dict(), indent=2))
    except (OSError, KeyError, ValueError) as err:
        msg = err.args[0] if isinstance(err, KeyError) and err.args else err
        print(f"memoperio: error: {msg}", file=sys.stderr)
        return 2
    return 0
