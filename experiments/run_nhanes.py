"""NHANES 2009-2014 many-exposure, many-outcome analysis (E1-E4) and the latent-frailty simulation (E5).

Run: python scripts/download_nhanes.py && python experiments/run_nhanes.py   (~5-10 min on 2 CPU cores)
Writes results/*.json, results/e1_matrix.csv and docs/figures/*.png.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from memoperio import (
    additive_effects,
    association_matrix,
    group_permutation,
    group_summary,
    multiverse,
    outcome_ranks,
    simulate,
    summarise_multiverse,
)
from memoperio import nhanes as N
from memoperio.survey import weighted_prevalence

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "docs" / "figures"
EXPOSURES = N.PERIO_EXPOSURES + N.SYSTEMIC_CONDITIONS
OUTCOMES = N.SYSTEMIC_CONDITIONS
GROUPS = {**dict.fromkeys(N.PERIO_EXPOSURES[:4], "periodontal (self-report)"),
          **dict.fromkeys(N.PERIO_EXPOSURES[4:], "periodontal (clinical exam)"),
          **dict.fromkeys(N.SYSTEMIC_CONDITIONS, "systemic")}
DESIGN = {"weight": "weight", "psu": "psu", "strata": "strata"}
ADJ = {"demographic (age, sex, race)": N.covariates(["age", "sex", "race"]),
       "+ SES, smoking, BMI, insurance": N.covariates(["age", "sex", "race", "education", "income", "bmi", "smoking",
                                                         "insurance"]),
       "full (+ self-rated health)": N.covariates()}
PAPER = {"source": "Chaffee BW, Bashir NZ, Baumeister SE, Nascimento GG. J Dent Res 2026, doi:10.1177/00220345261504706 "
                   "(abstract): PATH Study, prospective, 24 exposures x 23 incident outcomes, 526 models",
         "pct_positive": 100 * 422 / 526, "pct_fdr_positive": 100 * 53 / 526, "pct_p05": 100 * 136 / 526,
         "median_or_periodontal": [1.33, 1.16, 1.54], "median_or_systemic": [1.32, 1.05, 1.79]}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [clean(v) for v in o]
    if isinstance(o, np.integer | np.bool_):
        return o.item()
    if isinstance(o, float | np.floating):
        return None if not np.isfinite(o) else round(float(o), 6)
    return o


def dump(name, obj):
    (RES / f"{name}.json").write_text(json.dumps(clean(obj), indent=1))


def cluster_of(c):
    for k, v in N.CLUSTERS.items():
        if c in v:
            return k
    return None


def summarise(t):
    gs = group_summary(t, GROUPS)
    perio = t[t.exposure.isin(N.PERIO_EXPOSURES)]
    all_perio = group_summary(perio, dict.fromkeys(N.PERIO_EXPOSURES, "periodontal (all 6)")).iloc[1:]
    return pd.concat([gs, all_perio]).to_dict(orient="records")


def main():
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    d = N.load(ROOT / "data" / "raw")
    w = d["weight"].to_numpy()
    cohort = {"n": len(d), "cycles": d["cycle"].value_counts().sort_index().to_dict(),
              "mean_age_weighted": float(np.average(d["age"], weights=w)),
              "prevalence_pct_weighted": {c: weighted_prevalence(d[c], w) for c in EXPOSURES},
              "n_known": {c: int(d[c].notna().sum()) for c in EXPOSURES},
              "note": "NHANES 2009-2014, dentate adults >= 30 with a full-mouth periodontal exam and a CDC/AAP category; "
                      "weights MEC/3; conditions self-reported ever-diagnosed (depression = PHQ-9 >= 10)"}
    b = N.broad_sample(ROOT / "data" / "raw")
    inc = b["id"].isin(d["id"])
    from acesperio import classify_cdc
    from acesperio.nhanes import load as load_chart
    ch, _ = load_chart(ROOT / "data" / "raw", "FGH")
    cdc = pd.Series(classify_cdc(ch), index=ch.info["id"].to_numpy())
    reason = np.where(inc, "included", np.where(b["id"].map(cdc).eq("edentulous"), "edentulous",
                      np.where(b["id"].isin(cdc.index), "non-classified", "no full-mouth periodontal exam / excluded")))
    bw = b["weight"].to_numpy()
    cohort["selection"] = {
        "mec_examined_30plus": len(b), "by_status": pd.Series(reason).value_counts().to_dict(),
        "prevalence_pct_weighted_included": {c: weighted_prevalence(b.loc[inc, c], bw[inc]) for c in OUTCOMES},
        "prevalence_pct_weighted_excluded": {c: weighted_prevalence(b.loc[~inc, c], bw[~inc]) for c in OUTCOMES},
        "mean_age_included": float(np.average(b.loc[inc, "age"], weights=bw[inc])),
        "mean_age_excluded": float(np.average(b.loc[~inc, "age"], weights=bw[~inc]))}
    dump("e0_cohort", cohort)
    print("cohort", len(d), f"{time.time() - t0:.0f}s")

    # E1: main matrix (full adjustment) + adjustment ladder
    e1 = {"paper": PAPER, "by_adjustment": {}}
    tables = {}
    for name, cov in ADJ.items():
        t = association_matrix(d, EXPOSURES, OUTCOMES, cov, **DESIGN)
        tables[name] = t
        e1["by_adjustment"][name] = {"models": len(t), "estimable": int(t["or"].notna().sum()),
                                     "not_estimable": t.loc[t["or"].isna(), ["exposure", "outcome", "note"]]
                                     .to_dict(orient="records"),
                                     "summary": summarise(t)}
        print(name, f"{time.time() - t0:.0f}s")
    full = tables["full (+ self-rated health)"]
    full.to_csv(RES / "e1_matrix.csv", index=False)
    within = full.apply(lambda r: cluster_of(r.exposure) is not None and cluster_of(r.exposure) == cluster_of(r.outcome),
                        axis=1)
    e1["sensitivity_without_within_cluster_pairs"] = summarise(full[~within])
    e1["n_within_cluster_pairs"] = int(within.sum())
    e1["covariates_full"] = ADJ["full (+ self-rated health)"]
    sr = N.PERIO_EXPOSURES[:4]
    for label, cov in (("full", ADJ["full (+ self-rated health)"]),
                       ("no self-rated health", ADJ["+ SES, smoking, BMI, insurance"])):
        tb = association_matrix(b, sr + N.SYSTEMIC_CONDITIONS, OUTCOMES, cov, **DESIGN)
        addb = additive_effects(tb)
        e1[f"broad_sample_self_report_{label}"] = {
            "n_people": len(b), "models": len(tb), "estimable": int(tb["or"].notna().sum()),
            "summary": group_summary(tb, {**dict.fromkeys(sr, "periodontal (self-report)"),
                                          **dict.fromkeys(N.SYSTEMIC_CONDITIONS, "systemic")}).to_dict(orient="records"),
            "perio_self_report_permutation": group_permutation(addb["row"], sr)}
    addnc = additive_effects(full[~within])
    e1["no_cluster_permutation"] = {"perio_all": group_permutation(addnc["row"], N.PERIO_EXPOSURES),
                                    "perio_self_report": group_permutation(addnc["row"], sr),
                                    "perio_clinical": group_permutation(addnc["row"], N.PERIO_EXPOSURES[4:]),
                                    "pct_cells_abs_excess_z_gt_1.96":
                                        100 * float((addnc["cells"]["excess_z"].abs() > 1.96).mean())}
    mirror = full.merge(full[["exposure", "outcome"]].rename(columns={"exposure": "outcome", "outcome": "exposure"}),
                        on=["exposure", "outcome"])
    e1["n_mirror_pair_cells"] = len(mirror)
    dump("e1_matrix", e1)

    # E2: specificity (additive row effects, permutation, ranks, excess ORs for periodontal rows)
    e2 = {}
    for name, t in tables.items():
        add = additive_effects(t)
        row = add["row"]
        e2[name] = {"mu_log_or": add["mu"], "typical_or": float(np.exp(add["mu"])),
                    "row_effects": row.sort_values(ascending=False).to_dict(),
                    "perio_all": group_permutation(row, N.PERIO_EXPOSURES),
                    "perio_self_report": group_permutation(row, N.PERIO_EXPOSURES[:4]),
                    "perio_clinical": group_permutation(row, N.PERIO_EXPOSURES[4:])}
        if name == "full (+ self-rated health)":
            cells = add["cells"]
            pc = cells[cells.exposure.isin(N.PERIO_EXPOSURES)]
            e2[name]["perio_cells"] = pc[["exposure", "outcome", "or", "lo", "hi", "q", "fitted_log_or", "excess_or",
                                          "excess_z"]].to_dict(orient="records")
            e2[name]["perio_cells_abs_excess_z_gt_1.96"] = int((pc["excess_z"].abs() > 1.96).sum())
            e2[name]["all_cells_abs_excess_z_gt_1.96_pct"] = 100 * float((cells["excess_z"].abs() > 1.96).mean())
            ranks = outcome_ranks(t, N.PERIO_EXPOSURES)
            e2[name]["perio_rank_percentile_median"] = ranks.groupby("exposure")["percentile"].median().to_dict()
            e2[name]["perio_rank_percentile_overall_median"] = float(ranks["percentile"].median())
            e2[name]["col_effects"] = add["col"].sort_values(ascending=False).to_dict()
    dump("e2_specificity", e2)
    print("E2", f"{time.time() - t0:.0f}s")

    # E3: adjustment-set multiverse for every exposure x 4 cardiometabolic outcomes (base: age, sex)
    outs = ["coronary_hd", "heart_attack", "stroke", "diabetes"]
    blocks = {b: N.COVARIATE_BLOCKS[b] for b in ("race", "education", "income", "bmi", "smoking", "insurance",
                                                  "self_rated_health")}
    base = N.covariates(["age", "sex"])
    e3 = {"base": base, "blocks": list(blocks), "outcomes": outs, "pairs": []}
    for e in EXPOSURES:
        for o in outs:
            if e == o:
                continue
            mv = multiverse(d, e, o, base, blocks, **DESIGN)
            s = summarise_multiverse(mv)
            e3["pairs"].append({"exposure": e, "outcome": o, "group": GROUPS[e], **s})
    pairs = pd.DataFrame(e3["pairs"])
    pairs["ratio_max_min"] = pairs["max_or"] / pairs["min_or"]
    e3["by_group"] = pairs.groupby("group").agg(pairs=("exposure", "size"), median_base_or=("base_or", "median"),
                                                median_full_or=("full_or", "median"),
                                                median_ratio_max_min=("ratio_max_min", "median"),
                                                median_pct_p05=("pct_p05", "median"),
                                                pairs_all_models_p05=("pct_p05", lambda x: int((x == 100).sum())),
                                                pairs_some_but_not_all_p05=("pct_p05",
                                                                            lambda x: int(((x > 0) & (x < 100)).sum()))
                                                ).reset_index().to_dict(orient="records")
    shifts = pd.DataFrame([p["block_shift_log_or"] for p in e3["pairs"]])
    e3["median_block_shift_log_or"] = shifts.median().to_dict()
    dump("e3_multiverse", e3)
    print("E3", f"{time.time() - t0:.0f}s")

    # E5: latent frailty simulation (no causal links), calibrated grid + planted edge
    k = 20
    cs = [f"c{j}" for j in range(k)]
    e5 = {"design": "n 10,000, 20 conditions (prevalence 3-35%), shared N(0,1) frailty with loading lambda, "
                    "age and sex effects; no condition affects another", "grid": []}
    for lam in (0.0, 0.4, 0.8, 1.2):
        for adj_name, cov in (("age+sex", ["age_z", "male"]),
                              ("age+sex+proxy(corr 0.6 with frailty)", ["age_z", "male", "proxy"])):
            sim = simulate(10000, k, lam, seed=11)
            t = association_matrix(sim, cs, cs, cov, min_cases=10)
            gsum = group_summary(t, dict.fromkeys(cs, "all")).iloc[0].to_dict()
            e5["grid"].append({"loading": lam, "adjusted_for": adj_name, **gsum})
    e5["planted_edge"] = {}
    het = np.linspace(0.2, 1.4, k)  # heterogeneous loadings (mean 0.8); edge c0 -> c10 loadings 0.2 and ~0.83
    for lam in (0.4, 0.8, "heterogeneous 0.2-1.4"):
        edge_runs = []
        for seed in range(20):
            sim = simulate(10000, k, het if isinstance(lam, str) else lam, edge=(0, 10), edge_or=1.3, seed=100 + seed)
            t = association_matrix(sim, cs, cs, ["age_z", "male"], min_cases=10)
            c = additive_effects(t)["cells"]
            cell = c[(c.exposure == "c0") & (c.outcome == "c10")].iloc[0]
            others = c[(c.exposure != "c0") | (c.outcome != "c10")]
            edge_runs.append({"seed": 100 + seed, "edge_or": float(cell["or"]), "edge_q": float(cell["q"]),
                              "edge_fdr": bool(cell["q"] < 0.05),
                              "pct_null_cells_fdr": 100 * float((others["q"] < 0.05).mean()),
                              "edge_or_percentile_among_all": 100 * float((c["or"] <= cell["or"]).mean()),
                              "edge_excess_z": float(cell["excess_z"]),
                              "null_cells_abs_excess_z_gt_1.96_pct": 100 * float((others["excess_z"].abs() > 1.96).mean())})
        er = pd.DataFrame(edge_runs)
        if isinstance(lam, str):
            e5["grid_heterogeneous"] = group_summary(association_matrix(simulate(10000, k, het, seed=11), cs, cs,
                                                                         ["age_z", "male"], min_cases=10),
                                                     dict.fromkeys(cs, "all")).iloc[0].to_dict()
        e5["planted_edge"][f"loading_{lam}"] = {
            "true_edge_or": 1.3, "loading": str(lam), "runs": edge_runs,
            "pct_runs_edge_fdr": 100 * float(er["edge_fdr"].mean()),
            "median_pct_null_cells_fdr": float(er["pct_null_cells_fdr"].median()),
            "median_edge_or": float(er["edge_or"].median()),
            "median_edge_or_percentile": float(er["edge_or_percentile_among_all"].median()),
            "pct_runs_excess_z_gt_1.96": 100 * float((er["edge_excess_z"] > 1.96).mean()),
            "median_null_abs_excess_z_gt_1.96_pct": float(er["null_cells_abs_excess_z_gt_1.96_pct"].median())}
    dump("e5_simulation", e5)
    print("E5", f"{time.time() - t0:.0f}s")
    figures(full, e2["full (+ self-rated health)"])


def figures(full, e2full):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = full.dropna(subset=["or"]).copy()
    order = N.PERIO_EXPOSURES + N.SYSTEMIC_CONDITIONS
    nice = {"perio_gum_disease": "Perio: thinks has gum disease", "perio_bone_loss": "Perio: told bone loss",
            "perio_loose_teeth": "Perio: teeth became loose", "perio_gum_treated": "Perio: had gum treatment",
            "perio_cdc_modsev": "Perio: CDC/AAP moderate+severe", "perio_cdc_severe": "Perio: CDC/AAP severe",
            "coronary_hd": "coronary heart disease", "weak_kidneys": "weak/failing kidneys", "liver": "liver condition",
            "thyroid": "thyroid problem"}
    lab = {e: nice.get(e, e.replace("_", " ")) for e in order}
    fig, ax = plt.subplots(figsize=(7.5, 7))
    colors = {"periodontal (self-report)": "#1f77b4", "periodontal (clinical exam)": "#2ca02c", "systemic": "#7f7f7f"}
    for i, e in enumerate(order):
        v = t.loc[t.exposure == e]
        g = GROUPS[e]
        sig = v["q"] < 0.05
        ax.scatter(v.loc[~sig, "or"], np.full((~sig).sum(), i), s=14, facecolors="none", edgecolors=colors[g])
        ax.scatter(v.loc[sig, "or"], np.full(sig.sum(), i), s=14, color=colors[g])
        ax.plot([v["or"].median()] * 2, [i - 0.35, i + 0.35], color="k", lw=1.5)
    ax.axvline(1, color="k", lw=0.9, ls="--")
    ax.set_xscale("log")
    ax.set_yticks(range(len(order)), [lab[e] for e in order], fontsize=8.5)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=v, label=k) for k, v in colors.items()],
              loc="lower right", fontsize=7.5, frameon=False)
    ax.invert_yaxis()
    ax.set_xlabel("adjusted OR per systemic outcome (log scale)\nfilled = FDR q < 0.05; bar = median")
    ax.set_title("NHANES 2009-2014: most conditions are associated with many others", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "matrix_strip.png", dpi=160)
    plt.close(fig)

    row = pd.Series(e2full["row_effects"]).reindex(order)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(range(len(order)), row.values, color=[colors[GROUPS[e]] for e in order])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(order)), [lab[e] for e in order], rotation=75, fontsize=7)
    ax.set_ylabel("row effect (log OR vs typical)")
    ax.set_title("How strongly each exposure is associated with conditions in general (two-way additive model)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "row_effects.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
