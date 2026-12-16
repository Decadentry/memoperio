"""NHANES 2009-2014 analysis file for a many-exposure, many-outcome study of periodontal and systemic conditions.

Population: the acesperio periodontal-exam population (age >= 30, full-mouth periodontal exam; Tay et al.
J Clin Periodontol 2025) restricted to dentate people with a CDC/AAP category (edentulous and
non-classified people are dropped because the clinical exposures are undefined for them).
Weights: MEC 2-year weights / 3; design: SDMVSTRA strata and SDMVPSU PSUs.

All conditions are self-reported "ever told by a doctor or other health professional" (yes = 1, no = 0;
refused / don't know = missing) unless noted:

Periodontal exposures
- perio_gum_disease  OHQ835 "Do you think you might have gum disease?"
- perio_bone_loss    OHQ860 ever told by a dental professional that you lost bone around your teeth
- perio_loose_teeth  OHQ855 ever had teeth become loose on their own, without an injury
- perio_gum_treated  OHQ850 ever had treatment for gum disease such as scaling and root planing
- perio_cdc_modsev   CDC/AAP moderate or severe periodontitis from the full-mouth exam (Eke et al. 2012)
- perio_cdc_severe   CDC/AAP severe periodontitis from the full-mouth exam

Systemic conditions (used both as exposures and as outcomes)
hypertension (BPQ020), high_cholesterol (BPQ080; never had cholesterol checked, BPQ060 = 2, counted as not told),
heart_failure (MCQ160B), coronary_hd (MCQ160C),
angina (MCQ160D), heart_attack (MCQ160E), stroke (MCQ160F), emphysema (MCQ160G), chronic_bronchitis (MCQ160K),
asthma (MCQ010), arthritis (MCQ160A), gout (MCQ160N), thyroid (MCQ160M), liver (MCQ160L), cancer (MCQ220),
diabetes (DIQ010 = 1; borderline = 0), weak_kidneys (KIQ022), depression (PHQ-9 total >= 10, examined
in the MEC; missing when any item is missing / refused / don't know).

Covariates (``COVARIATE_BLOCKS``): age (centred, plus squared term), sex, race/ethnicity (RIDRETH1, 4 dummies),
education (DMDEDUC2: < high school, high school, > high school), income-to-poverty ratio (INDFMPIR, capped at
5 by NCHS; missing set to the median with an indicator), BMI (BMXBMI; missing set to the median with an
indicator), smoking (never / former / current from SMQ020 + SMQ040), health insurance (HIQ011), self-rated
general health (HUQ010; 4 dummies, reference excellent).

NHANES public-use files are US government works in the public domain (CDC/NCHS); ``scripts/download_nhanes.py``
downloads them and they are never redistributed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PERIO = {
    "perio_gum_disease": ("OHQ", "OHQ835"),
    "perio_bone_loss": ("OHQ", "OHQ860"),
    "perio_loose_teeth": ("OHQ", "OHQ855"),
    "perio_gum_treated": ("OHQ", "OHQ850"),
}
SYSTEMIC = {
    "hypertension": ("BPQ", "BPQ020"),
    "high_cholesterol": ("BPQ", "BPQ080"),
    "heart_failure": ("MCQ", "MCQ160B"),
    "coronary_hd": ("MCQ", "MCQ160C"),
    "angina": ("MCQ", "MCQ160D"),
    "heart_attack": ("MCQ", "MCQ160E"),
    "stroke": ("MCQ", "MCQ160F"),
    "emphysema": ("MCQ", "MCQ160G"),
    "chronic_bronchitis": ("MCQ", "MCQ160K"),
    "asthma": ("MCQ", "MCQ010"),
    "arthritis": ("MCQ", "MCQ160A"),
    "gout": ("MCQ", "MCQ160N"),
    "thyroid": ("MCQ", "MCQ160M"),
    "liver": ("MCQ", "MCQ160L"),
    "cancer": ("MCQ", "MCQ220"),
    "diabetes": ("DIQ", "DIQ010"),
    "weak_kidneys": ("KIQ_U", "KIQ022"),
}
PERIO_EXPOSURES = [*PERIO, "perio_cdc_modsev", "perio_cdc_severe"]
SYSTEMIC_CONDITIONS = [*SYSTEMIC, "depression"]
CLUSTERS = {
    "cardiometabolic": ["hypertension", "high_cholesterol", "heart_failure", "coronary_hd", "angina", "heart_attack",
                        "stroke", "diabetes"],
    "respiratory": ["emphysema", "chronic_bronchitis", "asthma"],
    "musculoskeletal": ["arthritis", "gout"],
    "other": ["thyroid", "liver", "cancer", "weak_kidneys", "depression"],
}
COVARIATE_BLOCKS = {
    "age": ["age_c", "age_c2"],
    "sex": ["male"],
    "race": ["race_mexican", "race_other_hispanic", "race_black", "race_other"],
    "education": ["edu_lt_hs", "edu_hs"],
    "income": ["pir", "pir_missing"],
    "bmi": ["bmi", "bmi_missing"],
    "smoking": ["smoke_former", "smoke_current"],
    "insurance": ["uninsured"],
    "self_rated_health": ["srh_vgood", "srh_good", "srh_fair", "srh_poor"],
}
FILES = ("DEMO", "MCQ", "OHQ", "BPQ", "DIQ", "KIQ_U", "DPQ", "HUQ", "HIQ", "BMX", "SMQ")


def yes_no(x) -> np.ndarray:
    """NHANES 1 = yes -> 1, 2 = no -> 0, everything else -> NaN."""
    a = pd.to_numeric(pd.Series(x), errors="coerce").round(0).to_numpy()
    return np.where(a == 1, 1.0, np.where(a == 2, 0.0, np.nan))


def phq9(dpq: pd.DataFrame) -> np.ndarray:
    """PHQ-9 total (DPQ010-DPQ090, each 0-3); NaN when any item is missing, refused (7) or don't know (9)."""
    items = dpq[[f"DPQ0{i}0" for i in range(1, 10)]].round(0).to_numpy(dtype=float)
    bad = np.isnan(items).any(axis=1) | (items > 3).any(axis=1)
    tot = items.sum(axis=1)
    tot[bad] = np.nan
    return tot


def _read(raw: Path, name: str, letter: str) -> pd.DataFrame:
    f = raw / f"{name}_{letter}.xpt"
    if not f.exists():
        raise FileNotFoundError(f"missing {f} (run scripts/download_nhanes.py)")
    d = pd.read_sas(f, encoding="latin-1")
    d["SEQN"] = d["SEQN"].round(0).astype(int)
    return d.set_index("SEQN")


def questionnaire(raw: str | Path, letters: str = "FGH") -> pd.DataFrame:
    """Per-SEQN conditions and covariates for all NHANES participants of the cycles (no age restriction)."""
    raw = Path(raw)
    frames = []
    for L in letters.upper():
        t = {n: _read(raw, n, L) for n in FILES}
        demo = t["DEMO"]
        out = pd.DataFrame(index=demo.index)
        for name, (f, col) in {**PERIO, **SYSTEMIC}.items():
            out[name] = pd.Series(yes_no(t[f][col]), index=t[f].index).reindex(out.index)
        # BPQ080 is asked only of people ever checked (BPQ060 = 1); never checked (BPQ060 = 2) -> not told = 0
        bpq = t["BPQ"].reindex(out.index)
        out.loc[(bpq["BPQ060"].round(0) == 2).to_numpy() & out["high_cholesterol"].isna().to_numpy(),
                "high_cholesterol"] = 0.0
        dq = t["DIQ"]["DIQ010"].reindex(out.index).round(0)
        out["diabetes"] = np.where(dq == 1, 1.0, np.where(dq.isin([2, 3]), 0.0, np.nan))  # 3 borderline -> 0
        dep = pd.Series(phq9(t["DPQ"]), index=t["DPQ"].index).reindex(out.index)
        out["phq9"] = dep
        out["depression"] = np.where(dep.isna(), np.nan, (dep >= 10).astype(float))
        out["age"] = demo["RIDAGEYR"].astype(float)
        out["male"] = (demo["RIAGENDR"].round(0) == 1).astype(float)
        r = demo["RIDRETH1"].round(0)  # 1 Mexican American, 2 other Hispanic, 3 NH white, 4 NH black, 5 other
        for k, code in (("race_mexican", 1), ("race_other_hispanic", 2), ("race_black", 4), ("race_other", 5)):
            out[k] = (r == code).astype(float)
        e = demo["DMDEDUC2"].round(0)  # 1 <9th, 2 9-11th, 3 HS/GED, 4 some college, 5 college+, 7/9 missing
        known = e.isin([1, 2, 3, 4, 5])
        out["edu_lt_hs"] = np.where(known, e.isin([1, 2]).astype(float), np.nan)
        out["edu_hs"] = np.where(known, (e == 3).astype(float), np.nan)
        out["pir_raw"] = demo["INDFMPIR"].astype(float)
        out["bmi_raw"] = t["BMX"]["BMXBMI"].reindex(out.index).astype(float)
        smq = t["SMQ"].reindex(out.index)
        ever = yes_no(smq["SMQ020"])
        now = smq["SMQ040"].round(0).to_numpy()
        out["smoke_former"] = np.where(np.isnan(ever), np.nan, ((ever == 1) & (now == 3)).astype(float))
        out["smoke_current"] = np.where(np.isnan(ever), np.nan, ((ever == 1) & np.isin(now, (1, 2))).astype(float))
        out.loc[(ever == 1) & ~np.isin(now, (1, 2, 3)), ["smoke_former", "smoke_current"]] = np.nan
        out["uninsured"] = 1 - pd.Series(yes_no(t["HIQ"]["HIQ011"]), index=t["HIQ"].index).reindex(out.index)
        h = t["HUQ"]["HUQ010"].reindex(out.index).round(0)
        hk = h.isin([1, 2, 3, 4, 5])
        for k, code in (("srh_vgood", 2), ("srh_good", 3), ("srh_fair", 4), ("srh_poor", 5)):
            out[k] = np.where(hk, (h == code).astype(float), np.nan)
        out["cycle"] = L
        frames.append(out)
    q = pd.concat(frames)
    q.index.name = "id"
    return q


def broad_sample(raw: str | Path = "data/raw", letters: str = "FGH", min_age: int = 30) -> pd.DataFrame:
    """All MEC-examined adults >= ``min_age`` (dentate or not, periodontal exam or not) with the questionnaire
    conditions, covariates and design variables; used for selection checks and the self-report sensitivity."""
    raw = Path(raw)
    q = questionnaire(raw, letters)
    des = pd.concat([_read(raw, "DEMO", L)[["WTMEC2YR", "SDMVSTRA", "SDMVPSU"]] for L in letters.upper()])
    d = q.join(des, how="inner")
    d = d[(d["age"] >= min_age) & (d["WTMEC2YR"] > 0)].copy()
    d["weight"], d["strata"], d["psu"] = d["WTMEC2YR"] / len(letters), d["SDMVSTRA"], d["SDMVPSU"]
    d["age_c"] = d["age"] - 50.0
    d["age_c2"] = d["age_c"] ** 2 / 100.0
    for v in ("pir", "bmi"):
        raw_v = d[f"{v}_raw"]
        d[f"{v}_missing"] = raw_v.isna().astype(float)
        d[v] = raw_v.fillna(raw_v.median())
    d.index.name = "id"
    return d.reset_index()


def load(raw: str | Path = "data/raw", letters: str = "FGH") -> pd.DataFrame:
    """Analysis file: dentate adults >= 30 with a full-mouth exam and a CDC/AAP category (one row per person)."""
    from acesperio import classify_cdc
    from acesperio.nhanes import load as load_chart

    chart, _ = load_chart(Path(raw), letters)
    cdc = classify_cdc(chart)
    info = chart.info[["id", "weight", "strata", "psu"]].copy()
    info["cdc_aap"] = cdc
    info = info[~np.isin(cdc, ["edentulous", "non-classified"])]
    info["perio_cdc_modsev"] = np.isin(info["cdc_aap"], ["moderate", "severe"]).astype(float)
    info["perio_cdc_severe"] = (info["cdc_aap"] == "severe").astype(float)
    q = questionnaire(raw, letters)
    d = info.merge(q, left_on="id", right_index=True, how="left", validate="one_to_one")
    d["age_c"] = d["age"] - 50.0
    d["age_c2"] = d["age_c"] ** 2 / 100.0
    for v in ("pir", "bmi"):
        raw_v = d[f"{v}_raw"]
        d[f"{v}_missing"] = raw_v.isna().astype(float)
        d[v] = raw_v.fillna(raw_v.median())
    return d.reset_index(drop=True)


def covariates(blocks=tuple(COVARIATE_BLOCKS)) -> list[str]:
    """Flat column list for the named covariate blocks."""
    return [c for b in blocks for c in COVARIATE_BLOCKS[b]]


__all__ = ["CLUSTERS", "broad_sample", "COVARIATE_BLOCKS", "PERIO_EXPOSURES", "SYSTEMIC_CONDITIONS", "covariates", "load",
           "phq9", "questionnaire", "yes_no"]
