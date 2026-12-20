# memoperio

[![tests](https://github.com/Decadentry/memoperio/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/memoperio/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25460137.svg)](https://doi.org/10.5281/zenodo.25460137)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue)

**Many-exposure, many-outcome (MEMO) association matrices to check whether periodontal-systemic associations are
specific**, following the design idea of Chaffee, Bashir, Baumeister and Nascimento, *Periodontal Disease
Associations in a Many-Exposure, Many-Outcome Study*, *J Dent Res* 2026,
[doi:10.1177/00220345261504706](https://doi.org/10.1177/00220345261504706), and applied to public NHANES 2009-2014
data.

> **Research and education use only.** Not a medical device and not for individual diagnosis or treatment
> decisions. memoperio is independent work; it is not affiliated with or endorsed by the authors of the source
> paper. It does not use the PATH Study data analysed in the paper.

## Why
Single-exposure, single-outcome studies report that periodontitis "is associated with" diabetes, cardiovascular
disease and many other conditions. Chaffee et al. fitted 526 survey-weighted models (24 exposures x 23 incident
outcomes, PATH Study) and found that most diseases predict the incidence of most other diseases: 80% of adjusted odds ratios were
above 1, and periodontal exposures (median OR 1.33) looked like non-periodontal ones (1.32). Their conclusion:
single periodontal-systemic associations should be read against this general background.

memoperio turns that design into a reusable, tested tool and adds three things the abstract-level design does not
give: (1) a **formal specificity test** (is a group of exposures stronger or weaker than the rest, beyond the
general pattern?), (2) **excess associations** for single cells after the general pattern is removed, and
(3) an **adjustment-set multiverse** and a **latent-frailty simulation** that show how much of the background
pattern shared, unmeasured health and reporting factors can create.

## What it does
- `association_matrix`: one logistic model per exposure-outcome pair with survey weights and a design-based
  (stratified PSU linearisation) variance, t-based CIs with PSU - strata degrees of freedom, Benjamini-Hochberg
  q values, per-cell sample sizes and a guard for sparse cells and separating indicator covariates.
- `group_summary`: median OR (Q1, Q3), % positive, % p < 0.05 (positive / inverse), % FDR-significant, by group.
- `additive_effects`: inverse-variance weighted two-way model `log OR_ij = mu + a_i + b_j + e_ij`. The row effect
  `a_i` says how strongly exposure *i* is associated with conditions in general; the residual is the **excess OR** of a cell.
- `group_permutation`: difference in mean row effect between a group (e.g. periodontal exposures) and the other
  exposures, with an exact permutation p value over all group assignments (Monte Carlo when there are too many);
  descriptive, because it treats the estimated row effects as fixed and exchangeable.
- `multiverse`: every subset of optional covariate blocks on a common sample ("vibration of effects").
- `simulate`: populations with a shared latent frailty and no causal links between conditions, optionally with
  one planted causal edge and a noisy frailty proxy (an analogue of self-rated health).
- `memoperio.nhanes`: an NHANES 2009-2014 analysis file (6 periodontal exposures, 18 systemic conditions,
  9 covariate blocks); `scripts/download_nhanes.py` fetches the public files (never redistributed).

## Quickstart
```bash
pip install "memoperio @ git+https://github.com/Decadentry/memoperio@v1.0.0"
memoperio simulate --n 5000 --conditions 12 --loading 0.8      # no causal links, yet most ORs > 1
```
```python
from memoperio import simulate, association_matrix, additive_effects, group_permutation, group_summary
d = simulate(n=5000, n_conditions=10, loading=0.8, seed=1)
cs = [f"c{j}" for j in range(10)]
t = association_matrix(d, cs, cs, covariates=["age_z", "male"], min_cases=5)
print(group_summary(t, {c: ("group" if c in ("c0", "c1") else "other") for c in cs}))
add = additive_effects(t)
print(group_permutation(add["row"], ["c0", "c1"]))
```
CLI on your own CSV (0/1 condition columns, numeric covariates, optional survey design columns):
```bash
memoperio matrix data.csv --exposures gum,diab,chd --outcomes diab,chd,stroke --covariates age,male \
    --weight w --psu psu --strata strata --out table.csv
memoperio specificity table.csv --group gum
```
Reproduce the NHANES analysis (about 7 minutes on 2 CPU cores):
```bash
git clone https://github.com/Decadentry/memoperio && cd memoperio
pip install -e ".[nhanes,experiments,dev]"
python scripts/download_nhanes.py && python experiments/run_nhanes.py
```

## Results on NHANES 2009-2014 (dentate adults 30+, n = 10,621, survey-weighted)
These are **cross-sectional associations between prevalent conditions**, not prediction of incident disease.
Exposures: 4 self-reported periodontal items (think you might have gum disease; told you lost bone around teeth;
teeth became loose on their own; ever had gum treatment such as scaling and root planing), 2 clinical exposures
from the full-mouth exam (CDC/AAP moderate-or-severe, severe), and 18 systemic conditions (self-reported
diagnoses; depression = PHQ-9 >= 10). Outcomes: the 18 systemic conditions. 414 models (self-pairs excluded);
392 estimable (22 sparse cells involving liver disease, emphysema, angina, kidney disease or other rare cardiac
conditions are reported as not estimable). Full adjustment: age (+ squared), sex, race/ethnicity, education,
income-to-poverty ratio, BMI, smoking, health insurance and self-rated general health. Source:
`results/e1_matrix.json`, `results/e1_matrix.csv`.

| Exposure group (full adjustment) | models | median OR (Q1-Q3) | OR > 1 | p < 0.05 (positive / inverse) | FDR q < 0.05 and positive |
|---|---|---|---|---|---|
| all | 392 | 1.33 (1.10-1.84) | 85.2% | 42.1% / 2.0% | 37.8% |
| periodontal, self-report (4) | 72 | 1.16 (1.06-1.33) | 81.9% | 27.8% / 0% | 22.2% |
| periodontal, clinical exam (2) | 36 | 0.95 (0.75-1.24) | 41.7% | 5.6% / 22.2% | 5.6% |
| systemic (18) | 284 | 1.50 (1.20-2.03) | 91.5% | 50.4% / 0% | 45.8% |
| *Chaffee et al. (PATH, prospective, incident outcomes; 24 exposures)* | *526* | *periodontal 1.33 (1.16-1.54); systemic 1.32 (1.05-1.79)* | *80%* | *25% (134 positive / 2 inverse)* | *10%* |

Adjustment ladder (all exposures): median OR 1.79 with age, sex and race only, 1.51 after adding SES, smoking,
BMI and insurance, 1.33 after adding self-rated health; FDR-positive 65.8% -> 51.0% -> 37.8%. Self-rated health
may itself be a consequence of the conditions, so the middle model (no self-rated health) is an equally reasonable
headline. Dropping the 84 pairs within the same organ cluster (for example heart attack -> angina) lowers the
overall figures (308 models: median OR 1.26, 81.5% positive, 29.2% FDR-positive; systemic 36.0%) but leaves the
periodontal rows unchanged. 306 of the 392 cells are mirror pairs (i -> j and j -> i), so the percentages are
descriptive, not counts of independent findings.

**Specificity** (`results/e2_specificity.json`, full adjustment). In the two-way additive model the typical OR is
1.58. Periodontal exposures are *weaker* general correlates than the systemic conditions: their mean row effect is
0.43 log-OR units below the other exposures (exact permutation p < 0.001 over all 134,596 ways to pick 6 of 24
exposures). This is driven mostly by the two clinical rows (-0.57, p = 0.004); for the self-report items alone the
difference is -0.27 (p = 0.077), and -0.11 (p = 0.25) after removing within-cluster pairs
(`e1_matrix.json` -> `no_cluster_permutation`). The permutation test treats the 24 estimated row effects as fixed
and exchangeable (they are not: the two clinical rows are nested, and exposure groups differ in how they were
measured), so read it as descriptive. Across outcomes, the periodontal ORs sit at a median 28th percentile among
the 24 exposures. The largest positive excess for a periodontal cell is CDC/AAP moderate-or-severe periodontitis
with diabetes (OR 1.32, 95% CI 1.14-1.54; excess OR 1.32, z = 3.7), followed by loose teeth with depression
(excess OR 1.47, z = 3.3). The excess z uses the cell SE only and 25.8% of all cells have |z| > 1.96 (14.6% without
within-cluster pairs), so the additive model is a coarse background: treat excess z as a ranking, not a test.

**Selection and the clinical rows** (`results/e0_cohort.json`). Of 14,556 MEC-examined adults aged 30+, 3,935 are
not in the analysis file: 2,863 without a usable full-mouth periodontal exam, 1,050 edentulous, 22 not
classifiable. They are older (weighted mean age 59.3 vs 50.8) and sicker (heart failure 7.5% vs 1.8%, coronary
heart disease 9.3% vs 2.6%, diabetes 17.8% vs 9.6%, arthritis 43.5% vs 25.8%). Clinical CDC/AAP periodontitis had
*inverse* adjusted associations with several self-reported diagnoses (severe: arthritis OR 0.61, 0.49-0.76; high
cholesterol 0.63, 0.49-0.80; asthma 0.56, 0.39-0.82; depression 0.65, 0.46-0.91), already with demographic
adjustment only (16.7% inverse at p < 0.05). We did not test the cause. Plausible explanations are selection
(conditioning on being dentate and exam-eligible, both downstream of disease) and differences in how the exposure
was measured (examiner vs self-report of a diagnosis). Sensitivity: in the full 30+ sample (n = 14,556) the four
self-report periodontal items still have a median OR of 1.15 (1.01-1.28) against 1.44 (1.20-1.88) for systemic
exposures, row-effect difference -0.33 (exact p = 0.005).

**Adjustment multiverse** (`results/e3_multiverse.json`; base age + sex, 7 optional blocks = 128 models per pair,
outcomes coronary heart disease, heart attack, stroke, diabetes). Self-rated health moved the log OR most (median
shift -0.15; every other block within +/-0.03). Median share of the 128 models with p < 0.05: systemic exposures
100%, self-reported periodontal 3%, clinical periodontal 6%. Periodontal pairs significant in every specification:
gum disease with coronary heart disease (OR 1.55-1.98) and with diabetes (1.27-1.72), CDC/AAP moderate-or-severe
with diabetes (1.21-1.74); loose teeth with diabetes in 95% of specifications.

**Latent-frailty simulation** (`results/e5_simulation.json`; n = 10,000, 20 conditions, no causal links between
conditions). Equal loadings of 0.4 give a median OR of 1.17 (below NHANES), 0.8 gives 1.67 (above NHANES, median
1.33 after full adjustment), heterogeneous loadings 0.2-1.4 give 1.50. With loading 0.4, 94% of ORs were above 1
and 52% FDR-significant; at 0.8, 100% and 99%. Adjusting for a proxy correlated 0.6 with the frailty lowered the
FDR-positive share to 8% at loading 0.4 but only to 96% at 0.8. A planted causal edge (true OR 1.3; 20 replicates
per scenario) was FDR-significant in 85% / 100% / 90% of runs (loading 0.4 / 0.8 / heterogeneous), while a median
49% / 100% / 82% of the null cells were too. Its excess z exceeded 1.96 in 50% / 35% / 40% of runs versus a median
3.6% / 2.5% / 9.8% of null cells. FDR control does not separate causal from shared-frailty associations; the excess
association helps only modestly, and less when loadings differ between conditions.

![matrix](docs/figures/matrix_strip.png)

## How this compares with the source paper
- **Consistent in the main pattern**: most conditions are positively associated with most others (85% of ORs > 1
  vs 80% in PATH), so single periodontal-systemic associations need this background for interpretation.
- **Differs**: here the periodontal exposures are *weaker* than the systemic ones (the paper found them similar),
  mainly because of the clinical exam rows; associations are larger and more often significant (37.8% vs 10%
  FDR-positive). Likely contributors: cross-sectional prevalent conditions instead of incident outcomes, different
  exposure items (no gum-bleeding item in NHANES 2009-2014; OHQ835 asks whether you *think* you might have gum
  disease; clinical exam exposures added), the dentate, exam-eligible sample, and different covariates (no alcohol,
  physical activity, cannabis, e-cigarette, other combustible or smokeless tobacco terms; added age squared and
  missing-value indicators for income and BMI).
- **Extends**: specificity test with exact permutation, excess-OR cells, selection check, adjustment multiverse,
  simulation, and an open implementation that runs on any survey or cohort CSV.

## Limitations
Cross-sectional; self-reported diagnoses (except depression and the clinical periodontal exposures); dentate,
exam-eligible sample with MEC weights (not re-weighted for selection); complete-case analysis per model
(median-imputed income and BMI with missing indicators); rows subset rather than analysed as a survey domain;
22 sparse cells not estimable; MCQ220 cancer includes skin cancer; the additive model ignores the correlation
between cells and its excess z is approximate; the permutation test ignores the sampling error of the row effects;
the simulation uses one latent factor and logistic links. Nothing here is causal.

**Formal tests of periodontal rows against the background.** The source study reported its many-exposure comparisons descriptively and did not formally test periodontal rows against the other rows. The specificity analysis here (row effects, exact permutation test, excess-OR cells) is such a formal test, so two caveats apply when reading it: (a) several conditions are closely related (for example heart attack and stroke, or the four clinical periodontal exposures), so rows and cells are not independent, and (b) self-reported conditions are measured imprecisely, which can blur or shift row effects. Read the permutation p-values and excess-OR cells as descriptive checks under these caveats, not as confirmatory evidence.

## How to cite
Please cite the software (version 1.0.1 DOI [10.5281/zenodo.25460137](https://doi.org/10.5281/zenodo.25460137); all versions [10.5281/zenodo.25395143](https://doi.org/10.5281/zenodo.25395143)) and the source paper:
Chaffee BW, Bashir NZ, Baumeister SE, Nascimento GG. Periodontal Disease Associations in a Many-Exposure,
Many-Outcome Study. J Dent Res. 2026. doi:10.1177/00220345261504706.
A short technical note is in `docs/technical_note.pdf` and on Zenodo (v1.0.1): [10.5281/zenodo.25460153](https://doi.org/10.5281/zenodo.25460153).

## Acknowledgements
Design idea from Chaffee et al. (2026). NHANES data: National Center for Health Statistics, CDC (public domain).
CDC/AAP case definitions via [acesperio](https://github.com/Decadentry/acesperio).

## Licence
MIT, (c) 2026 Hossein Boustani Hezarani / Decadentry.
