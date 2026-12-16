memoperio v1.0.0 - first public release.

- Survey-weighted, design-based association matrix (one logistic model per exposure-outcome pair) with
  Benjamini-Hochberg q values, sparse-cell and separation guards.
- Specificity read-outs: group summaries, two-way additive decomposition (row effects, excess ORs), exact
  permutation comparison of exposure groups (descriptive).
- Adjustment-set multiverse and latent-frailty simulator; CLI (`memoperio matrix | specificity | simulate`).
- NHANES 2009-2014 analysis (n = 10,621 dentate adults 30+; 6 periodontal and 18 systemic conditions) with
  selection check; results in `results/`, technical note attached.

Design idea from Chaffee, Bashir, Baumeister and Nascimento, J Dent Res 2026 (doi:10.1177/00220345261504706);
independent code, not affiliated with or endorsed by the authors. Research and education use only; not a medical device.
