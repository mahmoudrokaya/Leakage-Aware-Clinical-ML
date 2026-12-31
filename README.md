# An Auditable and Leakage-Aware Framework for Evaluating Predictive Reliability and Subgroup Fairness in Clinical Machine Learning

**Authors:** Mahmoud Rokaya, Ashraf Alyanbaawi, Dalia I. Hemdan, Ibrahim Gad, and El-Sayed Atlam

This repository documents the experiments supporting a clinical machine learning study on auditable evaluation, leakage prevention, predictive reliability, and subgroup fairness. The framework isolates training-dependent operations, uses matched comparisons to evaluate invalid information challenges and admissible interventions, and interprets claims according to the evidence available.

## Repository organization

Use the GitHub branch selector to navigate the four branches.

| Branch | Purpose |
| --- | --- |
| `main` | Study overview, citation metadata, reproducibility instructions, observed environment, and release guidance |
| `Code` | Original experimental scripts and shareable configurations |
| `Results` | Reviewed aggregate reports and analytical evidence from the executed experiments |
| `Data` | Dataset acquisition guide, source inventory, expected file paths and SHA-256 fingerprints (**documentation only**) |

The branch names are case-sensitive. No raw participant-level dataset is distributed through this repository. The `Data` branch explains how to obtain the public sources and how to request authorized access to the exact original local verification cohort.

## Scientific roles and evaluation design

| Source | Role | Evaluation context | Eligible observations |
| --- | --- | --- | ---: |
| HRS | Primary | Retrospective, participant-disjoint temporal evaluation of next observed reported heart disease | 138,607 person-waves (27,009 participants) |
| UCI Heart Disease | Primary | Four leave-one-hospital-out retrospective classifications | 918 records |
| NHANES | Complementary benchmark | Earlier-cycle development and later-cycle testing | 16,977 interview and 14,557 examination-panel records |
| LOCAL-193 | Supplementary verification | Separate five-fold retrospective original-cohort evaluation | 193 records |

NHANES examination and interview panels overlap and are not independent replications. UCI observed record-pattern groups are not verified patient identifiers. HRS estimates are conditional on observed follow-up. The four sources have different outcomes; they are not pooled to train or externally validate one common clinical predictor. LOCAL-193 uses the original unaugmented records, not the earlier 6,000-row augmentation.

## Main methodological components

- Audit the source release, cohort eligibility, locked information boundaries, and fitting-only transformations.
- Compare natural-distribution reference models with deliberately invalid information challenges and matched, training-only balancing interventions.
- Assess discrimination, calibration, decisions and subgroup disparities under locked thresholds and partitions.
- Combine operational and frozen-reference integrity checks, distinguishing detectable designed faults from undocumented faults.
- Evaluate claim-specific evidence without treating strong predictive scores as compensation for failed or unresolved methodological conditions.

The computational evidence does not demonstrate prospective clinical prediction validity, fairness equivalence, or clinical benefit. Deliberately contaminated models are negative controls, never candidates for clinical use.

## Reproduce or inspect the study

1. Read [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md).
2. Switch to the `Data` branch; follow its README and dataset-specific access guides. Verify the exact input fingerprints before running code.
3. Switch to the `Code` branch and obtain the original scripts and configurations, then prepare a private working directory and the recorded environment in [requirements-observed.txt](requirements-observed.txt).
4. Execute the stages in their documented order without changing held-out roles, seeds, or locked predictor panels. The local verification is a separate, authorization-dependent stage.
5. Switch to the `Results` branch to compare results against the reviewed aggregate reports. Never use those test outputs to tune a new reference.

Users who cannot obtain the authorized local workbook can still follow the public-source reproduction path and inspect the aggregate local verification evidence; that is not a replication of the local cohort.

## Citation and contact

Use [CITATION.cff](CITATION.cff). Cite the original data providers listed in the Data branch and the study's final published citation when available. Record the specific branch commit hashes used for a reproduction. No article DOI or repository DOI is asserted here before assignment.

Corresponding author: Mahmoud Rokaya, Taif University, Saudi Arabia — [mahmoudrokaya@tu.edu.sa](mailto:mahmoudrokaya@tu.edu.sa).

Please consult [LICENSE_NOTICE.md](LICENSE_NOTICE.md) for code/documentation rights and third-party data conditions. The repository is a research evidence package, not a clinically validated device or clinical decision-support service.
