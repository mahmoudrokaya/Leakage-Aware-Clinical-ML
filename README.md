# Supplementary Material — Appendices A–E

**Study:** An Auditable and Leakage-Aware Framework for Evaluating Predictive Reliability and Subgroup Fairness in Clinical Machine Learning

**Authors:** Mahmoud Rokaya, Ashraf Alyanbaawi, Dalia I. Hemdan, Ibrahim Gad, and El-Sayed Atlam

This branch contains the consolidated methodological and experimental appendices supporting the manuscript. It complements the main article by providing the detailed mathematical formulations, experimental specifications and supplementary evidence that are not reproduced in the main text.

## Files in this branch

| File | Description |
| --- | --- |
| [IMU_Supplementary_Material_Appendices_A-E.docx](IMU_Supplementary_Material_Appendices_A-E.docx) | The consolidated supplementary document: 26 pages in the supplied layout, 88 native Microsoft Word equation objects and 25 editable tables (A1–A2, B1–B2, C1, D1–D2 and E1–E18). |
| `README.md` | This guide to the supplementary document, its contents and its links to the study's other repository branches. |

The Word document uses appendix-specific equation and table numbering and retains the reference numbering of the manuscript. The reported page count may vary slightly with the document viewer or installed fonts.

## Contents of the supplementary document

| Appendix | Title | Coverage |
| --- | --- | --- |
| A | Cohorts, information boundaries, and predictor panels | Cohort construction, dataset roles, eligibility and temporal restrictions, record-group separation, locked partitions, predictor panels and sensitivity conditions. |
| B | Learning, preprocessing, and class balancing | Learning-partition-only preprocessing, conventional classifiers, hyperparameter search spaces, natural-distribution training, training-only balancing, and fixed versus retuned comparisons. |
| C | Prediction, fairness, and statistical uncertainty | Probability calibration, decision thresholds, predictive performance measures, demographic subgroup metrics, matched comparisons, uncertainty intervals and parity-distance changes. |
| D | Controlled challenges, integrity detector, and reproducibility | Intentionally invalid information-boundary challenges, operational and frozen-reference integrity checks, claim-specific evidence states, detector coverage, experimental traceability, environment and ethics. |
| E | Supplementary Results | Detailed aggregate experimental results, selected configurations, evidence inventory and the integrated predictive-reliability/subgroup-fairness analysis. |

### Appendix E — supplementary table index

| Section | Content | Tables | Experimental stage |
| --- | --- | --- | --- |
| E.1 | Natural-distribution reference models | E1 | E02 |
| E.2 | Threshold-dependent reference behavior | E2 | E02 |
| E.3 | Deliberately invalid information challenges and valid balancing | E3–E4 | E03–E04 |
| E.4 | Decision consequences of valid balancing | E5 | E04 |
| E.5 | Subgroup support and absolute decision behavior | E6 | E05A |
| E.6 | Subgroup support in the cross-cycle benchmark | E7 | E05A |
| E.7 | Race/ethnicity contrasts and demographic-exclusion sensitivity | E8–E9 | E05A–E05B |
| E.8 | Predictor-panel and eligibility sensitivity | E10–E11 | E06 |
| E.9 | Designed fault detection | E12 | E07 |
| E.10 | Original local cohort verification | E13–E14 | LOCAL |
| E.11 | Selected configurations and complete evidence inventory | E15–E16 | LOCK, E01–E07, LOCAL |
| E.12 | Integrated class-balancing and fairness comparisons | E17–E18 | E04 and E05A |

Tables E17 and E18 integrate the completed class-balancing and subgroup-fairness experiments. Their values are derived from matched aggregate reports (`E04/05_Paired_Delta_Intervals.csv` and `E05A/03_Fairness_Contrasts.csv`); they do not represent a new model-training experiment. Appendix C describes the eligibility, metric-specific parity references and numerical comparison rule. Unsupported, undefined or degenerate contrasts must not be treated as evidence of fairness. The directions are descriptive, rather than independent model-level observations or formal tests of fairness improvement.

## Repository organization

Use the branch selector or the links below. Branch names are case-sensitive.

| Branch | Purpose |
| --- | --- |
| [main](https://github.com/mahmoudrokaya/Leakage-Aware-Clinical-ML/tree/main) | Study overview, citation information, availability and reproducibility documentation. |
| [Code](https://github.com/mahmoudrokaya/Leakage-Aware-Clinical-ML/tree/Code) | Original experimental scripts and shareable configurations. |
| [Results](https://github.com/mahmoudrokaya/Leakage-Aware-Clinical-ML/tree/Results) | Disclosure-reviewed aggregate experimental reports and evidence. |
| [Data](https://github.com/mahmoudrokaya/Leakage-Aware-Clinical-ML/tree/Data) | Dataset acquisition and access guides, provenance details and source fingerprints; no participant-level data. |
| [Appendices](https://github.com/mahmoudrokaya/Leakage-Aware-Clinical-ML/tree/Appendices) | Consolidated methodological and supplementary experimental appendices (this branch). |

## How to use the appendices

1. Begin with the manuscript and the overview on the `main` branch.
2. Consult Appendices A and B to understand source-specific cohort definitions, locked partitions, learning procedures and implementation settings.
3. Consult Appendices C and D for metric definitions, statistical interpretation, controlled challenges, and audit logic.
4. Use Appendix E to locate the numerical findings and their original experimental report names. Table E16 identifies the underlying 68 supplied aggregate reports (58 public-stage reports and 10 local-stage reports). The stage/file paths in the table captions identify the original report inventory; use the `Results` branch to locate the corresponding shareable reports.
5. Follow the source-acquisition instructions in the `Data` branch and experimental scripts in `Code` for reproduction, subject to provider conditions and institutional authorization.

The four data sources have different scientific roles. HRS and UCI Heart Disease are the primary evaluation sources; NHANES is a complementary cross-cycle benchmark, and LOCAL-193 is supplementary retrospective verification. The local experiments use the original 193 records rather than the earlier randomly augmented representation. They do not establish independent prospective clinical validation.

## Data protection and interpretation

This branch distributes documentation and aggregate results only, not raw clinical records, participant-level predictions, private split manifests, or fitted model objects. Public data access is governed by each provider's terms, and access to the exact local workbook remains subject to applicable authorization. The deliberately contaminated models are methodological challenge cases, not clinically usable predictors. Strong discrimination or an operational audit pass alone does not establish prospective clinical validity, fairness equivalence or clinical benefit.

## Versioning and citation

- [Research repository](https://github.com/mahmoudrokaya/Leakage-Aware-Clinical-ML)
- [Existing release v1.0.0](https://github.com/mahmoudrokaya/Leakage-Aware-Clinical-ML/releases/tag/v1.0.0)
- [Existing archived release DOI: 10.5281/zenodo.25849904](https://doi.org/10.5281/zenodo.25849904)

Cite the manuscript when available and the repository release used in the analysis. Record the commit SHA of the `Appendices` branch and the corresponding `Code`, `Results` and `Data` commit SHAs. The existing DOI identifies the previously issued release; this branch should not be assumed to be contained in that archive merely because it has been added to the GitHub repository. A subsequent versioned archive should explicitly include the supplementary file and, where appropriate, the other reviewed branch contents.

**Integrity check:** SHA-256 of the supplied consolidated Word document:

```text
66dc3efa6d582a7eed9035221834483ddc5b23fb9b00aeecf5c01b8ebacd4419
```

If the document is revised, record its new fingerprint and the associated commit or release.
