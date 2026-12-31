# HRS — RAND HRS Longitudinal File 2022, V1

**Role:** primary longitudinal population-health evaluation.

## Exact release and how to acquire it

The completed analysis retained the audited **RAND HRS Longitudinal File 1992–2022 V1, released May 2025**. The provider's current product may be V2; that is not the locked release.

1. Visit the [RAND HRS archived data products](https://hrsdata.isr.umich.edu/data-products/rand-hrs-archived-data-products).
2. Register or log in through HRS and accept the [applicable conditions of use](https://hrsdata.isr.umich.edu/data-products/conditions-of-use). Do not share credentials.
3. Choose the archived **1992–2022 (V1), May 2025**, longitudinal product and its Stata distribution, not a Fat File, a detailed imputation-only file or V2.
4. Extract the Stata data file and obtain the corresponding V1 documentation from the archive. The recorded codebook link is [V1 documentation](https://hrsdata.isr.umich.edu/sites/default/files/documentation/other/1746818083/randhrs1992_2022v1.pdf); if unavailable, navigate via the archived product page.
5. Preserve the original files and verify their fingerprints. The archive ZIP itself is optional once its extracted source has been verified.

| Filename | Private relative location | Use |
| --- | --- | --- |
| `randhrs1992_2022v1.dta` | `HRS/raw/` | Native Stata source (required) |
| `randhrs1992_2022v1.pdf` | `HRS/raw/` | Version-matched documentation (required for the documented audit) |
| `randhrs1992_2022v1_STATA.zip` | `HRS/raw/` | Optional original downloaded archive |

See SOURCE_MANIFEST.csv for exact sizes and SHA-256 fingerprints.

## Cohort and information boundaries

The locked cohort has 138,607 eligible person-waves, from 27,009 participants, and 5,632 positive labels. The task is next observed self-reported heart disease among eligible older adults without previous reported disease, using age at least 50, self-interview and 12–36 month observed follow-up rules. The available interview/label month is a proxy for chronology; it is not an independently verified time of incident clinical diagnosis. The participant/group and temporal boundaries are applied jointly, purging incompatible observations.

The baseline predictor panel is age, BMI, hypertension, diabetes, stroke, arthritis, CES-D and sex. Race is audit-only; identifiers, wave/time fields, the future label and any dispute/control fields are not predictors. Use the original Code branch for exact variable-wave names, categorical code reconciliation, panel construction, and temporal/group partitioning.

| Locked outer role | Records | Positives |
| --- | ---: | ---: |
| Fitting | 63,595 | 2,558 |
| Calibration | 21,479 | 872 |
| Test | 3,792 | 173 |
| Purged | 49,741 | 2,029 |

The locked test includes 2,209 unique participants. Counts are eligibility-dependent and refer to person-waves, not distinct patients unless stated.

## Access and safeguards

Consult the [HRS conditions of use](https://hrsdata.isr.umich.edu/data-products/conditions-of-use), including replication, citation, confidentiality and required acknowledgements. HRS policy specifically addresses LLMs/AI tools: use of person-level data with LLMs or automatic AI indexing is not permitted; use of public codebooks/metadata and code-writing or aggregate analytic output without microdata is described in the [AI and LLM Use Policy](https://hrsdata.isr.umich.edu/data-products/ai-llm-use-policy). Reproduce the original conventional local statistical/ML workflow only within the provider's terms; contact HRS if clarification is needed.

Do not place the HRS data or its row-level derivatives in the repository. Do not substitute V2: later-version use requires a documented re-audit and a distinct protocol. Cite and acknowledge HRS per its conditions, including the University of Michigan, National Institute on Aging support (U01AG009740) and any required early-release language for V1.
