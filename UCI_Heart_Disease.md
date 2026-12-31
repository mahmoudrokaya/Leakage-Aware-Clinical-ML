# UCI Heart Disease

**Role:** primary cross-site retrospective diagnostic classification.

## Obtain the original site files

1. Visit the [official UCI dataset 45 page](https://archive.ics.uci.edu/dataset/45/heart%2Bdisease) ([DOI](https://doi.org/10.24432/C52P4X)).
2. Use the provider's dataset download/archive and file listing. Locate the **four processed site files** and the original `heart-disease.names` documentation. The original UCI archive may also be accessible via its [legacy file directory](https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/); use the dataset landing page if that older route does not resolve.
3. Extract the following five files without modifying line endings, delimiters or data values. Retain their exact names and verify the manifest hashes.

| Filename | Site or content |
| --- | --- |
| `processed.cleveland.data` | Cleveland |
| `processed.hungarian.data` | Hungary |
| `processed.switzerland.data` | Switzerland |
| `processed.va.data` | VA Long Beach |
| `heart-disease.names` | Original documentation |

Place all five under `UCI Heart Disease Data/heart+disease/` in the private data root. Do not substitute a pooled CSV, a cleaned web mirror, the raw unprocessed site files or a convenience API that omits the original site distinctions. If the official archive no longer supplies the exact processed files, request the matching version from the provider rather than silently adapting an alternative.

## Cohort and task

The original file records sum to 920 (303 Cleveland, 294 Hungary, 123 Switzerland, 200 VA Long Beach); the locked cohort contains 918 records after the recorded duplicate-handling rules. The label uses the recorded disease-status target (0 = absence; values 1–4 = presence), with missing-value handling and eligibility performed by the locked scripts. The common diagnostic panel uses age, sex, cp, trestbps, fbs, restecg, thalach, exang and oldpeak. Reduced and expanded panels are tested separately using the same test rows.

Each hospital is held out once, using the other sites for development. The observed record-pattern grouping is not a verified cross-hospital patient identity and the data do not establish prospective timing of the diagnostic predictors.

| Held-out site | Locked test records | Positive labels |
| --- | ---: | ---: |
| Cleveland | 303 | 139 |
| Hungary | 293 | 106 |
| Switzerland | 123 | 115 |
| VA Long Beach | 199 | 148 |

## Rights and citation

The [UCI provider page](https://archive.ics.uci.edu/dataset/45/heart%2Bdisease) currently identifies the dataset license as CC BY 4.0. Cite Janosi, Steinbrunn, Pfisterer and Detrano (1989), Heart Disease [Dataset], UCI Machine Learning Repository, DOI 10.24432/C52P4X. We intentionally redistribute none of its records in this repository.
