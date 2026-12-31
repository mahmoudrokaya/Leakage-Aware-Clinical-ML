# LOCAL-193 — original retrospective clinical cohort

**Role:** supplementary methodological verification only, conducted separately from the locked public experiments.

## Source and authorized access

The original retrospective clinical source study is D. I. Hemdan (2022), *Materials Express*, 12(3), 518–526, [DOI 10.1166/mex.2022.2168](https://doi.org/10.1166/mex.2022.2168). The associated dataset is Rokaya and Hemdan (2025), *Medical Data1*, [Kaggle dataset version DOI 10.34740/KAGGLE/DSV/13825279](https://doi.org/10.34740/KAGGLE/DSV/13825279), [dataset landing page](https://www.kaggle.com/datasets/mahmoudrokaya/medical-data1).

The **exact original workbook used by LOCAL-V1** is not supplied in this repository. The Kaggle dataset version is a provenance reference; its correspondence to the final workbook has not been independently verified, and publicly available material may include the earlier augmented representation. Do not infer that the DOI supplies the exact original 193-row workbook.

To request access, contact the corresponding author Mahmoud Rokaya ([mahmoudrokaya@tu.edu.sa](mailto:mahmoudrokaya@tu.edu.sa)) with the intended research purpose, affiliation and requested exact LOCAL-V1 file. Access is subject to investigator and applicable institutional authorization, not guaranteed. If granted, obtain the original workbook through the approved mechanism and keep it in a private, access-controlled workspace.

## Required private input

| Item | Recorded value |
| --- | --- |
| Exact filename | `covid_clinical.xlsx` |
| Private relative path | `HFAGM/raw/covid_clinical.xlsx` |
| SHA-256 | `1019bcb1cee33495a86f6eff2565952cf24e3899388e776ba1925e27944924a7` |
| File size | 81,269 bytes |
| Cohort | 193 original rows, 55 source columns |
| Observed binary outcome | 93 adverse (deceased) and 100 favorable (recovered) |
| Primary panel | 50 retained predictors; 49 without gender; age/gender sensitivity panel has 2 |

The audited earlier original CSV `HFAGM/raw/covid_clinical.csv` is recorded in SOURCE_MANIFEST.csv for provenance and replay of earlier audits if separately authorized. It is **not** the exact input used for the final LOCAL-V1 verification. Do not use any previously balanced/preprocessed table or the earlier 6,000-row minor random augmentation. All 193 original records are used in the separate five-fold evaluation according to LOCAL-V1. Predictor-specific timing relative to a prospective index is insufficiently documented; this is retrospective workflow verification, not prospective deployment or external validation of the public models.

## Ethics and redistribution boundary

The original published study documented Saudi Ministry of Health IRB HAP-02-T-067, approval 536. The investigating coauthor confirmed secondary use, and personal identifying information was excluded. The LOCAL-V1 report records that public release was not authorized by that run; a documented consent waiver or blanket participant-level redistribution permission is not asserted. Public availability of a related dataset citation or authorship does not itself authorize release of the exact original records.

Do not publish the workbook, local derivatives, row-level predictions or identifying information. Review local subgroup aggregates for disclosure risk under applicable authorization before releasing them. If exact authorized access cannot be obtained, report that only the public-source experiments were reproduced; use the permitted aggregate LOCAL findings for evidence inspection. Do not substitute synthetic records or claim local replication.
