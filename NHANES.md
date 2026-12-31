# National Health and Nutrition Examination Survey (NHANES)

**Role:** complementary cross-cycle benchmark, not external validation of a common model.

## Exact releases

- Development source: [2017–March 2020 Pre-Pandemic](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2017-2020), including the [release notes](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/releasenotes.aspx?Cycle=2017-2020).
- Testing source: [August 2021–August 2023](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2021-2023), including the [release notes](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/releasenotes.aspx?Cycle=2021-2023).

Do not replace either cycle with older processed datasets, a 2017–2018-only release, or updated data from another cycle.

## Obtain eight XPT components per cycle

Open each official release's Demographics, Questionnaire, Examination and Laboratory data sections. Select the named component and click its **Data (XPT)** link; the Doc link gives its codebook. The links below identify the documentation for each exact component. The CSV manifest contains the corresponding component-list/download page for each file.

| Directory | Older-cycle file (codebook) | Later-cycle file (codebook) | Purpose |
| --- | --- | --- | --- |
| Demographics | [P_DEMO.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DEMO.htm) | [DEMO_L.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.htm) | Age, sex, audit race/ethnicity, interview/exam status, design fields |
| Questionnaire | [P_MCQ.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_MCQ.htm) | [MCQ_L.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/MCQ_L.htm) | Prior coronary heart disease outcome (MCQ160C) |
| Questionnaire | [P_SMQ.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_SMQ.htm) | [SMQ_L.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/SMQ_L.htm) | Smoking history (SMQ020) |
| Examination | [P_BMX.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BMX.htm) | [BMX_L.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BMX_L.htm) | Body mass index (BMXBMI) |
| Examination | [P_BPXO.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BPXO.htm) | [BPXO_L.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BPXO_L.htm) | Oscillometric systolic and diastolic readings |
| Laboratory | [P_GHB.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_GHB.htm) | [GHB_L.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/GHB_L.htm) | Glycated hemoglobin (LBXGH) |
| Laboratory | [P_HDL.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_HDL.htm) | [HDL_L.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/HDL_L.htm) | HDL cholesterol |
| Laboratory | [P_TCHOL.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_TCHOL.htm) | [TCHOL_L.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/TCHOL_L.htm) | Total cholesterol (LBXTC) |

Use these exact private paths:

- `NHANES/Downloaded/2017-March_2020_PrePandemic/<Directory>/<filename>`
- `NHANES/Downloaded/2021-August_2023/<Directory>/<filename>`

Do not rename XPT files or write converted CSVs over the originals. Compare all 16 source fingerprints in SOURCE_MANIFEST.csv. Additional candidate-era files (for example glucose, triglycerides, physical-activity or dietary components) are not part of the locked predictor panels and are not required for the final NHANES cohort pipeline.

## Cohort construction and verification

Join named components by the released respondent sequence number (SEQN) within each cycle, using the locked protocol. Do not use SEQN as a predictor or link to personally identifiable datasets. The task is a retrospective classification of observed self-reported prior coronary heart disease in adults aged at least 20, retaining valid yes/no codes and rejecting unknown or refused outcome responses.

The interview panel is age, sex and ever smoking. The examination panel adds BMI and systolic/diastolic blood pressure. Laboratory sensitivity adds HbA1c, HDL and total cholesterol on the same examination cohort. Race/ethnicity is retained for audit rather than modeling.

The corrected eligibility protocol uses RIDSTATR=2 and a positive reconciled MEC weight for the examination cohort. The original parser's extremely small nonzero placeholders (absolute value <1e-30) in the designated fields were normalized as specified by the corrected script. Do not interpret weight eligibility as survey-weighted modeling. The evaluation and intervals are unweighted and conditional on selected samples, not national prevalence or population estimates.

| Release | Interview rows (positives) | Exam rows (positives) |
| --- | ---: | ---: |
| 2017–March 2020 | 9,204 (423) | 8,518 (381) |
| August 2021–August 2023 | 7,773 (402) | 6,039 (322) |
| Total | 16,977 (825) | 14,557 (703) |

The later-cycle examination test cohort shares its 6,039 respondents with the interview test cohort; the panels are related, not independent validation samples. Preserve the cycle boundaries and identical examination rows for panel comparisons. Exact processing settings and split assignments are regenerated locally using the original scripts.

Read and follow the [NCHS Data User Agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html). The repository includes no respondent-level files, and researchers must not attempt identification or prohibited linkage. Cite both releases and the NCHS/CDC.
