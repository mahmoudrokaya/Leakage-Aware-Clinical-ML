# Reproducing the experimental workflow

## 1. Set up a private workspace

The experiments were executed under Windows with Python 3.10.11 and the package versions recorded in `requirements-observed.txt`. The list records the direct packages reported by the experimental stages; it is not a complete transitive dependency lock or a guarantee of portability. Validate your installation against the stage environment summaries.

Example (PowerShell; run in a private work directory):

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-observed.txt
.\.venv\Scripts\python.exe --version
```

Confirm Python 3.10.11 and the recorded package versions. Original scripts may have study-specific Windows paths; consult their configuration/help and set the private project root without editing cohort definitions, seeds, or locked settings. The following layout mirrors the original analysis structure; it is not a public repository folder structure.

```text
PrivateStudyWorkspace/
  Code/        # original scripts from the Code branch
  Data/        # acquired sources (see Data branch manifest); never commit
  Results/     # local output; export only approved Share_Reports
```

Prefer storing protected data outside any directory exposed to an AI/LLM or automatic editor indexing tool; disable such features for private data. In particular read the [HRS AI/LLM use policy](https://hrsdata.isr.umich.edu/data-products/ai-llm-use-policy) and [HRS conditions of use](https://hrsdata.isr.umich.edu/data-products/conditions-of-use). Use the original local conventional statistical and machine-learning workflow subject to those terms; if there is uncertainty about the permitted scope of tools, clarify with the provider before running.

## 2. Verify and lock the dataset inputs

Use the Data branch's `SOURCE_MANIFEST.csv`, `public_sources.sha256`, and access documentation. Confirm SHA-256 and sizes of the acquired files and preserve the original bytes. A changed release or hash is a different input and requires new provenance checks, a documented amendment, and independent re-auditing before comparison.

Run the original provenance/integrity audit, candidate cohort construction (including the corrected NHANES examination eligibility), and final public-cohort/protocol lock. The public lock is `06B-v1` and uses base seed `20261229`. Its reference manifest fingerprint is `7d71afd0aed85ab9687c7cbc578cf574200a557688ccc7e9161fbb176137bccb` (recorded by the original lock; not the hash of the new public source inventory). The lock verified 71 files locally. It withheld the local cohort from the public stages.

## 3. Execute the public scenarios

Use the corresponding original scripts in the Code branch, following each script's actual arguments and stage gates. The codes below identify the completed experimental scenarios, not invented command lines.

| Stage | Purpose | Evidence to inspect in Results |
| --- | --- | --- |
| LOCK | Freeze public cohorts, predictor panels, partitions, settings | Lock checks, protocol, aggregate split registry, lock summary |
| E01 | Structural and train-only preprocessing/control verification | Manifest verification, structural audit, preprocessing audit, control tests |
| E02 | Natural-distribution dummy, logistic regression, random forest and gradient boosting references | Inner validation, selected settings, test metrics, paired bootstrap |
| E03 | Deliberately invalid matched leakage challenges | Challenge protocol, realized contamination, matched AP/AUROC and intervals |
| E04 | Training-only weighting, ROS and SMOTENC; fixed and retuned configurations | Resampling audit, performance, matched deltas |
| E05A | Subgroup support and fairness for frozen reference/intervention predictions | Support, subgroup performance, fairness contrasts |
| E05B | Matched sensitivity to removing sex | Preprocessing audit, matched test/fairness changes |
| E06 | Predictor-panel and eligibility sensitivity; NHANES benchmark | Same-row panel contrasts, feature coverage, panel overlap |
| E07 | Designed operational and reference-state fault coverage | Case-level **designed test fixture** outcomes (only after disclosure review), fault summaries and confusion matrices |
| LOCAL | Separate authorized original-cohort verification | Aggregate split support, cross-fitted metrics, matched contrasts, subgroup diagnostics |

E03 and E07 are deliberately designed challenges; they do not authorize leakage in an admissible analysis. Preserve the original locked files, use disposable challenge fixtures, and retain valid/invalid distinctions. E05A evaluates existing predictions; do not reselect models from test results. Run LOCAL only when the exact authorized original workbook and the separate local protocol are available.

## 4. Analysis and uncertainty

- Use the ordered classifier grid and original train-only preprocessing; resampling and tuning are restricted to the active fitting set or inner training fold.
- Preserve the independent calibration role, natural calibration distribution, sigmoid eligibility rule (at least 30 observations per class), fixed 0.5 threshold and calibration-only Youden threshold.
- Preserve task-specific roles: HRS temporal/group split; four UCI site holdouts; NHANES cross-cycle holdouts for interview and examination panels; the separate LOCAL five-fold protocol.
- The discrimination measures are raw AUROC and non-interpolated average precision (AP); probability calibration and threshold-dependent decision metrics are recorded independently.
- Bootstrap settings: 2,000 group-based conditional replicates, 95% percentile intervals and at least 90% valid replicates; intervals condition on fitted models and the evaluation sample. Dependent comparisons are descriptive, not independent tests or fairness-equivalence evidence.
- SPD and DI apply to predicted favorable outcomes, whereas EOD compares adverse-outcome sensitivity. Respect subgroup support and degeneracy flags, fixed reference coding and thresholds.

## 5. Confirm reference evidence without releasing records

Review the aggregate LOCK, E01–E07 (including E05A/B), and separate LOCAL reports. For orientation:

| Reference check | Recorded result |
| --- | --- |
| Public lock | 71 files verified |
| E01 | 104 preprocessing/control contexts |
| E03 | 90 deliberately invalid trained challenge models |
| E04 | 126 logical balancing contrasts (95 unique intervention fits) |
| E07 | 346/346 observable faults detected by the combined audit; 56 undocumented violations missed; 0/84 clean controls flagged |
| LOCAL | 193 original rows, five outer folds, 45 final models, 1,737 cross-fitted prediction records retained privately |

For the integrated balancing/fairness synthesis in the manuscript, match the E05A intervention contrasts against their natural-distribution reference by task, split, classifier, threshold regime, demographic contrast (attribute, group and reference codes), and metric. Use only finite, supported, nondegenerate estimates on both sides. Compare absolute distance to 0 for SPD/EOD and 1 for DI (tolerance 1e-12). There are 2,052 logical matched metric-level contrasts, of which 900 Youden and 108 fixed-threshold comparisons are eligible. Under Youden, 533 moved closer, 360 farther, and 7 were unchanged. Among the 408 eligible Youden comparisons with a positive matched raw AP point change from E04, 144 moved farther from parity. These are descriptive contrasts, not independent model counts; the corresponding fairness-change paired intervals were not estimated.

If a source fingerprint, cohort count, role, reference model or reported stage gate differs, stop and investigate. Document numerical/library or platform differences; do not silently substitute data, reselect settings, or claim identical reproduction.

## 6. Publication boundary

Keep all input data, row/group identifiers, participant-level or cross-fitted predictions, local membership registries, private manifests and derived row-level datasets outside public Git-tracked directories. The Results branch is reserved for **disclosure-reviewed aggregate** reports produced in the original execution. Do not pass person-level HRS data to LLMs or AI-enabled editor indexing; the provider permits code-writing and aggregate output review without microdata. Review outputs under each provider's terms. If a local cohort is unavailable or a result is withheld for disclosure reasons, state the scope of the partial reproduction rather than substituting synthetic data.

The release should identify the actual Code, Results, Data and main commits (or explicitly archive each content set). A citation to a GitHub main-branch tag alone does not capture the other branches.
