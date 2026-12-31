# Dataset acquisition and provenance guide

**Documentation only — no data files are distributed in this branch.**

This guide documents the exact source releases used by the experimental study **An Auditable and Leakage-Aware Framework for Evaluating Predictive Reliability and Subgroup Fairness in Clinical Machine Learning**. Obtain each source from its official provider and observe its conditions. Do not use similarly named replacement datasets.

## Start here

| Dataset | Study role | Acquisition guide | Required public files |
| --- | --- | --- | ---: |
| HRS | Primary longitudinal evaluation | [HRS.md](HRS.md) | 2 (data and codebook) |
| UCI Heart Disease | Primary cross-site diagnostic classification | [UCI_Heart_Disease.md](UCI_Heart_Disease.md) | 5 (4 processed site files and codebook) |
| NHANES | Complementary cross-cycle benchmark | [NHANES.md](NHANES.md) | 16 (8 per cycle) |
| LOCAL-193 | Separate retrospective methodological verification | [LOCAL_193.md](LOCAL_193.md) | 0 public files; 1 authorized original workbook for LOCAL |

The original input fingerprints are recorded in [SOURCE_MANIFEST.csv](SOURCE_MANIFEST.csv). This inventory has 23 required public-reference files, one optional HRS download ZIP, the exact authorized original local workbook, and one historical local CSV used in the earlier source audit. It includes only release/filename/path/size/hash and access documentation, not participant records.

The [public_sources.sha256](public_sources.sha256) file verifies the 23 required public reference files. The original hashes came from the completed source audit, candidate cohort audit and corrected NHANES audit; the local workbook hash is also recorded by LOCAL-V1. They are not new provider checksums and do not prove clinical chronology or authenticity of missing metadata.

## 1. Prepare your private data root

Keep the acquired sources in a private location, outside Git-tracked directories and outside any directories accessed by unauthorized tools. The code's Data root is shown below; preserve the relative names including spaces and underscores.

```text
Data/                      # private local data directory; not this public branch
  HRS/raw/
  UCI Heart Disease Data/heart+disease/
  NHANES/Downloaded/
    2017-March_2020_PrePandemic/
      Demographics/
      Questionnaire/
      Examination/
      Laboratory/
    2021-August_2023/
      Demographics/
      Questionnaire/
      Examination/
      Laboratory/
  HFAGM/raw/               # only when local access has been authorized
```

## 2. Verify source identity before processing

Copy the manifest or checksum file (not data) to a safe documentation location. The working directory for the sample verification below is the private data root that contains `HRS/`, `UCI Heart Disease Data/` and `NHANES/`. Use the actual path of the downloaded manifest instead of the illustrative relative argument.

**Windows PowerShell** (public references only):

```powershell
$manifest = Import-Csv "C:\path\to\SOURCE_MANIFEST.csv"
$manifest | Where-Object stage_requirement -eq "PUBLIC_REFERENCE_REQUIRED" | ForEach-Object {
  $p = Join-Path (Get-Location) $_.local_relative_path
  if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
    throw "Missing required source: $($_.local_relative_path)"
  }
  $actual = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower()
  $size = (Get-Item -LiteralPath $p).Length
  if ($actual -ne $_.sha256 -or $size -ne [int64]$_.size_bytes) {
    throw "Source fingerprint mismatch: $($_.local_relative_path)"
  }
  Write-Output "PASS $($_.local_relative_path)"
}
```

**Linux/macOS** with GNU coreutils (from the private data root):

```bash
sha256sum -c /path/to/public_sources.sha256
```

On macOS without GNU coreutils, use `shasum -a 256 -c /path/to/public_sources.sha256`. For the separately authorized LOCAL workbook, compare its size and SHA-256 against its specific manifest row before running LOCAL-V1. If any check fails, do not replace the expected checksum or silently update the source: investigate the file version, archive extraction and encoding. A newer release must be treated as a protocol amendment and re-audited, not as an identical replication.

## 3. Scope and conditions

Access is source-specific. HRS requires registered-user access. CDC/NCHS data are available through public-use releases with provider restrictions. UCI distributes Heart Disease under its stated attribution license. LOCAL-193 requires verified authority to access the exact workbook; its public citation is a provenance reference, not proof of permission or byte-identical availability.

Do not upload acquired data, derived patient-level datasets, IDs, source membership, private registries or individual predictions. Do not attempt to identify study participants. For HRS specifically, do not provide microdata to AI/LLM tools or enable automatic AI indexing of folders containing the data; the [provider's policy](https://hrsdata.isr.umich.edu/data-products/ai-llm-use-policy) permits code-writing and non-person-level outputs to be reviewed without microdata. Confirm intended tools under the current conditions. The public Results branch must be limited to disclosure-reviewed aggregate evidence.

## 4. References

See [DATASET_REFERENCES.md](DATASET_REFERENCES.md) for dataset citations, source-study attribution and access-policy links. The repository's software license, if any, does not grant data rights. Return to the main branch for the reproducibility roadmap; use the branch selector to obtain Code and Results.
