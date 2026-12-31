#!/usr/bin/env python3
"""
Phase 01: read-only dataset discovery for the IMU clinical ML paper.
Python >= 3.10. No mandatory third-party libraries for CSV/TSV/JSON/ZIP.
Optional: python -m pip install openpyxl xlrd pyarrow pandas scipy pyreadstat
           (adds support for additional tabular file formats).

Outputs contain schema names and aggregate sample statistics, not patient rows,
class labels or identifiers. Keep outputs private until reviewed. This is a
screening tool, not an ethics, provenance, fairness, or leakage certification.

Usage on Windows:
    python 01_Discover_Clinical_Datasets.py
    python 01_Discover_Clinical_Datasets.py --help
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import importlib.util
import io
import itertools
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

ROOTS = [
    r"D:\48\481\New Papers",
    r"E:\47\472\New_Papers",
    r"E:\47\471\New Papers",
    r"D:\47\472\New-Papers\Organizational Shallow-Agent_Mammography Analysis -Submitted",
]
OUTPUT = r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template\Results"
CODE = r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template\Code"

TABULAR = {".csv", ".tsv", ".tab", ".txt", ".data", ".dat", ".csv.gz",
           ".tsv.gz", ".xlsx", ".xlsm", ".xls", ".parquet", ".feather",
           ".json", ".jsonl", ".ndjson", ".arff", ".sav", ".dta", ".sas7bdat",
           ".xpt", ".orc"}
OTHER = {".h5", ".hdf5", ".mat", ".npy", ".npz", ".sqlite", ".sqlite3",
         ".db", ".pkl", ".pickle", ".joblib", ".rds", ".rdata", ".tar",
         ".tar.gz", ".tgz", ".7z", ".rar"}
IMAGES = {".dcm", ".dicom", ".nii", ".nii.gz", ".mha", ".mhd", ".nrrd",
          ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
MED_IMAGE = {".dcm", ".dicom", ".nii", ".nii.gz", ".mha", ".mhd", ".nrrd"}
SKIP_DIRS = {".git", ".svn", ".hg", "__pycache__", "node_modules", ".venv",
             "venv", ".ipynb_checkpoints", ".pytest_cache", ".mypy_cache"}
DOC_RE = re.compile(r"^(readme|license|licence|citation|data[ _-]?dictionary|"
                    r"data[ _-]?availability|codebook|metadata|description|"
                    r"provenance|documentation|dataset[ _-]?info|data[ _-]?sheet|"
                    r"ethics|consent|irb)(?:[._ -].*)?$", re.I)
MIN_ROWS = 100
MB = 1024 * 1024

# Keywords identify schema clues; they do not resolve variable semantics.
PATTERNS = {
    "clinical": r"\b(?:clinical|clinic|patient|hospital|health|medical|medicine|biomedical|disease|diagnosis|diagnostic|cancer|tumou?r|cardiac|cardiovascular|heart|stroke|diabet\w*|anemia|anaemia|mammogra\w*|mortality|sepsis|covid|pneumonia|kidney|renal|liver|icu|eicu|mimic|nhanes|admission|blood|hemoglobin|haemoglobin|glucose|cholesterol|creatinine|bmi|systolic|diastolic|hypertension|biopsy|breast|pathology|oncology|treatment|survival|readmission|dementia|alzheimer\w*|asthma|chronic|lab|laboratory|medication|ehr|emr|outpatient|inpatient|comorbid\w*|symptom\w*)\b",
    "target": r"\b(?:outcome|target|label|class|diagnosis|disease|mortality|death|dead|died|deceased|survival|survived|readmission|readmitted|event|endpoint|status|response|positive|malignant|benign|recurrence|progression|severity|hospitalized|hospitalised|icu|y|risk)\b",
    "demographic": r"\b(?:age|sex|gender|race|ethnicity|ethnic|nationality|citizenship|country|region|income|education|socioeconomic|marital|language|insurance|smoking|disability)\b",
    "patient_id": r"\b(?:(?:patient|subject|person|participant|individual|case|record|encounter|visit|admission|hospital|study|sample|medical record|mrn) (?:id|identifier|number|no|key|code)|mrn|patientid|subjectid|id)\b",
    "temporal": r"\b(?:date|time|timestamp|year|day|hour|admission|admitted|discharge|follow up|followup|onset|baseline|visit|duration|length of stay|los|index time|measurement time)\b",
    "site": r"\b(?:hospital|site|center|centre|facility|institution|clinic|cohort|source)\b",
    "possible_late": r"\b(?:discharge|follow up|followup|post treatment|postoperative|post surgery|length of stay|los|death date|outcome date|final diagnosis|after treatment|survival time|time to event|treatment response)\b",
    "output": r"\b(?:prediction\w*|predicted|metrics?|scores?|results?|evaluation|folds?|checkpoint\w*|history|weights?|logs?|roc|auc|accuracy|precision|recall|f1|confusion|summary|ablation|benchmark results|hyperparameter\w*|train loss|validation loss|shap|importance|report|leaderboard|runtime|timing|audit|manifest)\b",
    "generated": r"\b(?:synthetic|simulated|oversampl\w*|smote|augmented|resampled|balanced|generated|processed|features|embeddings|normalized|standardized|scaled|imputed|train split|test split|val split|split|splits|fold|folds|oof)\b",
    "data_name": r"\b(?:data|dataset\w*|cohort|patient\w*|records?|raw|original|clinical|registry|metadata|train|test|validation)\b",
}
RX = {k: re.compile(v, re.I) for k, v in PATTERNS.items()}
MISSING = {"", "na", "n/a", "nan", "null", "none", "?", "<na>"}
LIMITATIONS = []
SCAN_ERRORS = []
SKIPPED_DIRS = collections.Counter()
root_stats = {}
ARGS = None


def normalized(s):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(s))
    return re.sub(r"[^a-zA-Z0-9]+", " ", s).strip().lower()


def hit(pattern, s):
    return bool(RX[pattern].search(normalized(s)))


def ext(name):
    n = str(name).lower()
    for suffix in (".csv.gz", ".tsv.gz", ".nii.gz", ".tar.gz"):
        if n.endswith(suffix):
            return suffix
    return Path(n).suffix


def shorten(s, limit=180):
    return str(s).replace("\r", " ").replace("\n", " ").strip()[:limit]


def clean_cols(cols):
    return [shorten(c) or f"unnamed_{i+1}" for i, c in enumerate(cols)]


def missing(v):
    return v is None or (isinstance(v, str) and v.strip().lower() in MISSING) or (
        isinstance(v, float) and v != v)


def aggregate(cols, rows):
    """Only counts/metadata are returned; sample values are not written."""
    n = len(rows)
    width = len(cols)
    miss = 0
    for row in rows:
        miss += sum(missing(row[i]) if i < len(row) else True for i in range(width))
    targets = []
    for i, c in enumerate(cols):
        if not hit("target", c):
            continue
        values = collections.Counter(
            str(row[i]) for row in rows if i < len(row) and not missing(row[i])
        )
        if 2 <= len(values) <= 20:
            counts = sorted(values.values(), reverse=True)
            targets.append({"column": c, "sample_distinct": len(counts),
                            "sample_nonmissing": sum(counts),
                            "sample_class_counts_desc": counts,
                            "sample_minority_fraction": round(min(counts) / sum(counts), 4)})
        else:
            targets.append({"column": c, "sample_distinct": len(values),
                            "sample_nonmissing": sum(values.values()),
                            "sample_class_counts_desc": None,
                            "sample_minority_fraction": None})
    return {"sample_rows": n, "sample_missing_fraction":
            round(miss / (n * width), 4) if n and width else None,
            "target_profiles": targets}


def profile(cols, rows, total=None, count_kind="unknown", note=""):
    cols = clean_cols(cols)
    return {"columns": cols, "column_count": len(cols), "row_count": total,
            "row_count_basis": count_kind, "profile_status": "profiled",
            "profile_note": note, **aggregate(cols, rows)}


def generic_profile(status="inventory_only", note=""):
    return {"columns": [], "column_count": None, "row_count": None,
            "row_count_basis": "unknown", "sample_rows": 0,
            "sample_missing_fraction": None, "target_profiles": [],
            "profile_status": status, "profile_note": note}


def sniff_header(first, second, sample, dialect):
    # Never treat clearly numeric/record-like first rows as field names.
    if not first or len(first) < 2:
        return False
    recognized = sum(any(hit(k, v) for k in
                         ("clinical", "target", "demographic", "patient_id", "temporal", "site"))
                     for v in first)
    plausible = sum(bool(re.fullmatch(r"[\w][\w .()/%+\-]{0,100}", str(v).strip()))
                    and not re.match(r"^\d", str(v).strip()) for v in first)
    if recognized and plausible >= max(1, len(first) * 0.5):
        return True
    try:
        return plausible >= len(first) * 0.8 and csv.Sniffer().has_header(sample)
    except csv.Error:
        return False


def read_delimited(binary, suffix, exact_count):
    # Decode first 64 KiB without consuming the stream permanently; ZIP/GZIP
    # members support seek. The standard reader handles quoted multiline fields.
    head = binary.read(65536)
    binary.seek(0)
    if not head:
        return generic_profile("empty", "Empty file.")
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding = "utf-16"
    else:
        try:
            head.decode("utf-8-sig")
            encoding = "utf-8-sig"
        except UnicodeDecodeError:
            encoding = "cp1252"
    sample = head.decode(encoding, errors="replace")
    if "\x00" in sample:
        return generic_profile("unsupported", "Likely binary, not delimited text.")
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        best = max([",", ";", "\t", "|"], key=lambda d: sample.count(d))
        if suffix in (".tsv", ".tab", ".tsv.gz"):
            best = "\t"
        if sample.count(best) == 0:
            return generic_profile("unstructured", "No reliable tabular delimiter.")
        dialect = type("FallbackDialect", (csv.excel,), {"delimiter": best})
    stream = io.TextIOWrapper(binary, encoding=encoding, errors="replace", newline="")
    try:
        records = (r for r in csv.reader(stream, dialect) if any(str(v).strip() for v in r))
        first = next(records, None)
        second = next(records, None)
        if first is None or len(first) < 2:
            return generic_profile("unstructured", "Fewer than two delimited fields.")
        has_header = sniff_header(first, second, sample, dialect)
        cols = first if has_header else [f"column_{i+1}" for i in range(len(first))]
        prefix = ([second] if second is not None else []) if has_header else (
            [first] + ([second] if second is not None else []))
        rows = []
        count = 0
        ragged = 0
        exhausted = True
        for row in itertools.chain(prefix, records):
            count += 1
            if len(row) != len(cols):
                ragged += 1
            if len(rows) < ARGS.sample_rows:
                rows.append(row)
            elif not exact_count:
                exhausted = False
                break
        info = ("Header inferred; verify definitions." if has_header else
                "No reliable header; generic column names used.")
        if ragged:
            info += f" {ragged} ragged record(s) among {count} inspected."
        if not exhausted:
            info += " Large/streamed file; row count is a lower bound."
        return profile(cols, rows, count, "exact_nonblank_records" if exhausted else
                       "at_least", info)
    finally:
        # Prevent TextIOWrapper from closing an outer archive member prematurely.
        try:
            stream.detach()
        except Exception:
            pass


def read_json(binary, suffix, size):
    if suffix in (".jsonl", ".ndjson"):
        rows = []
        count = 0
        exhaustive = size <= ARGS.max_full_mb * MB
        exhausted = True
        for line in binary:
            if not line.strip():
                continue
            if len(rows) >= ARGS.sample_rows and not exhaustive:
                exhausted = False
                break
            item = json.loads(line)
            if not isinstance(item, dict):
                return generic_profile("unstructured", "JSON lines are not record objects.")
            count += 1
            if len(rows) < ARGS.sample_rows:
                rows.append(item)
        return records_profile(rows, count, "exact_records" if exhausted else "at_least",
                               "JSON Lines; schema inferred from sample.")
    if size > ARGS.max_full_mb * MB:
        return generic_profile("inventory_only", "JSON exceeds full-read size limit.")
    value = json.load(binary)
    if isinstance(value, dict):
        candidates = [(k, v) for k, v in value.items() if isinstance(v, list) and
                      v and isinstance(v[0], dict)]
        if len(candidates) == 1:
            value = candidates[0][1]
        else:
            return generic_profile("unstructured", "JSON has no unique record array; manual inspection needed.")
    if not isinstance(value, list) or (value and not isinstance(value[0], dict)):
        return generic_profile("unstructured", "JSON is not a flat array of records.")
    subset = value[:ARGS.sample_rows]
    if any(not isinstance(v, dict) for v in subset):
        return generic_profile("unstructured", "Mixed JSON record types.")
    return records_profile(subset, len(value), "exact_array_length",
                           "Schema inferred from first records; nested fields not flattened.")


def records_profile(records, total, kind, note):
    keys = list(dict.fromkeys(k for r in records for k in r))
    rows = [[r.get(k) for k in keys] for r in records]
    return profile(keys, rows, total, kind, note)


def dataframe_profile(df, total=None, kind="unknown", note=""):
    return profile(list(df.columns), list(df.itertuples(index=False, name=None)), total, kind, note)


def read_file(p, suffix, size):
    if suffix in (".csv", ".tsv", ".tab", ".txt", ".data", ".dat", ".csv.gz", ".tsv.gz"):
        op = gzip.open if suffix.endswith(".gz") else open
        with op(p, "rb") as f:
            return [("", read_delimited(f, suffix, size <= ARGS.max_full_mb * MB
                                         and not suffix.endswith(".gz")))]
    if suffix in (".json", ".jsonl", ".ndjson"):
        with p.open("rb") as f:
            return [("", read_json(f, suffix, size))]
    if suffix in (".xlsx", ".xlsm"):
        if size > ARGS.max_full_mb * MB:
            return [("", generic_profile("inventory_only", "Workbook exceeds profile size limit."))]
        import openpyxl
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True, keep_links=False)
        results = []
        try:
            for ws in wb.worksheets:
                it = ws.iter_rows(values_only=True)
                first = next(it, ())
                if not first or len(first) < 2:
                    results.append((ws.title, generic_profile("unstructured", "No usable header row.")))
                    continue
                # Excel dimensions are metadata and may include formatting or blanks.
                has_header = all(isinstance(c, str) for c in first if c is not None) and any(
                    isinstance(c, str) and bool(re.search(r"[A-Za-z]", c)) for c in first)
                cols = first if has_header else [f"column_{i+1}" for i in range(len(first))]
                seq = it if has_header else itertools.chain([first], it)
                rows = list(itertools.islice(seq, ARGS.sample_rows))
                rows = [r for r in rows if any(not missing(v) for v in r)]
                total = max(0, ws.max_row - int(has_header)) if ws.max_row is not None else None
                results.append((ws.title, profile(cols, rows, total, "worksheet_dimension_estimate",
                    "Header inferred; row estimate may include blank/formatted rows.")))
        finally:
            wb.close()
        return results or [("", generic_profile("empty", "No sheets."))]
    if suffix == ".parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(p)
        cols = pf.schema_arrow.names
        rows = []
        for batch in pf.iter_batches(batch_size=min(ARGS.sample_rows, 1024)):
            records = batch.to_pylist()
            rows.extend([[r.get(k) for k in cols] for r in records])
            if len(rows) >= ARGS.sample_rows:
                break
        return [("", profile(cols, rows[:ARGS.sample_rows], pf.metadata.num_rows,
                             "exact_parquet_rows", "Schema and count from Parquet metadata."))]
    if size > ARGS.max_full_mb * MB:
        return [("", generic_profile("inventory_only", "Format requires full read; exceeds size limit."))]
    if suffix == ".xls":
        import pandas as pd
        results = []
        with pd.ExcelFile(p) as book:
            for sheet in book.sheet_names:
                df = book.parse(sheet_name=sheet, nrows=ARGS.sample_rows)
                results.append((sheet, dataframe_profile(df, note="Header inferred by reader.")))
        return results
    if suffix in (".feather", ".orc"):
        import pandas as pd
        df = pd.read_feather(p) if suffix == ".feather" else pd.read_orc(p)
        return [("", dataframe_profile(df.head(ARGS.sample_rows), len(df), "exact_loaded_rows"))]
    if suffix in (".sav", ".dta", ".sas7bdat", ".xpt"):
        import pyreadstat
        reader = {".sav": pyreadstat.read_sav, ".dta": pyreadstat.read_dta,
                  ".sas7bdat": pyreadstat.read_sas7bdat, ".xpt": pyreadstat.read_xport}[suffix]
        _, meta = reader(str(p), metadataonly=True)
        df, _ = reader(str(p), row_limit=ARGS.sample_rows)
        return [("", dataframe_profile(df, meta.number_rows,
                    "format_metadata" if meta.number_rows is not None else "unknown"))]
    if suffix == ".arff":
        from scipy.io import arff
        data, _ = arff.loadarff(p)
        cols = list(data.dtype.names)
        rows = [list(r) for r in data[:ARGS.sample_rows]]
        return [("", profile(cols, rows, len(data), "exact_loaded_rows"))]
    return [("", generic_profile("inventory_only", "Listed only; requires format-specific inspection."))]


def file_digest(p, size):
    if size > ARGS.hash_max_mb * MB or ARGS.hash_max_mb <= 0:
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(MB), b""):
            h.update(chunk)
    return h.hexdigest()


def classify(r):
    # Only immediate filename/parent context, not the entire research root.
    # Archive members use their internal path and original archive name.
    location = r.get("member_or_sheet", "") or ""
    p = Path(r["path"])
    names = " ".join([p.stem, str(p.parent.name), location])
    cols = r.get("columns", [])
    features = {key: [c for c in cols if hit(key, c)]
                for key in ("clinical", "target", "demographic", "patient_id",
                            "temporal", "site", "possible_late", "output")}
    for k, v in features.items():
        r[f"{k}_columns"] = v
    clinical = hit("clinical", names) or bool(features["clinical"])
    outcome = bool(features["target"])
    demo = features["demographic"]
    sensitive = [c for c in demo if re.search(r"\b(sex|gender|race|ethnicity|nationality|citizenship|age)\b", normalized(c))]
    binary = any(v["sample_distinct"] == 2 for v in r["target_profiles"])
    multiclass = any(2 <= v["sample_distinct"] <= 20 for v in r["target_profiles"])
    derived = hit("generated", names)
    output_name = hit("output", p.stem + " " + location)
    output_dir = hit("output", p.parent.name)
    output_cols = len(features["output"])
    output_like = output_name or (output_cols >= 2 and output_cols >= len(cols) * 0.25)
    rows = r.get("row_count") or r.get("sample_rows") or 0
    reasons = []
    score = 0
    def points(value, reason):
        nonlocal score
        score += value
        reasons.append(f"{value:+d}: {reason}")
    if clinical: points(25, "clinical context/schema clue")
    if features["clinical"]: points(10, "clinical predictor-name clue")
    if outcome: points(15, "possible outcome/label fields")
    if multiclass: points(8, "sample includes a low-cardinality outcome candidate")
    if sensitive: points(10, "age/sex/group field clue")
    if demo: points(4, "demographic fields")
    if features["patient_id"]: points(5, "possible identifier for grouped validation")
    if features["temporal"]: points(6, "possible chronology information")
    if features["site"]: points(3, "possible site/cohort variable")
    if rows >= 1000: points(12, "at least 1,000 indicated records")
    elif rows >= 300: points(8, "at least 300 indicated records")
    elif rows >= MIN_ROWS: points(4, "at least 100 indicated records")
    if r.get("nearby_documentation"): points(5, "nearby documentation filename")
    if hit("data_name", names): points(3, "dataset-like filename/context")
    if derived: points(-12, "derived/synthetic/split name: verify raw parent")
    if output_like: points(-30, "experimental-output indicators")
    elif output_dir: points(-7, "output-directory clue")
    if r["profile_status"] != "profiled": points(-8, "schema not profiled")
    score = max(0, min(100, score))
    if r["kind"] == "image_group":
        tier = "IMAGING_REVIEW" if clinical or r.get("medical_image_count", 0) else "OTHER_IMAGE_GROUP"
    elif output_like:
        tier = "LIKELY_EXPERIMENTAL_OUTPUT"
    elif clinical and outcome and r["profile_status"] == "profiled" and rows >= MIN_ROWS and not derived:
        tier = "A_PRIORITY_REVIEW" if sensitive and multiclass else "B_CLINICAL_REVIEW"
    elif clinical:
        tier = "C_CLINICAL_MANUAL_REVIEW"
    elif derived:
        tier = "D_DERIVED_OR_SPLIT"
    else:
        tier = "E_OTHER_OR_UNCLEAR"
    r.update({"tier": tier, "screening_score": score, "score_reasons": reasons,
              "clinical_clue": clinical, "possible_outcome": outcome,
              "binary_candidate_in_sample": binary,
              "low_cardinality_candidate_in_sample": multiclass,
              "fairness_field_clue": bool(sensitive), "fairness_columns": sensitive,
              "derived_or_split_clue": derived, "output_clue": output_like,
              "candidate_note": "Heuristic only: confirm cohort, target, eligibility, source, ethics, license, and timing."})


def path_key(p):
    return os.path.normcase(os.path.abspath(str(p)))


def base_record(p, root, size, docs, kind="file", sub=""):
    return {"source_root": str(root), "path": str(p), "member_or_sheet": sub,
            "kind": kind, "extension": ext(p.name), "size_bytes": size,
            "nearby_documentation": docs, "sha256": "", "duplicate_of": "",
            "duplicate_key": ""}


def nearby_docs(directory):
    # Same directory and immediate parent only. Filenames, not contents.
    out = []
    for d in (directory, directory.parent):
        try:
            for f in d.iterdir():
                if DOC_RE.match(f.name) and f.is_file():
                    out.append(str(f))
                    if len(out) >= 30:
                        return out
        except OSError:
            continue
    return out


def profile_zip(path, root, size, docs):
    rows = []
    try:
        with zipfile.ZipFile(path) as z:
            members = [i for i in z.infolist() if not i.is_dir()]
            candidates = [i for i in members if ext(i.filename) in TABULAR | OTHER]
            img = [i for i in members if ext(i.filename) in IMAGES]
            internal_docs = [i.filename for i in members if DOC_RE.match(Path(i.filename).name)][:30]
            archive_docs = docs + [str(path) + "::" + x for x in internal_docs]
            for i in candidates[:ARGS.max_archive_members]:
                suffix = ext(i.filename)
                r = base_record(path, root, i.file_size, archive_docs, "archive_member", i.filename)
                r["extension"] = suffix
                # Avoid decompressing large or suspicious members; never extract an archive.
                try:
                    safe = (i.file_size <= ARGS.max_full_mb * MB and
                            (i.file_size == 0 or i.file_size / max(i.compress_size, 1) <= 200))
                    if safe and suffix in {".csv", ".tsv", ".tab", ".txt", ".data", ".dat", ".json", ".jsonl", ".ndjson"}:
                        with z.open(i) as f:
                            obj = read_json(f, suffix, i.file_size) if suffix in {
                                ".json", ".jsonl", ".ndjson"} else read_delimited(f, suffix, True)
                    else:
                        obj = generic_profile("inventory_only", "Archive member listed; format/size/safety requires manual inspection.")
                except Exception as e:
                    obj = generic_profile("profile_error", type(e).__name__)
                r.update(obj)
                classify(r)
                rows.append(r)
            if img:
                r = base_record(path, root, sum(i.file_size for i in img), archive_docs, "image_group", "(archive images)")
                r.update(generic_profile("inventory_only", "Images in ZIP; labels/clinical metadata not inspected."))
                r.update({"image_count": len(img), "medical_image_count": sum(ext(i.filename) in MED_IMAGE for i in img),
                          "image_extensions": dict(collections.Counter(ext(i.filename) for i in img))})
                classify(r)
                rows.append(r)
            if len(candidates) > ARGS.max_archive_members:
                LIMITATIONS.append(f"{path}: {len(candidates)-ARGS.max_archive_members} archive candidates not profiled/listed due to limit.")
            if not rows:
                r = base_record(path, root, size, archive_docs, "archive")
                r.update(generic_profile("inventory_only", "ZIP contained no recognized data/image entries."))
                classify(r)
                rows.append(r)
    except Exception as e:
        r = base_record(path, root, size, docs, "archive")
        r.update(generic_profile("profile_error", type(e).__name__))
        classify(r)
        rows.append(r)
    return rows


def scan():
    records = []
    seen_dirs = set()
    seen_files = set()
    out_key = path_key(ARGS.output)
    started = time.monotonic()
    for root_text in ARGS.roots:
        root = Path(root_text).expanduser()
        stat = {"root": str(root), "status": "ok", "directories": 0, "files_seen": 0,
                "data_files": 0, "image_files": 0}
        root_stats[str(root)] = stat
        if not root.is_dir():
            stat["status"] = "missing_or_not_directory"
            print(f"[WARNING] Root unavailable: {root}", flush=True)
            continue
        print(f"\n[SCAN] {root}", flush=True)
        def onerror(e):
            SCAN_ERRORS.append({"path": getattr(e, "filename", "") or "", "error": type(e).__name__})
        for dirpath, dirs, files in os.walk(root, topdown=True, followlinks=False, onerror=onerror):
            directory = Path(dirpath)
            key = path_key(directory)
            if key in seen_dirs or key == out_key:
                dirs[:] = []
                continue
            seen_dirs.add(key)
            stat["directories"] += 1
            kept = []
            for d in dirs:
                dp = directory / d
                if d.lower() in SKIP_DIRS or dp.is_symlink() or (
                        hasattr(dp, "is_junction") and dp.is_junction()) or path_key(dp) == out_key:
                    SKIPPED_DIRS[d.lower()] += 1
                else:
                    kept.append(d)
            dirs[:] = kept
            possible = [f for f in files if ext(f) in TABULAR | OTHER | IMAGES | {".zip"}]
            stat["files_seen"] += len(files)
            if not possible:
                continue
            docs = nearby_docs(directory)
            images = collections.Counter()
            image_bytes = 0
            for name in possible:
                p = directory / name
                pkey = path_key(p)
                if pkey in seen_files or p.is_symlink():
                    continue
                seen_files.add(pkey)
                suffix = ext(name)
                try:
                    size = p.stat().st_size
                except OSError as e:
                    SCAN_ERRORS.append({"path": str(p), "error": type(e).__name__})
                    continue
                if suffix in IMAGES:
                    images[suffix] += 1
                    image_bytes += size
                    stat["image_files"] += 1
                    continue
                stat["data_files"] += 1
                if suffix == ".zip":
                    records.extend(profile_zip(p, root, size, docs))
                else:
                    try:
                        units = read_file(p, suffix, size)
                    except ImportError as e:
                        units = [("", generic_profile("dependency_missing",
                            "Optional package unavailable: " + shorten(getattr(e, "name", None) or type(e).__name__)))]
                    except Exception as e:
                        # Avoid including exception text that might expose a patient value.
                        units = [("", generic_profile("profile_error", type(e).__name__))]
                    digest = ""
                    if any(x[1]["profile_status"] == "profiled" for x in units):
                        try:
                            digest = file_digest(p, size)
                        except OSError:
                            pass
                    for sub, obj in units:
                        r = base_record(p, root, size, docs, "file", sub)
                        r.update(obj)
                        r["sha256"] = digest
                        if digest:
                            r["duplicate_key"] = digest + "::" + sub
                        classify(r)
                        records.append(r)
                if stat["data_files"] % 100 == 0:
                    print(f"  {stat['data_files']:,} files examined; {len(records):,} inventory entries "
                          f"({time.monotonic()-started:.0f}s)", flush=True)
            if images:
                r = base_record(directory, root, image_bytes, docs, "image_group")
                r["extension"] = "(group)"
                r.update(generic_profile("inventory_only", "Image files grouped by directory; labels not inferred."))
                r.update({"image_count": sum(images.values()), "medical_image_count":
                          sum(n for s, n in images.items() if s in MED_IMAGE), "image_extensions": dict(images)})
                classify(r)
                records.append(r)
        print(f"  Completed: {stat['data_files']:,} file candidates and {stat['image_files']:,} images.", flush=True)
    # Exact-byte duplicate detection for hashed files/sheets only. Keep every location.
    seen_hashes = {}
    records.sort(key=lambda r: (-r["screening_score"], r["path"].casefold(),
                                r["member_or_sheet"].casefold()))
    for i, r in enumerate(records, 1):
        r["inventory_id"] = f"DS{i:06d}"
        k = r.get("duplicate_key")
        if k and k in seen_hashes:
            r["duplicate_of"] = seen_hashes[k]
        elif k:
            seen_hashes[k] = r["inventory_id"]
    return records


def serialized(v):
    if isinstance(v, (list, dict)):
        v = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    elif v is None:
        return ""
    # Prevent spreadsheet formula execution for untrusted file/schema names.
    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + v
    return v


FIELDS = ["inventory_id", "tier", "screening_score", "path", "member_or_sheet",
          "kind", "extension", "source_root", "size_bytes", "row_count",
          "row_count_basis", "column_count", "sample_rows", "sample_missing_fraction",
          "profile_status", "profile_note", "clinical_clue", "possible_outcome",
          "binary_candidate_in_sample", "low_cardinality_candidate_in_sample",
          "fairness_field_clue", "fairness_columns", "target_columns", "target_profiles",
          "clinical_columns", "demographic_columns", "patient_id_columns",
          "temporal_columns", "site_columns", "possible_late_columns",
          "derived_or_split_clue", "output_clue", "output_columns", "columns",
          "nearby_documentation", "sha256", "duplicate_of", "score_reasons",
          "candidate_note", "image_count", "medical_image_count", "image_extensions"]


def write_csv(path, records, fields=FIELDS):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow({k: serialized(r.get(k)) for k in fields})


def summarize(records, out):
    priorities = {"A_PRIORITY_REVIEW", "B_CLINICAL_REVIEW", "C_CLINICAL_MANUAL_REVIEW",
                  "IMAGING_REVIEW"}
    shortlist = [r for r in records if r["tier"] in priorities and not r["duplicate_of"]]
    order = {"A_PRIORITY_REVIEW": 0, "B_CLINICAL_REVIEW": 1,
             "C_CLINICAL_MANUAL_REVIEW": 2, "IMAGING_REVIEW": 3}
    shortlist.sort(key=lambda r: (order[r["tier"]], -r["screening_score"], r["path"].casefold()))
    errors = [r for r in records if r["profile_status"] in {"profile_error", "dependency_missing", "unsupported"}]
    write_csv(out / "01_Complete_Dataset_Inventory.csv", records)
    write_csv(out / "02_Ranked_Clinical_Candidates.csv", shortlist)
    write_csv(out / "03_Profiling_Issues.csv", errors)
    write_csv(out / "04_Exact_Duplicate_Files.csv", [r for r in records if r["duplicate_of"]])
    write_csv(out / "05_Scan_Access_Errors.csv", SCAN_ERRORS, ["path", "error"])
    write_csv(out / "06_Likely_Experimental_Outputs.csv", [r for r in records if r["tier"] == "LIKELY_EXPERIMENTAL_OUTPUT"])
    summary = {"generated_at": dt.datetime.now().astimezone().isoformat(),
               "roots": list(root_stats.values()), "entries": len(records),
               "ranked_candidates": len(shortlist),
               "tiers": dict(collections.Counter(r["tier"] for r in records)),
               "profile_status": dict(collections.Counter(r["profile_status"] for r in records)),
               "duplicates": sum(bool(r["duplicate_of"]) for r in records),
               "access_errors": len(SCAN_ERRORS), "skipped_directory_names": dict(SKIPPED_DIRS),
               "limits": {"sample_rows": ARGS.sample_rows, "max_full_mb": ARGS.max_full_mb,
                          "hash_max_mb": ARGS.hash_max_mb, "max_archive_members": ARGS.max_archive_members},
               "limitations": LIMITATIONS,
               "available_optional_packages": {p: importlib.util.find_spec(p) is not None
                   for p in ("openpyxl", "xlrd", "pandas", "pyarrow", "scipy", "pyreadstat")}}
    with (out / "07_Scan_Summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with (out / "08_Read_First.txt").open("w", encoding="utf-8") as f:
        f.write("IMU CLINICAL DATASET DISCOVERY\n" + "="*60 + "\n")
        f.write(f"Inventory entries: {len(records):,}\nRanked clinical/imaging candidates: {len(shortlist):,}\n")
        f.write(f"Exact-byte duplicate entries (hashed subset): {summary['duplicates']:,}\n")
        f.write(f"Access issues: {len(SCAN_ERRORS):,}\n\nROOT COVERAGE\n")
        for s in root_stats.values():
            f.write(f"{s['status']}: {s['root']} | files={s['files_seen']:,} | data files={s['data_files']:,} | images={s['image_files']:,}\n")
        f.write("\nTIERS\n")
        for tier, count in summary["tiers"].items():
            f.write(f"{tier}: {count:,}\n")
        f.write("\nTOP 30 UNIQUE REVIEW CANDIDATES (not a validated dataset selection)\n")
        for r in shortlist[:30]:
            f.write(f"{r['inventory_id']} | {r['tier']} | score={r['screening_score']} | rows={r['row_count']} ({r['row_count_basis']}) | fields={r['column_count']}\n")
            f.write(f"  {r['path']} {r['member_or_sheet']}\n")
            f.write(f"  Outcome clues: {', '.join(r['target_columns']) or 'none'}\n")
            f.write(f"  Fairness clues: {', '.join(r['fairness_columns']) or 'none'}\n")
        f.write("\nINTERPRETATION\n")
        f.write("A: clinical/context + outcome + sampled low-cardinality target + demographic variable + >=100 indicated rows; B: clinical/outcome with incomplete fairness/class cues; C: clinical context/manual review; imaging: review labels and metadata separately.\n")
        f.write("All clues and scores are heuristic. Header, outcome, ID, temporal, fairness and derived-data detection can be wrong. No dataset is certified as original, permitted, independent, leakage-free, sufficient, or clinically valid.\n")
        f.write("Sample statistics use the first records, not a random or representative sample. Class counts are anonymous, sorted, and sample-only; they do not identify actual target labels. For large files row count may be a lower bound; workbook dimensions are estimates.\n")
        f.write("Exact hashing applies only to profiled local files within the size cap; absence of a duplicate flag does not establish independence. Clinical context, source papers, licenses, ethics, cohort overlap, index time, outcome definitions and protected-attribute semantics require manual verification.\n")
        f.write("Image folders are grouped by directory. ZIP is inspected without extraction; other archive/array/database formats are inventory-only. No serialized model/pickle is executed. Some text files, nested records, headerless tables and unconventional schemas may be missed by ranking; inspect the full inventory.\n")
        f.write("The outputs are local and may expose schema names and organizational paths; review before sharing. No row-level records are exported.\n")
        if LIMITATIONS:
            f.write("\nADDITIONAL LIMITATIONS\n" + "\n".join(LIMITATIONS) + "\n")
    print(f"\n[DONE] {len(records):,} inventory entries; {len(shortlist):,} review candidates.")
    print(f"Results: {out}")
    print("Start with 08_Read_First.txt and 02_Ranked_Clinical_Candidates.csv.")
    return summary


def main():
    global ARGS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roots", nargs="+", default=ROOTS, help="Override all default search roots.")
    parser.add_argument("--output", default=OUTPUT, help="Output parent folder (a timestamped run subfolder is created).")
    parser.add_argument("--sample-rows", type=int, default=2000, help="Maximum first records for profiling (default 2000).")
    parser.add_argument("--max-full-mb", type=int, default=32, help="Max full-read file/member size in MiB (default 32).")
    parser.add_argument("--hash-max-mb", type=int, default=128, help="Max size for exact SHA-256 (default 128; 0 disables).")
    parser.add_argument("--max-archive-members", type=int, default=3000, help="Max tabular/other members inspected per ZIP.")
    ARGS = parser.parse_args()
    if ARGS.sample_rows < 1 or ARGS.max_full_mb < 1 or ARGS.hash_max_mb < 0 or ARGS.max_archive_members < 1:
        parser.error("Invalid profile size/sample limits.")
    if os.name != "nt" and ARGS.roots == ROOTS:
        parser.error("Default roots are Windows paths. Run on the Windows computer or pass --roots and --output.")
    out = Path(ARGS.output).expanduser() / ("Dataset_Discovery_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    print("IMU dataset discovery | read-only inputs | no model training", flush=True)
    print(f"Output: {out}", flush=True)
    records = scan()
    summarize(records, out)
    return 0 if any(s["status"] == "ok" for s in root_stats.values()) else 2


if __name__ == "__main__":
    sys.exit(main())
