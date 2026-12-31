#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IMU project: Phase 02 — inspect the consolidated Data directory.
Read-only discovery and structural profiling; no model training, imputation,
relabeling, data merging, or patient-level export.

Requires Python >= 3.10; for full format support:
  python -m pip install pandas numpy pyreadstat openpyxl xlrd pyarrow
Default paths are configured for the Windows research workstation.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import itertools
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

PROJECT = Path(r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template")
DEFAULT_DATA = PROJECT / "Data"
DEFAULT_RESULTS = PROJECT / "Results"
MIB = 1024 * 1024
TABULAR = {".csv", ".tsv", ".tab", ".data", ".dat", ".txt", ".csv.gz",
           ".tsv.gz", ".xlsx", ".xlsm", ".xls", ".dta", ".xpt", ".sav",
           ".sas7bdat", ".parquet", ".feather", ".json", ".jsonl", ".ndjson"}
ARCHIVES = {".zip", ".tar", ".tgz", ".tar.gz", ".7z", ".rar"}
DOCUMENTS = {".pdf", ".doc", ".docx", ".md", ".rtf", ".html", ".htm"}
MISSING = {"", "na", "n/a", "nan", "null", "none", "?", "."}
FAMILIES = ("HRS", "NHANES", "UCI_HEART", "LOCAL_COVID", "AMBIGUOUS", "UNASSIGNED")
IDENTIFIERS = {"hhidpn", "rahhidpn", "seqn", "seqn_cycle_key", "patient_id",
               "subject_id", "participant_id", "record_id", "person_id", "id"}
OUTCOME = re.compile(r"(?:^|_)(?:target|outcome|label|class|status|diagnosis|death|mortality|"
                     r"heart_disease|stroke|diabetes|disability|num|hearte)(?:_|$)|"
                     r"^r\d+_?(?:hearte|stroke|diabe|hibpe)$|^mcq160_?[a-f]$", re.I)
DEMOGRAPHIC = re.compile(r"(?:^|_)(?:age|sex|gender|race|ethnicity|nationality|education|"
                         r"income|country)(?:_|$)|^ra(?:gender|racem|educ)|"
                         r"^riagendr$|^ridageyr$|^ridreth[13]$", re.I)
TIME = re.compile(r"(?:^|_)(?:wave|cycle|year|date|time|baseline|followup|follow_up|"
                  r"admission|discharge|visit)(?:_|$)|^r\d+_?age", re.I)
SITE = re.compile(r"(?:^|_)(?:site|hospital|dataset|cohort|center|centre|source|"
                  r"institution)(?:_|$)", re.I)
PROXY = re.compile(r"(?:^|_)(?:target|label|outcome|status|disability_stage|"
                   r"adl_difficulty|mobility_difficulty|upper_limb_difficulty|"
                   r"diagnosis|discharge|followup|post_treatment|length_of_stay)(?:_|$)", re.I)
UCI14 = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
         "exang", "oldpeak", "slope", "ca", "thal", "num"]
UCI_FILE = re.compile(r"^processed\.(?:cleveland|hungarian|switzerland|va)\.data$", re.I)
DOC_NAME = re.compile(r"(?:readme|license|licence|citation|codebook|dictionary|documentation|"
                      r"provenance|consent|ethic|irb|protocol|version|data.availability)", re.I)
DERIVED_NAME = re.compile(r"(?:filled|imputed|augmented|synthetic|reconstruct|oversampl|smote|"
                         r"balanced|harmonized|modelling.ready|modeling.ready|processed|"
                         r"train|validation|test|split|conflict|cleaned)", re.I)

ARGS = None
ROOT = None
ISSUES = []
FOLDERS = []
FILES = []
MEMBERS = []
TABLES = []
COLUMNS = []
ID_STATS = []
CATEGORY_STATS = []
ID_SETS = []
START = time.monotonic()


def norm(v):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(v))
    return re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_").lower()


def extension(p):
    s = str(p).lower()
    for x in (".csv.gz", ".tsv.gz", ".tar.gz"):
        if s.endswith(x):
            return x
    return Path(s).suffix


def short(v, n=250):
    return str(v).replace("\r", " ").replace("\n", " ").strip()[:n]


def safe_value(v):
    """Protect CSV opening in spreadsheet software; no formulas from file names."""
    if v is None:
        return ""
    if isinstance(v, (list, dict, tuple)):
        v = json.dumps(v, ensure_ascii=False, default=str, separators=(",", ":"))
    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + v
    return v


def save_csv(path, values, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        w = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for x in values:
            w.writerow({k: safe_value(x.get(k)) for k in fields})


def issue(path, stage, reason, unit=""):
    ISSUES.append({"relative_path": str(path), "unit": str(unit), "stage": stage,
                   "reason": short(reason, 600)})


def summarize_error(e):
    # Exception values sometimes contain a data record. Report type only.
    return type(e).__name__


def family(path, columns=()):
    name = norm(str(path))
    cols = {norm(c) for c in columns}
    labels = set()
    if re.search(r"(?:^|_)(?:hrs|randhrs\d*|health_and_retirement)(?:_|$)", name) or (
            {"hhidpn", "rahhidpn"} & cols):
        labels.add("HRS")
    if re.search(r"(?:^|_)(?:nhanes|national_health_and_nutrition)(?:_|$)", name) or "seqn" in cols:
        labels.add("NHANES")
    if (re.search(r"(?:^|_)(?:uci|cleveland|hungarian|switzerland|long_beach_va|processed_va)(?:_|$)", name)
        and ("heart" in name or "processed_" in name or "cleveland" in name
             or {"cp", "trestbps"} <= cols)) or {"cp", "trestbps", "chol", "num"} <= cols:
        labels.add("UCI_HEART")
    if re.search(r"(?:^|_)(?:covid\d*|covid_19|sars_cov_2|local_covid)(?:_|$)", name) or (
            {"age", "nationality", "gender"} <= cols and
            bool({"status", "class", "esr", "wbc", "hemo"} & cols)):
        labels.add("LOCAL_COVID")
    if not labels:
        return "UNASSIGNED"
    return next(iter(labels)) if len(labels) == 1 else "AMBIGUOUS"


def column_roles(col):
    c = norm(col)
    return [r for r, condition in (
        ("identifier", c in IDENTIFIERS),
        ("outcome_candidate", bool(OUTCOME.search(c))),
        ("demographic_candidate", bool(DEMOGRAPHIC.search(c))),
        ("time_candidate", bool(TIME.search(c))),
        ("site_candidate", bool(SITE.search(c))),
        ("possible_target_proxy_review", bool(PROXY.search(c))),
    ) if condition]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * MIB), b""):
            h.update(block)
    return h.hexdigest()


def table_row(file, unit, columns, rows, basis, status, note,
              labels=None, dtypes=None, schema_origin=""):
    colnames = [str(c) for c in columns]
    t = {"table_id": f"T{len(TABLES)+1:05d}", "file_id": file["file_id"],
         "relative_path": file["relative_path"], "unit": str(unit),
         "family": family(file["relative_path"] + "/" + str(unit), colnames),
         "row_count": rows, "row_count_basis": basis, "column_count": len(colnames),
         "profile_status": status, "profile_note": note, "schema_origin": schema_origin,
         "identifier_columns": [c for c in colnames if "identifier" in column_roles(c)],
         "outcome_candidates": [c for c in colnames if "outcome_candidate" in column_roles(c)],
         "demographic_candidates": [c for c in colnames if "demographic_candidate" in column_roles(c)],
         "temporal_candidates": [c for c in colnames if "time_candidate" in column_roles(c)],
         "site_candidates": [c for c in colnames if "site_candidate" in column_roles(c)],
         "proxy_review_columns": [c for c in colnames if "possible_target_proxy_review" in column_roles(c)],
         "duplicate_column_names": [c for c, n in collections.Counter(colnames).items() if n > 1],
         "profile_rows": 0}
    TABLES.append(t)
    for i, c in enumerate(colnames):
        COLUMNS.append({"table_id": t["table_id"], "file_id": file["file_id"],
                        "family": t["family"], "column_index": i+1, "column_name": c,
                        "column_roles": column_roles(c), "declared_type": (dtypes or {}).get(c, ""),
                        "variable_label": short((labels or {}).get(c, "") or "", 500),
                        "observed_dtype": "", "profile_rows": 0, "missing_count": None,
                        "missing_fraction": None, "stats_basis": "not_profiled"})
    return t, COLUMNS[-len(colnames):] if colnames else []


def clean_id(s):
    """Canonicalize common numeric identifiers without disclosing identifiers."""
    x = str(s).strip()
    try:
        if re.fullmatch(r"[+-]?\d+(?:\.0+)?", x):
            return str(int(x.split(".")[0]))
    except (ValueError, OverflowError):
        pass
    return x


class Aggregator:
    def __init__(self, t, details, basis):
        self.t, self.details, self.basis = t, details, basis
        self.n = 0
        self.miss = [0] * len(details)
        self.dtypes = [set() for _ in details]
        self.lexical = [collections.Counter() for _ in details]
        self.ids = {i: set() for i, c in enumerate(details) if "identifier" in c["column_roles"]}
        self.id_nonmissing = collections.Counter()
        self.cats = {i: collections.Counter() for i, c in enumerate(details)
            if "identifier" not in c["column_roles"] and
            any(r in c["column_roles"] for r in ("outcome_candidate", "demographic_candidate",
                                                 "time_candidate", "site_candidate"))}
        self.cat_overflow = set()
        self.id_overflow = set()

    def add(self, frame):
        if not len(frame):
            return
        if len(frame.columns) != len(self.details):
            raise ValueError("Schema width changed")
        self.n += len(frame)
        for i in range(len(self.details)):
            s = frame.iloc[:, i]
            self.dtypes[i].add(str(s.dtype))
            # Do not assume coded survey values (7/9/77/99 etc.) are missing.
            if pd.api.types.is_object_dtype(s.dtype) or pd.api.types.is_string_dtype(s.dtype):
                z = s.astype("string")
                m = s.isna() | z.str.strip().str.lower().isin(MISSING)
            else:
                m = s.isna()
            self.miss[i] += int(m.sum())
            # Character storage does not establish semantic type. Inspect a
            # bounded nonmissing sample for numeric-looking text, retaining no values.
            if s.dtype == object or pd.api.types.is_string_dtype(s.dtype):
                left = max(0, ARGS.sample_rows - self.lexical[i]["tested"])
                if left:
                    check = s[~m].iloc[:left].astype(str)
                    numeric = pd.to_numeric(check, errors="coerce").notna().sum()
                    self.lexical[i]["tested"] += len(check)
                    self.lexical[i]["numeric_like"] += int(numeric)
            if i in self.ids:
                non = s[~m]
                self.id_nonmissing[i] += len(non)
                if i not in self.id_overflow:
                    self.ids[i].update(clean_id(x) for x in non.tolist())
                    if len(self.ids[i]) > ARGS.max_distinct_ids:
                        self.ids[i].clear()
                        self.id_overflow.add(i)
            if i in self.cats and i not in self.cat_overflow:
                non = s[~m]
                counts = non.astype(str).value_counts()
                if len(counts) > ARGS.max_category_levels:
                    self.cat_overflow.add(i)
                    self.cats[i].clear()
                    continue
                self.cats[i].update({str(k): int(v) for k, v in counts.items()})
                if len(self.cats[i]) > ARGS.max_category_levels:
                    self.cat_overflow.add(i)
                    self.cats[i].clear()

    def finish(self):
        t = self.t
        t["profile_rows"] = self.n
        for i, c in enumerate(self.details):
            lex = self.lexical[i]
            dtype_note = "|".join(sorted(self.dtypes[i]))
            if lex["tested"]:
                typ = ("numeric-like" if lex["numeric_like"] == lex["tested"] else
                       "text-like" if lex["numeric_like"] == 0 else "mixed numeric/text")
                dtype_note += f"; {typ} in {lex['tested']} nonmissing sampled values"
            c.update({"observed_dtype": dtype_note,
                      "profile_rows": self.n, "missing_count": self.miss[i],
                      "missing_fraction": round(self.miss[i]/self.n, 6) if self.n else None,
                      "stats_basis": self.basis})
            if i in self.ids:
                values = self.ids[i]
                overflow = i in self.id_overflow
                non = self.id_nonmissing[i]
                ID_STATS.append({"table_id": t["table_id"], "family": t["family"],
                    "relative_path": t["relative_path"], "unit": t["unit"],
                    "id_column": c["column_name"], "profile_rows": self.n,
                    "nonmissing_ids": non, "unique_ids": None if overflow else len(values),
                    "repeated_id_rows": None if overflow else non-len(values),
                    "count_basis": self.basis if not overflow else "distinct_limit_exceeded"})
                # Only compare known ID namespaces, never arbitrary 'id' across cohorts.
                key = norm(c["column_name"])
                if (self.basis == "full" and not overflow and values and
                    (t["family"], key) in {("HRS","hhidpn"), ("HRS","rahhidpn"),
                        ("NHANES","seqn"), ("NHANES","seqn_cycle_key"),
                        ("LOCAL_COVID","patient_id"), ("LOCAL_COVID","participant_id"),
                        ("UCI_HEART","id")}):
                    ID_SETS.append((t["table_id"], t["family"], key, values))
            if i in self.cats:
                overflow = i in self.cat_overflow
                counts = sorted(self.cats[i].values(), reverse=True) if not overflow else []
                CATEGORY_STATS.append({"table_id": t["table_id"], "family": t["family"],
                    "relative_path": t["relative_path"], "unit": t["unit"],
                    "column_name": c["column_name"], "column_roles": c["column_roles"],
                    "profile_rows": self.n, "nonmissing_count": self.n-self.miss[i],
                    "distinct_count": None if overflow else len(counts),
                    "anonymous_category_counts_desc": counts if not overflow else None,
                    "minority_fraction": round(min(counts)/sum(counts), 6)
                        if len(counts) >= 2 and sum(counts) else None,
                    "count_basis": self.basis if not overflow else "category_limit_exceeded"})


def dataframes(file, unit, frames, columns, known_rows=None, basis="full",
               schema_origin="", note="", labels=None, dtypes=None):
    t, details = table_row(file, unit, columns, known_rows,
                           "metadata" if known_rows is not None else "unknown",
                           "profiled", note, labels, dtypes, schema_origin)
    ag = Aggregator(t, details, basis)
    try:
        for f in frames:
            if basis == "sample":
                f = f.iloc[:max(0, ARGS.sample_rows-ag.n)]
            ag.add(f)
            if basis == "sample" and ag.n >= ARGS.sample_rows:
                break
        if basis == "full":
            t["row_count"] = ag.n
            t["row_count_basis"] = "exact_profiled_records"
            if known_rows is not None and int(known_rows) != ag.n:
                t["profile_note"] += " Metadata and counted rows differ; inspect."
        ag.finish()
    except Exception as e:
        t["profile_status"] = "partial_profile_error"
        t["profile_note"] += " " + summarize_error(e)
        issue(file["relative_path"], "profile", summarize_error(e), unit)
        # Partial results must never be labelled full.
        ag.basis = "partial"
        ag.finish()
        return t
    return t


def text_encoding(file):
    with file.open("rb") as f:
        head = f.read(65536)
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    try:
        head.decode("utf-8-sig")
        return "utf-8-sig"
    except UnicodeDecodeError:
        return "cp1252"


def csv_profile(file, path):
    ext = extension(path)
    gz = ext.endswith(".gz")
    op = gzip.open if gz else open
    with op(path, "rb") as f:
        head = f.read(65536)
    if not head:
        return table_row(file, "", [], 0, "exact", "empty", "Empty file.")[0]
    encoding = "utf-16" if head.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    try:
        sample = head.decode(encoding)
    except UnicodeDecodeError:
        encoding = "cp1252"
        sample = head.decode(encoding, errors="replace")
    if "\x00" in sample:
        return table_row(file, "", [], None, "unknown", "not_tabular", "Binary-like text file.")[0]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
        quotechar = dialect.quotechar or '"'
        doublequote = dialect.doublequote
        skipinitialspace = dialect.skipinitialspace
    except csv.Error:
        delimiter = "\t" if ext in {".tsv", ".tab", ".tsv.gz"} else max(
            [",", ";", "\t", "|"], key=sample.count)
        if sample.count(delimiter) == 0:
            return table_row(file, "", [], None, "unknown", "not_tabular",
                             "No recognizable tabular delimiter.")[0]
        quotechar = '"'
        doublequote = True
        skipinitialspace = False
    with op(path, "rt", encoding=encoding, errors="strict", newline="") as f:
        reader = csv.reader(f, delimiter=delimiter, quotechar=quotechar,
                            doublequote=doublequote, skipinitialspace=skipinitialspace)
        raw_iter = (r for r in reader if any(str(x).strip() for x in r))
        first = next(raw_iter, None)
        if first is None:
            return table_row(file, "", [], 0, "exact", "empty", "Empty table.")[0]
        ncols = len(first)
        if ncols < 2:
            return table_row(file, "", [], None, "unknown", "not_tabular",
                             "Single field; manual review.")[0]
        # Source-specific schema for the standard, headerless UCI processed files.
        if UCI_FILE.match(path.name) and ncols == 14:
            columns = UCI14
            rows = itertools.chain([first], raw_iter)
            origin = "UCI documented 14-column headerless layout (verify against codebook)"
        else:
            plausible = sum(bool(re.fullmatch(r"[A-Za-z_][\w ./()%+\-]{0,100}", str(v).strip())) for v in first)
            recognized = sum(bool(column_roles(x)) or norm(x) in {"bmi","wbc","chol","cp","trestbps"} for x in first)
            try:
                guessed_header = csv.Sniffer().has_header(sample)
            except csv.Error:
                guessed_header = False
            explicit_header = plausible >= max(1, ncols*0.6) and (recognized > 0 or guessed_header)
            if explicit_header:
                columns = [short(v) if str(v).strip() else f"unnamed_{i+1}" for i, v in enumerate(first)]
                rows = raw_iter
                origin = "inferred header; verify"
            else:
                columns = [f"column_{i+1}" for i in range(ncols)]
                rows = itertools.chain([first], raw_iter)
                origin = "no reliable header; generic names"
        ragged = 0
        def frames():
            nonlocal ragged
            batch = []
            for row in rows:
                if len(row) != ncols:
                    ragged += 1
                    row = (row + [""] * ncols)[:ncols]
                batch.append(row)
                if len(batch) >= ARGS.chunk_rows:
                    yield pd.DataFrame(batch, columns=columns)
                    batch = []
            if batch:
                yield pd.DataFrame(batch, columns=columns)
        # Stream complete CSVs by default, even when larger than memory.
        t = dataframes(file, "", frames(), columns, schema_origin=origin,
                       note=f"Encoding={encoding}; delimiter={repr(delimiter)}. Inferred schemas require confirmation.")
        if ragged:
            t["profile_note"] += f" {ragged} ragged row(s); padded/truncated for structural counts only."
            issue(file["relative_path"], "ragged_csv", f"{ragged} ragged record(s)")
        return t


def readstat_profile(file, path, ext):
    import pyreadstat
    read = {".dta": pyreadstat.read_dta, ".xpt": pyreadstat.read_xport,
            ".sav": pyreadstat.read_sav, ".sas7bdat": pyreadstat.read_sas7bdat}[ext]
    _, meta = read(str(path), metadataonly=True)
    cols = list(meta.column_names)
    labels = dict(zip(cols, meta.column_labels or []))
    types = getattr(meta, "readstat_variable_types", {}) or {}
    n = meta.number_rows
    if file["size_bytes"] > ARGS.native_full_mib * MIB or len(cols) > ARGS.max_full_columns:
        # Large wide Stata/SAS files: metadata-only for every column; full
        # identifier-only read if supported, bounded by dataset width, not file size.
        t, _ = table_row(file, "", cols, n, "native_metadata" if n is not None else "unknown",
            "metadata_only", "Large/wide native file; all schema metadata retained.",
            labels, types, "native file metadata")
        if ext == ".dta":
            selected = [c for c in cols if norm(c) in IDENTIFIERS]
            if selected:
                try:
                    idf, _ = read(str(path), usecols=selected)
                    # A separate table record makes clear it is an ID-only projection.
                    dataframes(file, "identifier-only projection", [idf], selected,
                               n, schema_origin="native metadata",
                               note="Full selected ID columns only; not an additional cohort.")
                except Exception as e:
                    issue(file["relative_path"], "native_id_projection", summarize_error(e))
        return
    # XPT metadata frequently omits number_rows; stream the actual records.
    # Readstat chunks avoid whole-file materialization.
    frames = (df for df, _ in pyreadstat.read_file_in_chunks(
        read, str(path), chunksize=ARGS.chunk_rows))
    # Force first decode before creating table metadata so pandas fallback can run.
    first = next(frames, None)
    frames = itertools.chain([first], frames) if first is not None else iter(())
    dataframes(file, "", frames, cols, n, schema_origin="native file metadata", labels=labels,
               dtypes=types, note="Native file; coded missing values not recoded.")


def native_fallback(file, path, ext):
    # Handles XPT UnicodeDecodeError or unavailable pyreadstat using pandas.
    if ext == ".xpt":
        reader = pd.read_sas(path, format="xport", encoding="latin-1",
                             chunksize=ARGS.chunk_rows)
        with reader:
            first = next(iter(reader), None)
            if first is None:
                table_row(file, "", [], 0, "exact", "empty", "Empty XPT.")
                return
            dataframes(file, "", itertools.chain([first], reader), list(first.columns),
                       schema_origin="pandas XPT reader (latin-1 fallback)",
                       note="Fallback parser; compare with CDC official documentation.")
        return
    if ext == ".dta":
        with pd.read_stata(path, iterator=True, convert_categoricals=False,
                           convert_dates=False) as reader:
            # pandas raises StopIteration for read(0) in some versions.
            # Read one record internally for native schema only; never export it.
            header = reader.read(1)
            cols = list(header.columns)
            labels = reader.variable_labels()
            n = getattr(reader, "_nobs", None)
            if n is None:
                n = getattr(reader, "nobs", None)
            dtypes = {str(c): str(v) for c, v in header.dtypes.items()}
            if file["size_bytes"] > ARGS.native_full_mib*MIB or len(cols) > ARGS.max_full_columns:
                table_row(file, "", cols, int(n) if n is not None else None,
                          "native_metadata" if n is not None else "unknown", "metadata_only",
                          "Large/wide DTA; pandas metadata fallback.",
                          labels, dtypes, "native file metadata")
                return
        with pd.read_stata(path, chunksize=ARGS.chunk_rows, convert_categoricals=False,
                           convert_dates=False) as chunks:
            dataframes(file, "", chunks, cols, n, schema_origin="pandas Stata reader",
                       labels=labels, dtypes=dtypes)
        return
    raise RuntimeError("No fallback parser for this format")


def inspect_excel(file, path, ext):
    if ext in {".xlsx", ".xlsm"}:
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True, keep_links=False)
        try:
            for ws in wb.worksheets:
                try:
                    iterator = (r for r in ws.iter_rows(values_only=True) if any(v is not None for v in r))
                    first = next(iterator, None)
                    if first is None:
                        table_row(file, ws.title, [], 0, "exact", "empty", "Empty worksheet.")
                        continue
                    # Do not export probable first patient row as column names.
                    nonblank = [v for v in first if v is not None]
                    has_header = bool(nonblank) and all(isinstance(v, str) for v in nonblank) and any(
                        bool(column_roles(v)) for v in nonblank)
                    if not has_header:
                        # Conventional textual header, with no numeric cells.
                        has_header = bool(nonblank) and all(isinstance(v, str) and
                            re.fullmatch(r"[A-Za-z_][\w ./()%+\-]{0,100}", v.strip()) for v in nonblank)
                    cols = [short(v) if v is not None else f"unnamed_{i+1}" for i,v in enumerate(first)] if has_header else [
                        f"column_{i+1}" for i in range(len(first))]
                    seq = iterator if has_header else itertools.chain([first],iterator)
                    def frames():
                        while True:
                            batch = list(itertools.islice(seq, ARGS.chunk_rows))
                            if not batch: break
                            yield pd.DataFrame([(list(r)+[None]*len(cols))[:len(cols)] for r in batch],columns=cols)
                    dataframes(file, ws.title, frames(), cols,
                               schema_origin="inferred worksheet header" if has_header else "generic column names",
                               note="Nonblank worksheet rows counted; cached formula values only.")
                except Exception as e:
                    issue(file["relative_path"], "excel_sheet", summarize_error(e), ws.title)
        finally:
            wb.close()
    else:
        with pd.ExcelFile(path) as book:
            for sheet in book.sheet_names:
                try:
                    df = pd.read_excel(book, sheet_name=sheet)
                    dataframes(file, sheet, [df], list(df.columns), schema_origin="inferred worksheet header")
                except Exception as e:
                    issue(file["relative_path"], "excel_sheet", summarize_error(e), sheet)


def inspect_table(file, path):
    ext = file["extension"]
    try:
        if ext in {".csv", ".csv.gz", ".tsv", ".tsv.gz", ".tab", ".txt", ".data", ".dat"}:
            if ext == ".txt" and DOC_NAME.search(path.name):
                return
            csv_profile(file, path)
        elif ext in {".dta", ".xpt", ".sav", ".sas7bdat"}:
            before = len(TABLES)
            try:
                readstat_profile(file, path, ext)
            except Exception as e:
                issue(file["relative_path"], "readstat_fallback", summarize_error(e))
                if len(TABLES) == before:
                    native_fallback(file, path, ext)
                else:
                    raise
        elif ext in {".xlsx", ".xlsm", ".xls"}:
            inspect_excel(file, path, ext)
        elif ext == ".parquet":
            import pyarrow.parquet as pq
            p = pq.ParquetFile(path)
            cols = p.schema_arrow.names
            frames = (b.to_pandas() for b in p.iter_batches(batch_size=ARGS.chunk_rows))
            dataframes(file, "", frames, cols, p.metadata.num_rows, schema_origin="Parquet metadata")
        elif ext == ".feather":
            if file["size_bytes"] > ARGS.native_full_mib*MIB:
                table_row(file, "", [], None, "unknown", "inventory_only", "Large Feather file; not materialized.")
            else:
                df = pd.read_feather(path)
                dataframes(file, "", [df], list(df.columns), schema_origin="Feather schema")
        elif ext in {".jsonl", ".ndjson"}:
            chunks = pd.read_json(path, lines=True, chunksize=ARGS.chunk_rows)
            first = next(iter(chunks), None)
            if first is not None:
                dataframes(file, "", itertools.chain([first],chunks), list(first.columns),
                           schema_origin="first JSON Lines chunk")
        elif ext == ".json":
            if file["size_bytes"] > ARGS.native_full_mib*MIB:
                table_row(file, "", [], None, "unknown", "inventory_only", "Large JSON; manual review.")
            else:
                with path.open(encoding="utf-8-sig") as f:
                    obj = json.load(f)
                if isinstance(obj, list) and (not obj or all(isinstance(x,dict) for x in obj)):
                    df = pd.DataFrame(obj)
                    dataframes(file, "", [df], list(df.columns), schema_origin="JSON record array")
                else:
                    table_row(file, "", [], None, "unknown", "not_tabular", "JSON metadata or nested structure.")
    except Exception as e:
        issue(file["relative_path"], "table_inspection", summarize_error(e))
        if not any(t["file_id"] == file["file_id"] for t in TABLES):
            table_row(file, "", [], None, "unknown", "profile_error", summarize_error(e))


def inspect_archive(file, path):
    # Never extract or execute archive contents. Listing includes all ZIP members,
    # including directories, original paths and compressed/uncompressed sizes.
    if file["extension"] != ".zip":
        issue(file["relative_path"], "archive", "Non-ZIP archive inventoried; contents not enumerated.")
        return
    try:
        with zipfile.ZipFile(path) as z:
            for m in z.infolist():
                MEMBERS.append({"file_id": file["file_id"], "relative_path": file["relative_path"],
                    "member": m.filename, "is_directory": m.is_dir(),
                    "member_extension": extension(m.filename), "uncompressed_bytes": m.file_size,
                    "compressed_bytes": m.compress_size, "crc32": f"{m.CRC:08x}",
                    "family": family(file["relative_path"] + "/" + m.filename),
                    "tabular_candidate": extension(m.filename) in TABULAR,
                    "note": "Archive member listed, not extracted or profiled."})
    except Exception as e:
        issue(file["relative_path"], "zip", summarize_error(e))


def dirscan():
    count = 0
    def onerror(e):
        issue(getattr(e, "filename", "") or "", "directory_walk", summarize_error(e))
    for d, dirs, files in os.walk(ROOT, topdown=True, followlinks=False, onerror=onerror):
        directory = Path(d)
        rel = directory.relative_to(ROOT).as_posix()
        dirs.sort(key=str.casefold)
        files.sort(key=str.casefold)
        keep = []
        for x in dirs:
            p = directory/x
            if p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction()):
                issue(p.relative_to(ROOT).as_posix(), "directory_walk", "Symlink/junction not followed.")
            else:
                keep.append(x)
        dirs[:] = keep
        f_entry = {"relative_path": rel, "depth": len(directory.relative_to(ROOT).parts),
                   "family_hint": family(rel), "immediate_subfolders": len(dirs),
                   "immediate_files": len(files), "immediate_bytes": 0}
        FOLDERS.append(f_entry)
        for name in files:
            p = directory/name
            r = p.relative_to(ROOT).as_posix()
            count += 1
            if p.is_symlink():
                issue(r, "file", "Symlink not followed.")
                continue
            try:
                s = p.stat()
            except OSError as e:
                issue(r, "stat", summarize_error(e))
                continue
            e = extension(p)
            file = {"file_id": f"F{len(FILES)+1:06d}", "relative_path": r,
                    "absolute_path": str(p), "parent_folder": rel, "name": name,
                    "extension": e, "size_bytes": s.st_size,
                    "modified_time": dt.datetime.fromtimestamp(s.st_mtime).isoformat(timespec="seconds"),
                    "family_hint": family(r), "file_role":
                        "archive" if e in ARCHIVES else "documentation" if e in DOCUMENTS or DOC_NAME.search(name) else
                        "tabular_candidate" if e in TABULAR else "other",
                    "derived_filename_clue": bool(DERIVED_NAME.search(name)),
                    "sha256": "", "hash_status": "not_attempted", "duplicate_of": ""}
            f_entry["immediate_bytes"] += s.st_size
            FILES.append(file)
            if ARGS.hash_max_mib and s.st_size <= ARGS.hash_max_mib*MIB:
                try:
                    file["sha256"] = sha256(p)
                    file["hash_status"] = "computed"
                except OSError as exc:
                    file["hash_status"] = "error"
                    issue(r, "hash", summarize_error(exc))
            else:
                file["hash_status"] = "disabled_or_size_limit"
            if e in ARCHIVES:
                inspect_archive(file, p)
            elif e in TABULAR and file["file_role"] != "documentation":
                inspect_table(file, p)
            if count % 20 == 0:
                print(f"  {count:,} files seen; {len(TABLES):,} tables; {time.monotonic()-START:.0f}s", flush=True)
        print(f"[FOLDER] {rel} | {len(files)} file(s)", flush=True)


def exact_duplicates():
    groups = {}
    for f in FILES:
        h = f["sha256"]
        if not h:
            continue
        if h in groups:
            f["duplicate_of"] = groups[h]
        else:
            groups[h] = f["file_id"]
    return [f for f in FILES if f["duplicate_of"]]


def overlaps():
    groups = collections.defaultdict(list)
    for table_id, fam, key, ids in ID_SETS:
        groups[(fam,key)].append((table_id,ids))
    results = []
    for (fam,key), entries in groups.items():
        for (a,x),(b,y) in itertools.combinations(entries,2):
            if len(results) >= ARGS.max_overlap_pairs:
                issue(".", "identifier_overlap", "Pairwise report limit reached; not all pairs compared.")
                return results
            intersection = len(x & y)
            results.append({"family": fam, "id_namespace": key, "table_a": a, "table_b": b,
                            "unique_a": len(x), "unique_b": len(y), "overlap": intersection,
                            "fraction_a": round(intersection/len(x),6),
                            "fraction_b": round(intersection/len(y),6),
                            "interpretation": "Shared identifiers; expected for modules/versions. Not proof of independent cohorts."})
    return results


def write_reports(out):
    duplicates = exact_duplicates()
    comparison = overlaps()
    by_id = {f["file_id"]:f for f in FILES}
    table_by_file = collections.defaultdict(list)
    for t in TABLES:
        table_by_file[t["file_id"]].append(t)
    for f in FILES:
        f["table_count"] = len(table_by_file[f["file_id"]])
        fs = set(t["family"] for t in table_by_file[f["file_id"]]) - {"UNASSIGNED"}
        if not fs:
            f["family"] = f["family_hint"]
        else:
            f["family"] = fs.pop() if len(fs)==1 else "AMBIGUOUS"
    file_fields = ["file_id","family","family_hint","relative_path","absolute_path","parent_folder",
        "name","extension","file_role","derived_filename_clue","size_bytes","modified_time",
        "sha256","hash_status","duplicate_of","table_count"]
    table_fields = ["table_id","file_id","family","relative_path","unit","row_count","row_count_basis",
        "column_count","profile_rows","profile_status","schema_origin","profile_note","identifier_columns",
        "outcome_candidates","demographic_candidates","temporal_candidates","site_candidates",
        "proxy_review_columns","duplicate_column_names"]
    save_csv(out/"01_Folder_Structure.csv", FOLDERS,
             ["relative_path","depth","family_hint","immediate_subfolders","immediate_files","immediate_bytes"])
    save_csv(out/"02_File_Inventory.csv", FILES, file_fields)
    save_csv(out/"03_Archive_Contents.csv", MEMBERS, ["file_id","relative_path","member","is_directory",
          "member_extension","uncompressed_bytes","compressed_bytes","crc32","family","tabular_candidate","note"])
    save_csv(out/"04_Table_Inventory.csv", TABLES, table_fields)
    save_csv(out/"05_Column_Dictionary.csv", COLUMNS, ["table_id","file_id","family","column_index",
           "column_name","column_roles","declared_type","variable_label","observed_dtype",
           "profile_rows","missing_count","missing_fraction","stats_basis"])
    save_csv(out/"06_Identifier_Profile.csv", ID_STATS, ["table_id","family","relative_path","unit","id_column",
           "profile_rows","nonmissing_ids","unique_ids","repeated_id_rows","count_basis"])
    save_csv(out/"07_Outcome_Demographic_Temporal_Clues.csv", CATEGORY_STATS,
           ["table_id","family","relative_path","unit","column_name","column_roles","profile_rows",
            "nonmissing_count","distinct_count","anonymous_category_counts_desc","minority_fraction","count_basis"])
    save_csv(out/"08_Identifier_Overlap.csv", comparison,
           ["family","id_namespace","table_a","table_b","unique_a","unique_b",
            "overlap","fraction_a","fraction_b","interpretation"])
    save_csv(out/"09_Exact_Duplicates.csv", duplicates, file_fields)
    save_csv(out/"10_Inspection_Issues.csv", ISSUES, ["relative_path","unit","stage","reason"])
    groups = []
    for fam in FAMILIES:
        f = [x for x in FILES if x["family"]==fam]
        t = [x for x in TABLES if x["family"]==fam]
        groups.append({"family":fam,"files":len(f),"tables":len(t),
                       "profiled_tables":sum(x["profile_status"]=="profiled" for x in t),
                       "metadata_only_tables":sum(x["profile_status"]=="metadata_only" for x in t),
                       "archive_members":sum(x["family"]==fam for x in MEMBERS),
                       "unique_file_bytes":sum(x["size_bytes"] for x in f if not x["duplicate_of"])})
    save_csv(out/"11_Dataset_Family_Summary.csv", groups,
           ["family","files","tables","profiled_tables","metadata_only_tables","archive_members","unique_file_bytes"])
    with (out/"12_Folder_Tree.txt").open("w", encoding="utf-8") as f:
        f.write(str(ROOT)+"\n")
        # Indented hierarchy plus each immediate file; relative paths remain in CSV.
        by_parent = collections.defaultdict(list)
        for x in FILES: by_parent[x["parent_folder"]].append(x)
        children = collections.defaultdict(list)
        for d in FOLDERS:
            if d["relative_path"]!=".":
                children[Path(d["relative_path"]).parent.as_posix()].append(d)
        def tree(parent, depth):
            for x in sorted(by_parent[parent],key=lambda v:v["name"].casefold()):
                f.write("  "*depth + x["name"] + f" ({x['size_bytes']:,} B)\n")
            for d in sorted(children[parent],key=lambda v:v["relative_path"].casefold()):
                f.write("  "*depth + Path(d["relative_path"]).name + "/\n")
                tree(d["relative_path"],depth+1)
        tree(".",1)
    summary = {"data_root":str(ROOT),"generated_at":dt.datetime.now().astimezone().isoformat(),
        "folders":len(FOLDERS),"files":len(FILES),"archive_members":len(MEMBERS),
        "tables":len(TABLES),"columns":len(COLUMNS),"exact_duplicate_files":len(duplicates),
        "identifier_overlap_pairs":len(comparison),"issues":len(ISSUES),
        "table_statuses":dict(collections.Counter(t["profile_status"] for t in TABLES)),
        "family_summary":groups,
        "limits":{"chunk_rows":ARGS.chunk_rows,"native_full_mib":ARGS.native_full_mib,
                  "max_full_columns":ARGS.max_full_columns,"hash_max_mib":ARGS.hash_max_mib,
                  "max_distinct_ids":ARGS.max_distinct_ids,"max_category_levels":ARGS.max_category_levels,
                  "max_overlap_pairs":ARGS.max_overlap_pairs},
        "notes":["All outputs are aggregate/schema metadata; no patient rows or identifiers exported.",
                 "Do not sum table row counts: repeated releases, modules, partitions and person-waves can overlap.",
                 "Identifier counts describe records, not automatically eligible independent participants.",
                 "Coded survey missing values and target definitions require codebook review.",
                 "File family and column roles are heuristic; no eligibility or leakage certification.",
                 "Archive members are listed, not extracted. Large native files may be metadata-only.",
                 "The original COVID cohort is retained as a separate local methodology verification study."]}
    with (out/"13_Scan_Summary.json").open("w",encoding="utf-8") as f:
        json.dump(summary,f,ensure_ascii=False,indent=2)
    with (out/"14_Read_First.txt").open("w",encoding="utf-8") as f:
        f.write("PHASE 02: CONSOLIDATED FOUR-DATASET STRUCTURAL INVENTORY\n"+"="*65+"\n")
        f.write(f"Root: {ROOT}\nFolders: {len(FOLDERS):,}; Files: {len(FILES):,}; Tables: {len(TABLES):,}; ZIP entries: {len(MEMBERS):,}\n")
        for g in groups:
            f.write(f"{g['family']:14s}: {g['files']:5d} files | {g['tables']:5d} tables | {g['profiled_tables']:5d} profiled | {g['metadata_only_tables']:5d} metadata-only\n")
        f.write("\nNotable tables in the four families (up to 20 per family; not an eligibility ranking):\n")
        for fam in FAMILIES[:4]:
            f.write(f"\n{fam}\n")
            ts=[x for x in TABLES if x["family"]==fam and x["column_count"]]
            ts.sort(key=lambda x:(x["unit"]=="identifier-only projection",
                                 -int(x["row_count"] or 0),x["relative_path"].casefold()))
            for t in ts[:20]:
                f.write(f"{t['table_id']} | rows={t['row_count']} ({t['row_count_basis']}) | columns={t['column_count']} | {t['relative_path']} {t['unit']}\n")
        f.write("\nRead 01, 02, 04, 05, 06, 08, 10 and 11 before defining final cohorts.\n")
        f.write(f"Exact duplicate files: {len(duplicates)}; issues: {len(ISSUES)}.\n\n")
        for s in summary["notes"]: f.write("- "+s+"\n")


def main():
    global ARGS, ROOT
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data",default=str(DEFAULT_DATA),help="Consolidated input Data directory.")
    parser.add_argument("--results",default=str(DEFAULT_RESULTS),help="Parent Results directory.")
    parser.add_argument("--chunk-rows",type=int,default=10000)
    parser.add_argument("--sample-rows",type=int,default=2000)
    parser.add_argument("--native-full-mib",type=int,default=256,
                        help="Large native Stata/SAS files above this size receive metadata-only inspection.")
    parser.add_argument("--max-full-columns",type=int,default=1000,
                        help="Wide Stata/SAS tables above this column count receive metadata-only inspection.")
    parser.add_argument("--hash-max-mib",type=int,default=2048,
                        help="Hash files up to this size; 0 disables hashing.")
    parser.add_argument("--max-distinct-ids",type=int,default=1000000)
    parser.add_argument("--max-category-levels",type=int,default=100)
    parser.add_argument("--max-overlap-pairs",type=int,default=5000)
    ARGS=parser.parse_args()
    for name in ("chunk_rows","sample_rows","native_full_mib","max_full_columns",
                 "max_distinct_ids","max_category_levels","max_overlap_pairs"):
        if getattr(ARGS,name)<1: parser.error(f"--{name.replace('_','-')} must be positive.")
    if ARGS.hash_max_mib<0: parser.error("--hash-max-mib must be nonnegative.")
    ROOT=Path(ARGS.data).expanduser().resolve()
    results=Path(ARGS.results).expanduser().resolve()
    if not ROOT.is_dir():
        parser.error(f"Data directory does not exist: {ROOT}")
    if results==ROOT or ROOT in results.parents:
        parser.error("Results directory must be outside Data (read-only inputs).")
    out=results/("02_Structure_Audit_"+dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    print("Read-only consolidated data inspection",flush=True)
    print(f"Input: {ROOT}\nOutput: {out}",flush=True)
    dirscan()
    write_reports(out)
    print(f"\n[DONE] {len(FILES):,} files; {len(TABLES):,} table records; {len(ISSUES):,} issues.",flush=True)
    print(f"Start with: {out/'14_Read_First.txt'}",flush=True)
    return 0


if __name__=="__main__":
    sys.exit(main())
