
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 03: Dataset Provenance and Integrity Verification

Target journal: Informatics in Medicine Unlocked (IMU)

Dataset hierarchy:
    1. HRS: Primary longitudinal dataset
    2. UCI Heart Disease: Primary classification dataset
    3. NHANES: Complementary benchmark
    4. Original clinical dataset: Local verification

This script performs read-only dataset auditing.
No model training, imputation, oversampling, source modification,
or patient-level data export is performed.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT = Path(
    r"D:\48\481\New Papers"
    r"\Enhancing Fidelity_KSII_Transaction-Rejected"
    r"\KSII_TIIS_Word_Template"
)

HRS = "HRS"
UCI = "UCI"
NH = "NHANES"
LOCAL = "LOCAL"

ROLE = {
    HRS: "main_baseline",
    UCI: "main_baseline",
    NH: "benchmark",
    LOCAL: "local_verification",
}

SOURCES = {
    HRS: (
        "https://hrsdata.isr.umich.edu/data-products/"
        "rand-hrs-archived-data-products"
    ),
    UCI: (
        "https://archive.ics.uci.edu/dataset/45/heart+disease"
    ),
    NH: (
        "https://wwwn.cdc.gov/nchs/nhanes/"
        "continuousnhanes/default.aspx?Cycle=2017-2020"
    ),
    LOCAL: (
        "Local institutional records; source and ethics "
        "must be verified by investigators."
    ),
}

CDC = {
    "2017-March_2020_PrePandemic": {
        "demo": "Demographics/P_DEMO.xpt",
        "mcq": "Questionnaire/P_MCQ.xpt",
        "official": (
            "https://wwwn.cdc.gov/Nchs/Data/Nhanes/"
            "Public/2017/DataFiles/P_MCQ.htm"
        ),
        "expected_demo": 15560,
        "expected_mcq": 14986,
        "expected_yes": 423,
        "expected_no": 8781,
        "expected_unknown": 28,
        "components": {
            "BMX": "Examination/P_BMX.xpt",
            "BPXO": "Examination/P_BPXO.xpt",
            "GHB": "Laboratory/P_GHB.xpt",
            "GLU": "Laboratory/P_GLU.xpt",
            "HDL": "Laboratory/P_HDL.xpt",
            "TCHOL": "Laboratory/P_TCHOL.xpt",
            "TRIGLY": "Laboratory/P_TRIGLY.xpt",
            "SMQ": "Questionnaire/P_SMQ.xpt",
            "PAQ": "Questionnaire/P_PAQ.xpt",
            "BPQ": "Questionnaire/P_BPQ.xpt",
        },
    },
    "2021-August_2023": {
        "demo": "Demographics/DEMO_L.xpt",
        "mcq": "Questionnaire/MCQ_L.xpt",
        "official": (
            "https://wwwn.cdc.gov/Nchs/Data/Nhanes/"
            "Public/2021/DataFiles/MCQ_L.htm"
        ),
        "expected_demo": 11933,
        "expected_mcq": 11744,
        "expected_yes": 402,
        "expected_no": 7371,
        "expected_unknown": 34,
        "components": {
            "BMX": "Examination/BMX_L.xpt",
            "BPXO": "Examination/BPXO_L.xpt",
            "GHB": "Laboratory/GHB_L.xpt",
            "GLU": "Laboratory/GLU_L.xpt",
            "HDL": "Laboratory/HDL_L.xpt",
            "TCHOL": "Laboratory/TCHOL_L.xpt",
            "TRIGLY": "Laboratory/TRIGLY_L.xpt",
            "SMQ": "Questionnaire/SMQ_L.xpt",
            "PAQ": "Questionnaire/PAQ_L.xpt",
            "BPQ": "Questionnaire/BPQ_L.xpt",
        },
    },
}

UCI_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak",
    "slope", "ca", "thal", "num",
]

SITES = [
    ("Cleveland", "processed.cleveland.data", 303),
    ("Hungary", "processed.hungarian.data", 294),
    ("Switzerland", "processed.switzerland.data", 123),
    ("VA Long Beach", "processed.va.data", 200),
]

MISSING_STR = {
    "", "?", ".", "nan", "none", "null",
    "na", "n/a", "<na>",
}

WAVE_FIELDS = [
    "iwstat", "iwendy", "iwendm", "agey_b", "bmi",
    "conde", "hibpe", "diabe", "hearte", "heart",
    "hearts", "heartf", "hearte2", "stroke", "arthre",
    "cesd", "mobila", "lgmusa", "adl5a", "adl6a",
    "grossa", "finea", "iadl5a",
]

HRS_MAP = {
    "age": "agey_b",
    "bmi": "bmi",
    "conde": "conde",
    "hypertension": "hibpe",
    "diabetes": "diabe",
    "heart_disease": "hearte",
    "stroke": "stroke",
    "arthritis": "arthre",
    "cesd": "cesd",
    "mobility_index": "mobila",
    "large_muscle_index": "lgmusa",
    "adl5_index": "adl5a",
    "adl6_index": "adl6a",
    "gross_motor_index": "grossa",
    "fine_motor_index": "finea",
    "iadl5_index": "iadl5a",
}

ARGS = None
DATA = None
OUT = None

REPORTS = collections.defaultdict(list)
CHECKS = []
MANIFEST = {}
PRIOR = {}

START = time.monotonic()


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def scalar(x):

    if x is None or pd.isna(x):
        return ""

    if isinstance(x, (np.integer, int)):
        return int(x)

    if isinstance(x, (np.floating, float)):
        return (
            int(x)
            if math.isfinite(float(x)) and float(x).is_integer()
            else float(x)
        )

    return str(x).strip()


def canon(s):

    if s is None or pd.isna(s):
        return ""

    t = str(s).strip()

    if t.lower() in MISSING_STR:
        return ""

    try:
        if re.fullmatch(r"[+-]?\d+(?:\.0+)?", t):
            return str(int(t.split(".")[0]))

        if re.fullmatch(
            r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?",
            t,
        ):
            return format(float(t), ".10g")

    except (ValueError, OverflowError):
        pass

    return t.casefold()


def norm(s):

    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(s).strip().lower(),
    ).strip("_")


def safe(v):

    if v is None:
        return ""

    if isinstance(v, (list, dict, tuple)):
        v = json.dumps(
            v,
            default=str,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    # Prevent unintended spreadsheet formula execution.
    if isinstance(v, str) and v.lstrip().startswith(
        ("=", "+", "-", "@")
    ):
        return "'" + v

    return v


def output_csv(name, rows, fallback_fields=None):

    fields = list(
        dict.fromkeys(k for x in rows for k in x)
    )

    fields = fields or (
        fallback_fields or ["dataset", "status", "note"]
    )

    with (OUT / name).open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in rows:
            writer.writerow({
                k: safe(row.get(k))
                for k in fields
            })


def check(dataset, item, state, detail):

    CHECKS.append({
        "dataset": dataset,
        "role": ROLE[dataset],
        "check": item,
        "status": state,
        "detail": str(detail),
    })

    print(
        f"[{state:7s}] {dataset}: {item} - {detail}",
        flush=True,
    )


def fail(dataset, item, e):

    # Do not export exception strings that may contain
    # patient-level information.
    check(
        dataset,
        item,
        "BLOCKED",
        type(e).__name__,
    )


def rel(p):

    try:
        return p.relative_to(DATA).as_posix()

    except ValueError:
        return str(p)


def digest_stream(f):

    h = hashlib.sha256()

    for b in iter(
        lambda: f.read(4 * 1024 * 1024),
        b"",
    ):
        h.update(b)

    return h.hexdigest()


def log_source(
    dataset,
    p,
    purpose,
    required=True,
    official=None,
):

    p = Path(p)
    key = rel(p)

    if key in MANIFEST:
        return MANIFEST[key]

    record = {
        "dataset": dataset,
        "role": ROLE[dataset],
        "relative_path": key,
        "purpose": purpose,
        "required": required,
        "source_reference": official or SOURCES[dataset],
        "exists": p.is_file(),
        "size_bytes": None,
        "sha256": "",
        "phase02_hash_match": "",
        "note": "",
    }

    MANIFEST[key] = record

    if not p.is_file():

        check(
            dataset,
            "required source" if required else "optional source",
            "BLOCKED" if required else "REVIEW",
            key + " not found",
        )

        return record

    record["size_bytes"] = p.stat().st_size

    prev = PRIOR.get(key, {})

    try:

        if not ARGS.skip_hash:

            print(
                f"[HASH] {key} "
                f"({record['size_bytes']:,} bytes)",
                flush=True,
            )

            with p.open("rb") as f:
                record["sha256"] = digest_stream(f)

            if prev.get("sha256"):

                record["phase02_hash_match"] = (
                    record["sha256"] == prev["sha256"]
                )

                if not record["phase02_hash_match"]:
                    check(
                        dataset,
                        "phase02 fingerprint",
                        "REVIEW",
                        key + " changed since Phase 02",
                    )

        else:
            record["note"] = "Hash skipped by explicit option."

    except OSError as e:

        record["note"] = type(e).__name__

        check(
            dataset,
            "fingerprint",
            "REVIEW",
            key + " hash could not be calculated",
        )

    return record


def require(p):

    if not p.is_file():
        raise FileNotFoundError(p)

    return p


def native_xpt(path):

    try:

        import pyreadstat

        df, _ = pyreadstat.read_xport(str(path))

        parser = "pyreadstat"

    except Exception:

        df = pd.read_sas(
            path,
            format="xport",
            encoding="latin-1",
        )

        parser = "pandas latin-1 fallback"

    df.columns = [
        str(c).upper() for c in df.columns
    ]

    return df, parser


def id_series(s):
    return s.map(canon)


def id_profile(dataset, unit, s):

    ids = id_series(s)
    non = ids[ids != ""]

    REPORTS["03_Identity_Integrity.csv"].append({
        "dataset": dataset,
        "unit": unit,
        "rows": len(ids),
        "nonmissing_ids": len(non),
        "unique_ids": non.nunique(),
        "repeated_id_rows": int(non.duplicated().sum()),
        "missing_ids": int((ids == "").sum()),
    })

    return ids, set(non)


def numeric(s):
    return pd.to_numeric(s, errors="coerce")


def counts(s):

    c = s.map(
        lambda x: scalar(x)
        if canon(x) != ""
        else "[missing]"
    ).value_counts(dropna=False)

    return [
        {"code": k, "n": int(v)}
        for k, v in c.items()
    ]


def count_code(s, code):
    return int((numeric(s) == code).sum())


def missing_profile(dataset, unit, df, fields=None):

    for col in fields or list(df.columns):

        if col not in df:
            continue

        s = df[col]

        if not isinstance(s, pd.Series):
            continue

        m = s.map(canon).eq("")

        REPORTS["04_Missingness_and_Ranges.csv"].append({
            "dataset": dataset,
            "unit": unit,
            "variable": col,
            "rows": len(s),
            "missing": int(m.sum()),
            "missing_fraction": (
                round(float(m.mean()), 6)
                if len(s) else None
            ),
            "note": (
                "Blank/system missing only; coded missing "
                "values require codebook verification."
            ),
        })


def subgroup(dataset, unit, name, s, y, local=False):

    a = pd.DataFrame({
        "g": s.astype(object).map(canon),
        "y": numeric(y),
    })

    a = a[a.y.isin([0, 1])]

    a.loc[a.g == "", "g"] = "[missing]"

    for key, g in a.groupby(
        "g", dropna=False, sort=True
    ):

        n = len(g)
        pos = int((g.y == 1).sum())
        neg = n - pos

        REPORTS["05_Subgroup_Outcome_Counts.csv"].append({
            "dataset": dataset,
            "unit": unit,
            "attribute": name,
            "group": key if not local else "[anonymized]",
            "n": n,
            "positive": (
                pos if not local or pos >= 5
                else "suppressed(<5)"
            ),
            "negative": (
                neg if not local or neg >= 5
                else "suppressed(<5)"
            ),
            "prevalence": (
                round(pos / n, 6)
                if n and (not local or min(pos, neg) >= 5)
                else ""
            ),
            "low_support": min(pos, neg) < 10,
        })


def phase02_prior(results):

    if ARGS.phase02_inventory:

        p = Path(ARGS.phase02_inventory)

    else:

        candidates = sorted(
            results.glob(
                "02_Structure_Audit_*/02_File_Inventory.csv"
            ),
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        )

        p = candidates[0] if candidates else None

    if p and p.is_file():

        try:

            df = pd.read_csv(
                p,
                dtype=str,
                keep_default_na=False,
            )

            for r in df.to_dict("records"):

                key = r["relative_path"].replace("\\", "/")

                PRIOR[key] = r

            print(
                f"[REFERENCE] Prior fingerprints: {p}",
                flush=True,
            )

        except Exception as e:

            print(
                "[WARNING] Prior manifest unreadable:",
                type(e).__name__,
                flush=True,
            )


# ============================================================
# 3. HRS CODEBOOK VERIFICATION
# ============================================================

def locate_pdf_codebook(path):

    try:

        import fitz

        targets = {
            "version": "rand hrs longitudinal file 2022",
            "interview_status": "iwstat",
            "ever_heart_problems": "hearte",
            "new_heart_problems": "hearts",
            "disputed_heart_status": "heartf",
            "interview_end_year": "iwendy",
        }

        hit = collections.defaultdict(list)

        with fitz.open(path) as pdf:

            for k, page in enumerate(pdf):

                text = page.get_text().lower()

                for label, needle in targets.items():

                    if needle in text:
                        hit[label].append(k + 1)

        for label, needle in targets.items():

            REPORTS[
                "06_HRS_Codebook_Page_References.csv"
            ].append({
                "topic": label,
                "search_term": needle,
                "matching_pdf_pages": hit[label],
                "note": (
                    "Search hits only; variable definitions "
                    "and codes require human review."
                ),
            })

        return len(hit)

    except Exception as e:

        check(
            HRS,
            "codebook page indexing",
            "REVIEW",
            type(e).__name__
            + "; PDF retained for manual review",
        )

        return 0


def load_hrs(path):

    try:

        import pyreadstat

        _, meta = pyreadstat.read_dta(
            str(path),
            metadataonly=True,
        )

        names = list(meta.column_names)

        n = meta.number_rows

        labels = dict(
            zip(
                meta.column_names,
                meta.column_labels or [],
            )
        )

        val_labels = (
            getattr(meta, "variable_value_labels", {})
            or {}
        )

        parser = "pyreadstat"

    except Exception:

        with pd.read_stata(
            path,
            iterator=True,
            convert_categoricals=False,
            convert_dates=False,
        ) as read:

            one = read.read(1)

            names = list(one.columns)

            n = getattr(read, "_nobs", None)

            if n is None:
                n = getattr(read, "nobs", None)

            labels = read.variable_labels()
            val_labels = read.value_labels()

        parser = "pandas fallback"

    static_cols = {
        "hhidpn", "rahhidpn", "hacohort", "ragender",
        "raracem", "raeduc", "radyear", "radmonth",
    }

    use = [
        c for c in names
        if str(c).lower() in static_cols
        or (
            re.fullmatch(
                r"r\d+[a-z0-9_]+",
                str(c).lower(),
            )
            and re.sub(
                r"^r\d+",
                "",
                str(c).lower(),
            ) in WAVE_FIELDS
        )
    ]

    waves = sorted({
        int(
            re.match(
                r"r(\d+)hearte$",
                str(c).lower(),
            ).group(1)
        )
        for c in names
        if re.fullmatch(
            r"r\d+hearte",
            str(c).lower(),
        )
    })

    if not waves:
        raise ValueError("No HRS wave-specific heart variable")

    if parser == "pyreadstat":

        raw, _ = pyreadstat.read_dta(
            str(path),
            usecols=use,
        )

    else:

        raw = pd.read_stata(
            path,
            columns=use,
            convert_categoricals=False,
            convert_dates=False,
        )

    raw.columns = [
        str(c).lower() for c in raw.columns
    ]

    for c in use:

        label_map = val_labels.get(c, {})

        if isinstance(label_map, dict):

            pairs = [
                {
                    "code": scalar(k),
                    "label": str(v),
                }
                for k, v in label_map.items()
            ]

        else:
            pairs = []

        REPORTS["07_HRS_Source_Variables.csv"].append({
            "variable": c,
            "variable_label": labels.get(c, ""),
            "value_labels": pairs,
            "parser": parser,
        })

    return raw, n, len(names), waves, parser


# ============================================================
# 4. HRS LONGITUDINAL INTEGRITY
# ============================================================

def hrs_audit():

    base = DATA / "HRS"

    p = base / "raw" / "randhrs1992_2022v1.dta"

    pdf = base / "raw" / "randhrs1992_2022v1.pdf"

    arc = base / "raw" / "randhrs1992_2022v1_STATA.zip"

    long = (
        base / "processed"
        / "HRS_long_wave_candidate_dataset_1992_2022.csv"
    )

    snap = (
        base / "processed"
        / "HRS_wave16_2022_candidate_snapshot.csv"
    )

    old = (
        base / "processed"
        / "HRS_external_dataset_2022_clean.csv"
    )

    files = [
        (p, "Archived RAND V1 native source", True),
        (pdf, "V1 codebook", True),
        (arc, "Original archive", False),
        (long, "Previous long-format derivation", False),
        (snap, "Previous 2022 snapshot", False),
        (old, "Previous 2022 derived table", False),
    ]

    for q, purpose, required in files:

        log_source(HRS, q, purpose, required)

    if pdf.exists():
        locate_pdf_codebook(pdf)

    # Verify that the extracted Stata file matches
    # the corresponding original archive member.

    if (
        arc.exists()
        and p.exists()
        and not ARGS.skip_hash
        and not ARGS.skip_archive_check
    ):

        try:

            with zipfile.ZipFile(arc) as z:

                members = [
                    x for x in z.infolist()
                    if Path(x.filename).name.lower()
                    == p.name.lower()
                ]

                if len(members) == 1:

                    print(
                        "[HRS] Comparing archive-member SHA-256 "
                        "with Stata source ...",
                        flush=True,
                    )

                    with z.open(members[0]) as f:
                        h = digest_stream(f)

                    same = (
                        h == MANIFEST[rel(p)]["sha256"]
                    )

                    check(
                        HRS,
                        "archive/member consistency",
                        "PASS" if same else "BLOCKED",
                        (
                            "Extracted native file matches archive."
                            if same else
                            "Archive and extracted source differ."
                        ),
                    )

                else:

                    check(
                        HRS,
                        "archive/member consistency",
                        "REVIEW",
                        "Expected exactly one matching Stata member.",
                    )

        except Exception as e:
            fail(HRS, "archive/member consistency", e)

    try:

        raw, n, width, waves, parser = load_hrs(
            require(p)
        )

    except Exception as e:

        fail(HRS, "read native source", e)
        return

    if "hhidpn" not in raw:

        check(
            HRS,
            "participant identifier",
            "BLOCKED",
            "hhidpn unavailable",
        )

        return

    ids, identity = id_profile(
        HRS,
        "native_stata",
        raw.hhidpn,
    )

    raw = raw.copy()
    raw["_id"] = ids

    expected_structure = (
        len(raw) == 45234
        and width == 19880
        and ids.nunique() == len(raw)
        and not ids.eq("").any()
    )

    check(
        HRS,
        "native structure",
        "PASS" if expected_structure else "REVIEW",
        (
            f"{len(raw):,} rows; "
            f"{width:,} fields; "
            f"{len(identity):,} unique nonmissing IDs; "
            f"parser={parser}; waves={waves}"
        ),
    )

    if (
        raw["_id"].duplicated().any()
        or raw["_id"].eq("").any()
    ):

        check(
            HRS,
            "native identifier uniqueness",
            "BLOCKED",
            "Ambiguous native participant identifiers.",
        )

        return

    raw = raw.set_index("_id", drop=True)

    # --------------------------------------------------------
    # 4.1. Wave-level integrity
    # --------------------------------------------------------

    for w in waves:

        def col(suffix):
            return f"r{w}{suffix}"

        heart = numeric(raw[col("hearte")])

        iw = (
            raw[col("iwstat")]
            if col("iwstat") in raw
            else pd.Series(np.nan, index=raw.index)
        )

        obs = heart.isin([0, 1])

        row = {
            "wave": w,
            "source_participant_rows": len(raw),
            "valid_0_1_heart_code": int(obs.sum()),
            "heart_code_0": int((heart == 0).sum()),
            "heart_code_1": int((heart == 1).sum()),
            "system_missing_heart": int(heart.isna().sum()),
            "other_heart_code": int(
                (~obs & heart.notna()).sum()
            ),
            "interview_status_counts": counts(iw),
            "note": (
                "Verify native labels and interview-status "
                "eligibility before locking the cohort."
            ),
        }

        if col("iwendy") in raw:

            yrs = numeric(raw[col("iwendy")])

            row["observed_interview_year_min"] = (
                int(yrs.min())
                if yrs.notna().any() else None
            )

            row["observed_interview_year_max"] = (
                int(yrs.max())
                if yrs.notna().any() else None
            )

        REPORTS["08_HRS_Wave_Integrity.csv"].append(row)

        for suffix in [
            "iwstat", "hearte", "heart",
            "hearts", "heartf", "hearte2",
        ]:

            if col(suffix) in raw:

                for x in counts(raw[col(suffix)]):

                    REPORTS[
                        "09_HRS_Wave_Code_Distributions.csv"
                    ].append({
                        "wave": w,
                        "variable": col(suffix),
                        **x,
                    })

        for suffix in WAVE_FIELDS:

            if col(suffix) in raw:

                s = raw[col(suffix)]

                REPORTS[
                    "04_Missingness_and_Ranges.csv"
                ].append({
                    "dataset": HRS,
                    "unit": f"wave_{w}",
                    "variable": col(suffix),
                    "rows": len(s),
                    "missing": int(s.isna().sum()),
                    "missing_fraction": round(
                        float(s.isna().mean()), 6
                    ),
                    "note": (
                        "Native system missing; coded "
                        "exceptions require codebook."
                    ),
                })

    # --------------------------------------------------------
    # 4.2. Temporal outcome transitions
    # --------------------------------------------------------

    for a, b in zip(waves, waves[1:]):

        if b != a + 1:
            continue

        ya = numeric(raw[f"r{a}hearte"])
        yb = numeric(raw[f"r{b}hearte"])

        s = ya.eq(0)
        have = yb.isin([0, 1])

        REPORTS[
            "10_HRS_Adjacent_Wave_Transitions.csv"
        ].append({
            "baseline_wave": a,
            "next_wave": b,
            "baseline_code_0": int(s.sum()),
            "baseline_0_next_valid": int(
                (s & have).sum()
            ),
            "baseline_0_next_0": int(
                (s & yb.eq(0)).sum()
            ),
            "baseline_0_next_1": int(
                (s & yb.eq(1)).sum()
            ),
            "baseline_0_next_unknown": int(
                (s & ~have).sum()
            ),
            "baseline_1_next_0": int(
                (ya.eq(1) & yb.eq(0)).sum()
            ),
            "note": (
                "Unfiltered coded transitions; not confirmed "
                "incident cases. Verify interview status, timing, "
                "death and disputed reports."
            ),
        })

    # --------------------------------------------------------
    # 4.3. Reconcile previously derived longitudinal data
    # --------------------------------------------------------

    if long.exists():

        try:

            d = pd.read_csv(
                long,
                dtype={
                    "hhidpn": str,
                    "rahhidpn": str,
                },
                low_memory=False,
            )

            l_ids = id_series(d["hhidpn"])

            d["_id"] = l_ids
            d["_wave"] = numeric(d["wave"])

            pair_dup = int(
                d[["_id", "_wave"]].duplicated().sum()
            )

            missing_id = int(l_ids.eq("").sum())

            unknown = len(
                set(l_ids) - identity - {""}
            )

            wave_counts = d.groupby(
                "_id", dropna=False
            )["_wave"].nunique()

            valid_keys = (
                pair_dup == 0
                and missing_id == 0
                and unknown == 0
            )

            check(
                HRS,
                "derived person-wave keys",
                "PASS" if valid_keys else "BLOCKED",
                (
                    f"{len(d):,} rows; "
                    f"{l_ids.nunique():,} IDs; "
                    f"duplicate ID-wave keys={pair_dup}; "
                    f"unknown IDs={unknown}; "
                    f"distinct waves per ID="
                    f"{wave_counts.min()}-{wave_counts.max()}"
                ),
            )

            id_profile(
                HRS,
                "previous_long_table",
                d["hhidpn"],
            )

            if pair_dup == 0 and missing_id == 0:

                for w in waves:

                    sub = d.loc[
                        d["_wave"].eq(w)
                    ].set_index("_id")

                    common = sub.index.intersection(
                        raw.index
                    )

                    for derived, suffix in HRS_MAP.items():

                        native = f"r{w}{suffix}"

                        if (
                            derived not in sub
                            or native not in raw
                        ):
                            continue

                        x = numeric(
                            sub.loc[common, derived]
                        )

                        y = numeric(
                            raw.loc[common, native]
                        )

                        both = x.notna() & y.notna()

                        mismatch = int(
                            (
                                ~np.isclose(
                                    x[both],
                                    y[both],
                                    rtol=1e-6,
                                    atol=1e-7,
                                )
                            ).sum()
                        )

                        REPORTS[
                            "11_HRS_Derivation_Reconciliation.csv"
                        ].append({
                            "wave": w,
                            "derived_variable": derived,
                            "native_variable": native,
                            "matched_ids": len(common),
                            "both_nonmissing": int(both.sum()),
                            "one_missing": int(
                                (x.isna() != y.isna()).sum()
                            ),
                            "numeric_mismatch": mismatch,
                            "note": (
                                "Documented recoding may "
                                "explain differences."
                            ),
                        })

            if "heart_disease" in d:

                h = numeric(d["heart_disease"])

                target_columns = [
                    "hrs_disability_binary_candidate",
                    "hrs_adl_binary_any_limitation",
                    "hrs_mobility_binary_any_limitation",
                ]

                for c in target_columns:

                    if c in d:

                        v = numeric(d[c])

                        REPORTS[
                            "11_HRS_Derivation_Reconciliation.csv"
                        ].append({
                            "derived_variable": c,
                            "matched_ids": len(d),
                            "both_nonmissing": int(
                                (v.notna() & h.notna()).sum()
                            ),
                            "one_missing": int(
                                (v.notna() & h.isna()).sum()
                            ),
                            "note": (
                                "Target nonmissing when heart "
                                "status is missing; investigate "
                                "derivation."
                            ),
                        })

            # ------------------------------------------------
            # 4.4. Verify independence of the 2022 snapshot
            # ------------------------------------------------

            if snap.exists():

                s = pd.read_csv(
                    snap,
                    usecols=["hhidpn"],
                    dtype=str,
                )

                _, sids = id_profile(
                    HRS,
                    "previous_2022_snapshot",
                    s.hhidpn,
                )

                check(
                    HRS,
                    "2022 snapshot independence",
                    "REVIEW",
                    (
                        f"Shared native participant IDs="
                        f"{len(sids & identity):,}; "
                        "snapshot is not an independent "
                        "external cohort."
                    ),
                )

        except Exception as e:

            fail(
                HRS,
                "long-format reconciliation",
                e,
            )

    check(
        HRS,
        "source version and ethics",
        "REVIEW",
        (
            "Local V1 is archived; official V2 exists. "
            "Confirm version lock, access terms, codebook "
            "and eligible waves."
        ),
    )

    check(
        HRS,
        "outcome chronology",
        "REVIEW",
        (
            "Determine prediction horizon, interview status, "
            "competing death and disputed outcome reports "
            "before cohort lock."
        ),
    )


# ============================================================
# 5. UCI HEART DISEASE INTEGRITY
# ============================================================

CAT_MAP = {
    "sex": {
        "male": 1,
        "female": 0,
        "m": 1,
        "f": 0,
    },
    "cp": {
        "typical angina": 1,
        "atypical angina": 2,
        "non-anginal": 3,
        "non-anginal pain": 3,
        "non anginal": 3,
        "asymptomatic": 4,
    },
    "fbs": {
        "true": 1,
        "false": 0,
        "yes": 1,
        "no": 0,
    },
    "exang": {
        "true": 1,
        "false": 0,
        "yes": 1,
        "no": 0,
    },
    "restecg": {
        "normal": 0,
        "st-t abnormality": 1,
        "st-t wave abnormality": 1,
        "lv hypertrophy": 2,
        "left ventricular hypertrophy": 2,
    },
    "slope": {
        "upsloping": 1,
        "flat": 2,
        "downsloping": 3,
    },
    "thal": {
        "normal": 3,
        "fixed defect": 6,
        "reversible defect": 7,
        "reversable defect": 7,
    },
}

RANGES = {
    "sex": {0, 1},
    "cp": {1, 2, 3, 4},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {1, 2, 3},
    "ca": {0, 1, 2, 3},
    "thal": {3, 6, 7},
    "num": {0, 1, 2, 3, 4},
}


def uci_canonical(df, unit, pool=False):

    d = df.copy()

    d.columns = [norm(c) for c in d.columns]

    if "thalch" in d and "thalach" not in d:

        d = d.rename(
            columns={"thalch": "thalach"}
        )

    out = pd.DataFrame(index=d.index)

    for c in UCI_COLS:

        if c not in d:

            out[c] = np.nan

            check(
                UCI,
                "column presence",
                "BLOCKED",
                f"{unit}: {c} not found",
            )

            continue

        x = d[c].map(canon)

        if pool and c in CAT_MAP:

            x = x.map(
                lambda v: CAT_MAP[c].get(v, v)
            )

        s = numeric(x)

        unparsed = int(
            (x.ne("") & s.isna()).sum()
        )

        valid = s.dropna()

        outside = (
            int((~valid.isin(RANGES[c])).sum())
            if c in RANGES else 0
        )

        REPORTS["12_UCI_Field_Integrity.csv"].append({
            "source": unit,
            "variable": c,
            "rows": len(x),
            "missing": int(x.eq("").sum()),
            "unparsed_nonmissing": unparsed,
            "outside_documented_categorical_codes": outside,
            "zero_numeric": int((s == 0).sum()),
            "note": (
                "Zero values and out-of-domain codes "
                "are flagged but not silently removed."
            ),
        })

        if unparsed:

            check(
                UCI,
                "unparsed canonical value",
                "REVIEW",
                (
                    f"{unit}/{c}: {unparsed} nonmissing "
                    "values could not be mapped; "
                    "comparison remains provisional."
                ),
            )

        out[c] = s

    return out


def signatures(frame, cols):

    # Record signatures are used in memory only.

    return [
        tuple(canon(v) for v in r)
        for r in frame[cols].itertuples(
            index=False,
            name=None,
        )
    ]


def diff_count(a, b):

    ca = collections.Counter(a)
    cb = collections.Counter(b)

    overlap = sum((ca & cb).values())

    return (
        overlap,
        len(a) - overlap,
        len(b) - overlap,
    )


def site_name(v):

    x = norm(v)

    aliases = {
        "cleveland": "Cleveland",
        "hungary": "Hungary",
        "hungarian": "Hungary",
        "switzerland": "Switzerland",
        "va_long_beach": "VA Long Beach",
        "long_beach_va": "VA Long Beach",
        "va": "VA Long Beach",
    }

    return aliases.get(x, "UNRECOGNIZED")


def uci_audit():

    base = DATA / "UCI Heart Disease Data"

    folder = base / "heart+disease"

    pool = base / "heart_disease_uci.csv"

    doc = folder / "heart-disease.names"

    log_source(
        UCI, doc,
        "Local original codebook",
        True,
    )

    log_source(
        UCI, pool,
        "Previous pooled file; audit only",
        False,
    )

    frames = []
    site_frames = {}

    # --------------------------------------------------------
    # 5.1. Reconstruct the original four hospital cohorts
    # --------------------------------------------------------

    for site, name, expected in SITES:

        p = folder / name

        log_source(
            UCI,
            p,
            "Original hospital-specific source file",
            True,
        )

        try:

            data = pd.read_csv(
                require(p),
                header=None,
                dtype=str,
                keep_default_na=False,
            )

            if data.shape[1] != 14:

                raise ValueError(
                    "Unexpected UCI column width"
                )

            data.columns = UCI_COLS

            c = uci_canonical(data, site)

            # UCI target:
            # 0 = absence
            # 1-4 = presence under binary mapping

            y = c.num.map(
                lambda n: (
                    0 if n == 0
                    else 1 if n in [1, 2, 3, 4]
                    else np.nan
                )
            )

            check(
                UCI,
                "original site dimension",
                "PASS" if len(data) == expected else "REVIEW",
                (
                    f"{site}: {len(data)} records; "
                    f"expected {expected}"
                ),
            )

            REPORTS["13_UCI_Site_Cohorts.csv"].append({
                "site": site,
                "original_rows": len(data),
                "expected_rows": expected,
                "valid_binary_labels": int(y.notna().sum()),
                "negative": int(y.eq(0).sum()),
                "positive": int(y.eq(1).sum()),
                "invalid_or_missing_label": int(
                    y.isna().sum()
                ),
                "sex_code_0": int(c.sex.eq(0).sum()),
                "sex_code_1": int(c.sex.eq(1).sum()),
                "full_row_duplicate_excess": (
                    len(c)
                    - len(set(signatures(c, UCI_COLS)))
                ),
            })

            subgroup(
                UCI, site, "sex", c.sex, y
            )

            subgroup(
                UCI,
                site,
                "age_band",
                pd.cut(
                    c.age,
                    [0, 39, 49, 59, 69, 79, 120],
                    right=True,
                    include_lowest=True,
                ),
                y,
            )

            site_frames[site] = c

            c = c.copy()
            c["site"] = site

            frames.append(c)

        except Exception as e:

            fail(UCI, f"read {site}", e)

    if not frames:
        return

    total = pd.concat(
        frames,
        ignore_index=True,
    )

    pred = [
        c for c in UCI_COLS
        if c != "num"
    ]

    # --------------------------------------------------------
    # 5.2. Cross-hospital record overlap
    # --------------------------------------------------------

    for i, (a, x) in enumerate(site_frames.items()):

        for b, y in list(site_frames.items())[i + 1:]:

            matches, _, _ = diff_count(
                signatures(x, UCI_COLS),
                signatures(y, UCI_COLS),
            )

            pred_matches, _, _ = diff_count(
                signatures(x, pred),
                signatures(y, pred),
            )

            REPORTS[
                "14_UCI_Cross_Site_Overlap.csv"
            ].append({
                "site_a": a,
                "site_b": b,
                "full_record_multiset_overlap": matches,
                "predictor_multiset_overlap": pred_matches,
                "note": (
                    "Identical feature records are flags, "
                    "not proven identical patients."
                ),
            })

    sig = signatures(total, pred)

    label = total.num.tolist()

    group = collections.defaultdict(set)

    for k, y in zip(sig, label):
        group[k].add(canon(y))

    check(
        UCI,
        "predictor-identical records",
        "REVIEW",
        (
            f"{len(sig) - len(set(sig))} excess repeated "
            "predictor vectors; "
            f"{sum(len(v) > 1 for v in group.values())} "
            "vectors with differing labels."
        ),
    )

    # --------------------------------------------------------
    # 5.3. Compare pooled data against original hospital files
    # --------------------------------------------------------

    if pool.exists():

        try:

            d = pd.read_csv(
                pool,
                dtype=str,
                keep_default_na=False,
            )

            if "dataset" not in d:

                raise ValueError(
                    "No source column in pooled CSV"
                )

            pooled = uci_canonical(
                d,
                "previous_pooled",
                True,
            )

            pooled["site"] = d["dataset"].map(
                site_name
            )

            if "id" in d:

                id_profile(
                    UCI,
                    "previous_pooled",
                    d.id,
                )

            mapping = []

            for site, x in site_frames.items():

                y = pooled[pooled.site == site]

                both, orig_only, pool_only = diff_count(
                    signatures(x, UCI_COLS),
                    signatures(y, UCI_COLS),
                )

                mapping.append({
                    "site": site,
                    "original_rows": len(x),
                    "pooled_rows": len(y),
                    "row_count_difference": len(y) - len(x),
                    "canonical_full_record_overlap": both,
                    "original_only": orig_only,
                    "pooled_only": pool_only,
                    "note": (
                        "Numeric/category mapping documented "
                        "in code. Transformations may explain "
                        "differences."
                    ),
                })

            REPORTS[
                "15_UCI_Pooled_Reconciliation.csv"
            ].extend(mapping)

            unknown = int(
                pooled.site.eq("UNRECOGNIZED").sum()
            )

            consistent = (
                unknown == 0
                and all(
                    x["row_count_difference"] == 0
                    and x["original_only"] == 0
                    and x["pooled_only"] == 0
                    for x in mapping
                )
            )

            check(
                UCI,
                "pooled source reconciliation",
                "PASS" if consistent else "REVIEW",
                (
                    f"Original total={len(total)}, "
                    f"previous pooled={len(pooled)}, "
                    f"unmatched site labels={unknown}; "
                    "prioritize original hospital files."
                ),
            )

        except Exception as e:

            fail(UCI, "pooled comparison", e)

    check(
        UCI,
        "prediction-time availability",
        "REVIEW",
        (
            "Review angiography-related ca, thal and exercise "
            "test variables against intended diagnostic index "
            "time. Names alone do not establish leakage."
        ),
    )

    check(
        UCI,
        "source definition",
        "REVIEW",
        (
            "Confirm original codebook, license citation, "
            "cohort selection and small-subgroup limitations."
        ),
    )


# ============================================================
# 6. NHANES BENCHMARK INTEGRITY
# ============================================================

def nhanes_audit():

    root = DATA / "NHANES"

    later = root / "Downloaded"

    core_ids = {}

    for cycle, conf in CDC.items():

        base = later / cycle

        demo = base / conf["demo"]
        mcq = base / conf["mcq"]

        log_source(
            NH,
            demo,
            cycle + " demographic source",
            True,
        )

        log_source(
            NH,
            mcq,
            cycle + " outcome source",
            True,
            conf["official"],
        )

        try:

            d, dp = native_xpt(require(demo))

            m, mp = native_xpt(require(mcq))

            did, ds = id_profile(
                NH,
                cycle + "/demographics",
                d["SEQN"],
            )

            mid, ms = id_profile(
                NH,
                cycle + "/medical_conditions",
                m["SEQN"],
            )

            core_ids[cycle] = ds

            # MCQ160C:
            # 1 = Yes
            # 2 = No
            # 7 = Refused
            # 9 = Don't know

            yes = count_code(m["MCQ160C"], 1)

            no = count_code(m["MCQ160C"], 2)

            unknown = (
                count_code(m["MCQ160C"], 7)
                + count_code(m["MCQ160C"], 9)
            )

            other = int(
                (
                    numeric(m.MCQ160C).notna()
                    & ~numeric(m.MCQ160C).isin([1, 2, 7, 9])
                ).sum()
            )

            matches = (
                len(d) == conf["expected_demo"]
                and len(m) == conf["expected_mcq"]
                and yes == conf["expected_yes"]
                and no == conf["expected_no"]
                and unknown == conf["expected_unknown"]
                and other == 0
            )

            REPORTS[
                "16_NHANES_Release_Outcome_Check.csv"
            ].append({
                "release": cycle,
                "demographic_rows": len(d),
                "demographic_unique_ids": len(ds),
                "medical_rows": len(m),
                "medical_unique_ids": len(ms),
                "medical_ids_not_in_demographics": len(ms - ds),
                "yes_code_1": yes,
                "no_code_2": no,
                "refused_or_unknown_7_9": unknown,
                "other_nonmissing_code": other,
                "system_missing": int(
                    m.MCQ160C.isna().sum()
                ),
                "valid_binary": yes + no,
                "official_frequency_match": matches,
                "official_codebook": conf["official"],
                "parser": dp + "; " + mp,
            })

            check(
                NH,
                "CDC frequency check",
                "PASS" if matches else "REVIEW",
                (
                    f"{cycle}: {yes} yes, {no} no, "
                    f"{unknown} refused/unknown, "
                    f"{other} other codes."
                ),
            )

            unique = (
                len(ds) == len(d)
                and len(ms) == len(m)
                and not did.eq("").any()
                and not mid.eq("").any()
            )

            check(
                NH,
                "component key integrity",
                "PASS" if unique and ms <= ds else "BLOCKED",
                (
                    f"{cycle}: demographic/medical unique "
                    f"keys={unique}; "
                    f"unmatched medical IDs={len(ms - ds)}"
                ),
            )

            validids = set(
                mid[numeric(m.MCQ160C).isin([1, 2])]
            ) - {""}

            # ------------------------------------------------
            # 6.1. Survey design and subgroup verification
            # ------------------------------------------------

            if unique:

                d = d.copy()
                m = m.copy()

                d["_id"] = did
                m["_id"] = mid

                keep = [
                    x for x in [
                        "RIDAGEYR",
                        "RIAGENDR",
                        "RIDRETH1",
                        "RIDRETH3",
                        "SDMVPSU",
                        "SDMVSTRA",
                        "WTINTPRP",
                        "WTMECPRP",
                        "WTINT2YR",
                        "WTMEC2YR",
                    ]
                    if x in d
                ]

                joined = m[
                    ["_id", "MCQ160C"]
                ].merge(
                    d[["_id"] + keep],
                    on="_id",
                    how="left",
                    validate="one_to_one",
                )

                y = numeric(
                    joined.MCQ160C
                ).map({1: 1, 2: 0})

                for col in [
                    "RIAGENDR",
                    "RIDRETH1",
                    "RIDRETH3",
                ]:

                    if col in joined:

                        subgroup(
                            NH,
                            cycle,
                            col,
                            joined[col],
                            y,
                        )

                if "RIDAGEYR" in joined:

                    subgroup(
                        NH,
                        cycle,
                        "age_band",
                        pd.cut(
                            numeric(joined.RIDAGEYR),
                            [19, 39, 49, 59, 69, 79, 120],
                            include_lowest=True,
                        ),
                        y,
                    )

                missing_profile(
                    NH,
                    cycle + "/demographics",
                    joined,
                    keep,
                )

                for c in keep:

                    if c.startswith(("WT", "SDMV")):

                        REPORTS[
                            "17_NHANES_Design_Variables.csv"
                        ].append({
                            "release": cycle,
                            "variable": c,
                            "nonmissing": int(
                                joined[c].notna().sum()
                            ),
                            "positive_numeric": int(
                                numeric(joined[c]).gt(0).sum()
                            ),
                            "note": (
                                "Survey design and weight "
                                "selection must match the "
                                "estimand and subsample."
                            ),
                        })

            # ------------------------------------------------
            # 6.2. Clinical component coverage
            # ------------------------------------------------

            retained = set(validids)

            for k, rp in conf["components"].items():

                path = base / rp

                log_source(
                    NH,
                    path,
                    cycle + " candidate component " + k,
                    False,
                )

                if not path.exists():
                    continue

                try:

                    x, parser = native_xpt(path)

                    xi, xs = id_profile(
                        NH,
                        cycle + "/" + k,
                        x["SEQN"],
                    )

                    retained &= xs

                    REPORTS[
                        "18_NHANES_Component_Coverage.csv"
                    ].append({
                        "release": cycle,
                        "component": k,
                        "rows": len(x),
                        "unique_ids": len(xs),
                        "duplicates": (
                            len(xi[xi != ""]) - len(xs)
                        ),
                        "valid_outcome_ids_in_component": (
                            len(validids & xs)
                        ),
                        "valid_outcome_total": len(validids),
                        "joint_id_intersection_so_far": (
                            len(retained)
                        ),
                        "parser": parser,
                        "note": (
                            "ID presence only; not complete-case "
                            "predictor eligibility."
                        ),
                    })

                    missing_profile(
                        NH,
                        cycle + "/" + k,
                        x,
                    )

                except Exception as e:

                    fail(NH, cycle + "/" + k, e)

        except Exception as e:

            fail(NH, cycle, e)

    # --------------------------------------------------------
    # 6.3. Independence of NHANES release identifiers
    # --------------------------------------------------------

    if len(core_ids) == 2:

        (a, x), (b, y) = list(core_ids.items())

        overlap = len(x & y)

        check(
            NH,
            "later-release identifiers",
            "PASS" if overlap == 0 else "REVIEW",
            (
                f"{a} vs {b}: "
                f"shared released SEQN={overlap}"
            ),
        )

    # Standalone 2017-2018 overlaps the combined release.
    # Identifier reassignment means zero identifier overlap
    # does not prove participant independence.

    legacy = root / "Cycles_2011-2018"

    for p in sorted(legacy.glob("*.csv")):

        log_source(
            NH,
            p,
            "Legacy processed release",
            False,
        )

        try:

            ds = pd.read_csv(
                p,
                usecols=lambda c: c.upper() == "SEQN",
                dtype=str,
            )

            if ds.shape[1] == 1:

                id_profile(
                    NH,
                    p.name,
                    ds.iloc[:, 0],
                )

        except Exception as e:

            fail(NH, "legacy ID review", e)

    check(
        NH,
        "release population overlap",
        "REVIEW",
        (
            "Exclude standalone 2017-2018 from independent "
            "comparison with combined 2017-March 2020. "
            "CDC reassigned identifiers; zero SEQN overlap "
            "does not establish independence."
        ),
    )

    # --------------------------------------------------------
    # 6.4. Duplicate dietary reference files
    # --------------------------------------------------------

    for fname in [
        "DSBI.xpt",
        "DSII.xpt",
        "DSPI.xpt",
    ]:

        ps = [
            later / c / "Dietary" / fname
            for c in CDC
        ]

        if all(p.exists() for p in ps):

            rs = [
                log_source(
                    NH,
                    p,
                    "Dietary reference file; not selected",
                    False,
                )
                for p in ps
            ]

            same = (
                bool(rs[0]["sha256"])
                and rs[0]["sha256"] == rs[1]["sha256"]
            )

            REPORTS[
                "18_NHANES_Component_Coverage.csv"
            ].append({
                "release": "cross_release",
                "component": fname,
                "exact_byte_duplicate": same,
                "note": (
                    "Excluded from primary cardiovascular "
                    "benchmark; verify reference-file function."
                ),
            })

    check(
        NH,
        "benchmark endpoint",
        "REVIEW",
        (
            "MCQ160C represents reported prior physician "
            "diagnosis. It is a cross-sectional classification "
            "endpoint, not prospective disease onset."
        ),
    )


# ============================================================
# 7. ORIGINAL LOCAL VERIFICATION DATASET
# ============================================================

def read_local_csv(path):

    # Preserve duplicate measurement names explicitly.

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as f:

        reader = csv.reader(f)

        header = next(reader)

        seen = collections.Counter()

        names = []

        for c in header:

            c = c.strip()

            seen[c] += 1

            names.append(
                c if seen[c] == 1
                else f"{c}__duplicate{seen[c]}"
            )

        rows = [
            r for r in reader
            if any(str(v).strip() for v in r)
        ]

    if any(len(r) != len(names) for r in rows):

        raise ValueError("Ragged rows")

    return pd.DataFrame(
        rows,
        columns=names,
    ), header


def assoc_local(x, y):

    # Descriptive Cramer's V and in-sample
    # group-majority association.

    a = x.map(canon)
    b = y.map(canon)

    mask = a.ne("") & b.ne("")

    tab = pd.crosstab(
        a[mask],
        b[mask],
    )

    n = int(tab.to_numpy().sum())

    if n == 0 or min(tab.shape) < 2:

        return {
            "n": n,
            "groups": tab.shape[0],
            "target_categories": tab.shape[1],
            "cramers_v": None,
            "group_majority_accuracy": None,
        }

    obs = tab.to_numpy(dtype=float)

    exp = (
        obs.sum(1)[:, None]
        * obs.sum(0)[None, :]
        / n
    )

    chi = float(
        np.sum(
            np.divide(
                (obs - exp) ** 2,
                exp,
                out=np.zeros_like(exp),
                where=exp > 0,
            )
        )
    )

    return {
        "n": n,
        "groups": tab.shape[0],
        "target_categories": tab.shape[1],
        "cramers_v": round(
            math.sqrt(
                chi
                / (
                    n * min(
                        tab.shape[0] - 1,
                        tab.shape[1] - 1,
                    )
                )
            ),
            6,
        ),
        "group_majority_accuracy": round(
            float(obs.max(1).sum() / n),
            6,
        ),
    }


def local_audit():

    base = DATA / "HFAGM"

    raw = base / "raw" / "covid_clinical.csv"

    xlsx = base / "raw" / "covid_clinical.xlsx"

    prep = (
        base / "processed"
        / "covid_clinical_preprocessed.csv"
    )

    balanced = (
        base / "processed"
        / "covid_clinical_balanced.csv"
    )

    readme = base / "README.md"

    files = [
        (
            raw,
            "Original local verification table",
            True,
        ),
        (
            xlsx,
            "Alternate original representation",
            False,
        ),
        (
            prep,
            "Previous processed table; audit only",
            False,
        ),
        (
            balanced,
            "Previous balanced table; audit only",
            False,
        ),
        (
            readme,
            "Local documentation",
            False,
        ),
    ]

    for p, purpose, required in files:

        log_source(
            LOCAL, p, purpose, required
        )

    try:

        d, header = read_local_csv(
            require(raw)
        )

        m = {
            norm(c): c
            for c in d.columns
        }

        idc = m.get("patient_id")

        outcome = (
            m.get("status")
            or m.get("class")
        )

        if not idc or not outcome:

            raise ValueError(
                "Missing patient ID or outcome"
            )

        ids, identity = id_profile(
            LOCAL,
            "original_local",
            d[idc],
        )

        expected_structure = (
            len(d) == len(identity) == 193
            and d.shape[1] == 55
        )

        check(
            LOCAL,
            "source structure",
            "PASS" if expected_structure else "REVIEW",
            (
                f"Rows={len(d)}, "
                f"fields={d.shape[1]}, "
                f"unique IDs={len(identity)}"
            ),
        )

        counts_only = sorted(
            d[outcome]
            .map(canon)
            .replace("", np.nan)
            .value_counts()
            .tolist(),
            reverse=True,
        )

        REPORTS[
            "19_Local_Cohort_Integrity.csv"
        ].append({
            "unit": "raw",
            "rows": len(d),
            "unique_ids": len(identity),
            "outcome_counts_anonymous": counts_only,
            "duplicate_column_names": [
                c for c, k
                in collections.Counter(header).items()
                if k > 1
            ],
            "note": (
                "Local verification only; clinical outcome "
                "definitions and timing require confirmation."
            ),
        })

        missing_profile(
            LOCAL,
            "original_local",
            d,
        )

        # ----------------------------------------------------
        # 7.1. Demographic proxy associations
        # ----------------------------------------------------

        for c in ["nationality", "gender"]:

            if c in m:

                report = assoc_local(
                    d[m[c]],
                    d[outcome],
                )

                REPORTS[
                    "20_Local_Proxy_Association.csv"
                ].append({
                    "attribute": m[c],
                    **report,
                    "note": (
                        "Descriptive association is not "
                        "proof of leakage. No patient-level "
                        "data or exact group cross-tabs exported."
                    ),
                })

        # ----------------------------------------------------
        # 7.2. Duplicate measurement column assessment
        # ----------------------------------------------------

        for c, k in collections.Counter(header).items():

            if k > 1:

                first = c

                for j in range(2, k + 1):

                    second = f"{c}__duplicate{j}"

                    a = numeric(d[first])
                    b = numeric(d[second])

                    common = (
                        a.notna() & b.notna()
                    )

                    REPORTS[
                        "19_Local_Cohort_Integrity.csv"
                    ].append({
                        "unit": "duplicate_measurement_name",
                        "variable": c,
                        "comparison_position": j,
                        "both_numeric": int(common.sum()),
                        "different_numeric_values": int(
                            (
                                ~np.isclose(
                                    a[common],
                                    b[common],
                                    rtol=1e-6,
                                    atol=1e-7,
                                )
                            ).sum()
                        ),
                        "different_missing_patterns": int(
                            (a.isna() != b.isna()).sum()
                        ),
                        "note": (
                            "Review clinical meaning and original "
                            "source positions. Do not automatically "
                            "discard either measurement."
                        ),
                    })

        # ----------------------------------------------------
        # 7.3. Previous processed and balanced data versions
        # ----------------------------------------------------

        x = d.copy()
        x["_id"] = ids

        versions = [
            (prep, "previous_processed"),
            (balanced, "previous_balanced"),
            (xlsx, "alternate_excel_sheet1"),
        ]

        for p, tag in versions:

            if not p.exists():
                continue

            try:

                if p.suffix == ".xlsx":

                    q = pd.read_excel(
                        p,
                        sheet_name=0,
                        header=None,
                        dtype=object,
                    )

                    hh = [
                        str(v).strip()
                        for v in q.iloc[0].tolist()
                    ]

                    seen = collections.Counter()

                    nn = []

                    for v in hh:

                        seen[v] += 1

                        nn.append(
                            v if seen[v] == 1
                            else f"{v}__duplicate{seen[v]}"
                        )

                    q = q.iloc[1:].copy()

                    q.columns = nn

                    q = q.dropna(how="all")

                else:

                    q, hh = read_local_csv(p)

                qm = {
                    norm(c): c
                    for c in q.columns
                }

                qid = qm.get("patient_id")

                if not qid:

                    raise ValueError(
                        "No patient identifier"
                    )

                qi, qset = id_profile(
                    LOCAL,
                    tag,
                    q[qid],
                )

                q = q.copy()
                q["_id"] = qi

                REPORTS[
                    "19_Local_Cohort_Integrity.csv"
                ].append({
                    "unit": tag,
                    "rows": len(q),
                    "unique_ids": len(qset),
                    "shared_raw_ids": len(identity & qset),
                    "raw_ids_absent": len(identity - qset),
                    "new_ids": len(qset - identity),
                    "note": (
                        "Derived or alternate representation; "
                        "not an independent clinical cohort."
                    ),
                })

                if (
                    x._id.is_unique
                    and q._id.is_unique
                    and not x._id.eq("").any()
                    and not q._id.eq("").any()
                ):

                    a = x.set_index("_id")
                    b = q.set_index("_id")

                    common = a.index.intersection(
                        b.index
                    )

                    for c in a.columns.intersection(
                        b.columns
                    ):

                        if c in (idc, outcome):
                            continue

                        u = a.loc[common, c].map(canon)
                        v = b.loc[common, c].map(canon)

                        both = u.ne("") & v.ne("")

                        equals = u.eq(v)

                        un = numeric(u)
                        vn = numeric(v)

                        bn = (
                            un.notna() & vn.notna()
                        )

                        if bn.any():

                            equals.loc[bn] = np.isclose(
                                un[bn],
                                vn[bn],
                                rtol=1e-6,
                                atol=1e-7,
                            )

                        REPORTS[
                            "21_Local_Version_Comparison.csv"
                        ].append({
                            "comparison": tag,
                            "variable": c,
                            "matched_ids": len(common),
                            "both_nonmissing": int(both.sum()),
                            "missing_pattern_difference": int(
                                (u.eq("") != v.eq("")).sum()
                            ),
                            "nonmissing_value_difference": int(
                                (both & ~equals).sum()
                            ),
                        })

                    target_q = (
                        qm.get("status")
                        or qm.get("class")
                    )

                    if target_q:

                        REPORTS[
                            "20_Local_Proxy_Association.csv"
                        ].append({
                            "attribute": (
                                "outcome_code_agreement_" + tag
                            ),
                            **assoc_local(
                                a.loc[common, outcome],
                                b.loc[common, target_q],
                            ),
                            "note": (
                                "Association between outcome "
                                "codings; verify label identity "
                                "manually."
                            ),
                        })

            except Exception as e:

                fail(LOCAL, tag, e)

    except Exception as e:

        fail(LOCAL, "original local table", e)

    check(
        LOCAL,
        "ethics and provenance",
        "REVIEW",
        (
            "Investigators must verify original data citation, "
            "cohort origin, ethics approval or waiver, consent "
            "and authorization. A README is not proof."
        ),
    )

    check(
        LOCAL,
        "clinical predictor chronology",
        "REVIEW",
        (
            "Clinical measurement times are not established "
            "by the source schema. Do not claim prospective "
            "clinical performance."
        ),
    )

    check(
        LOCAL,
        "publication role",
        "REVIEW",
        (
            "Limited local verification. Report clinical "
            "context, endpoint and ethics transparently "
            "without making this cohort the primary focus."
        ),
    )


# ============================================================
# 8. GENERATE FINAL AUDIT REPORTS
# ============================================================

def write():

    output_csv(
        "01_Provenance_Source_Manifest.csv",
        list(MANIFEST.values()),
    )

    output_csv(
        "02_Integrity_Checks.csv",
        CHECKS,
    )

    for name, rows in sorted(REPORTS.items()):

        output_csv(name, rows)

    expected = [
        "03_Identity_Integrity.csv",
        "04_Missingness_and_Ranges.csv",
        "05_Subgroup_Outcome_Counts.csv",
        "06_HRS_Codebook_Page_References.csv",
        "07_HRS_Source_Variables.csv",
        "08_HRS_Wave_Integrity.csv",
        "09_HRS_Wave_Code_Distributions.csv",
        "10_HRS_Adjacent_Wave_Transitions.csv",
        "11_HRS_Derivation_Reconciliation.csv",
        "12_UCI_Field_Integrity.csv",
        "13_UCI_Site_Cohorts.csv",
        "14_UCI_Cross_Site_Overlap.csv",
        "15_UCI_Pooled_Reconciliation.csv",
        "16_NHANES_Release_Outcome_Check.csv",
        "17_NHANES_Design_Variables.csv",
        "18_NHANES_Component_Coverage.csv",
        "19_Local_Cohort_Integrity.csv",
        "20_Local_Proxy_Association.csv",
        "21_Local_Version_Comparison.csv",
    ]

    # Ensure a consistently structured result directory,
    # including when some source files are unavailable.

    for name in expected:

        if not (OUT / name).exists():

            output_csv(
                name,
                [],
                ["status", "note"],
            )

    # --------------------------------------------------------
    # 8.1. Dataset eligibility gates
    # --------------------------------------------------------

    gates = []

    for dataset in ROLE:

        checks = [
            r for r in CHECKS
            if r["dataset"] == dataset
        ]

        gates.append({
            "dataset": dataset,
            "role": ROLE[dataset],
            "passes": sum(
                x["status"] == "PASS"
                for x in checks
            ),
            "review": sum(
                x["status"] == "REVIEW"
                for x in checks
            ),
            "blocked": sum(
                x["status"] == "BLOCKED"
                for x in checks
            ),
            "gate": (
                "BLOCKED"
                if any(
                    x["status"] == "BLOCKED"
                    for x in checks
                )
                else "MANUAL_REVIEW_REQUIRED"
            ),
            "source": SOURCES[dataset],
            "note": (
                "No automatic final eligibility, provenance "
                "authenticity or ethics approval."
            ),
        })

    output_csv(
        "22_Dataset_Gates.csv",
        gates,
    )

    # --------------------------------------------------------
    # 8.2. Machine-readable audit summary
    # --------------------------------------------------------

    meta = {
        "generated_at": (
            dt.datetime.now()
            .astimezone()
            .isoformat()
        ),
        "data_root": str(DATA),
        "design": ROLE,
        "duration_seconds": round(
            time.monotonic() - START, 1
        ),
        "source_files": len(MANIFEST),
        "phase02_manifest_entries": len(PRIOR),
        "checks": dict(
            collections.Counter(
                x["status"] for x in CHECKS
            )
        ),
        "gates": gates,
        "limitations": [
            (
                "Source hashes establish local consistency, "
                "not independent authenticity without "
                "official checksums."
            ),
            (
                "HRS coded wave transitions are not yet "
                "confirmed eligible incident cases."
            ),
            (
                "NHANES cross-sectional benchmark differs "
                "from HRS longitudinal endpoints and UCI "
                "diagnostic classification."
            ),
            (
                "No patient-level records, identifiers, "
                "row hashes, trained models or "
                "post-imputation data exported."
            ),
            (
                "Prior processed files are for integrity "
                "review only. No final dataset, mathematical "
                "framework or predictive model is locked."
            ),
        ],
    }

    with (OUT / "23_Audit_Summary.json").open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            meta,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # 8.3. Human-readable audit report
    # --------------------------------------------------------

    with (OUT / "24_Read_First.txt").open(
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "IMU PHASE 03 - DATASET PROVENANCE AND INTEGRITY\n"
            + "=" * 75
            + "\n\n"
        )

        for g in gates:

            f.write(
                f"{g['dataset']:8} "
                f"{g['role']:20} "
                f"{g['gate']:24} "
                f"PASS={g['passes']} "
                f"REVIEW={g['review']} "
                f"BLOCKED={g['blocked']}\n"
            )

        f.write("\nALL CHECKS\n")
        f.write("-" * 75 + "\n")

        for c in CHECKS:

            f.write(
                f"[{c['status']}] "
                f"{c['dataset']} | "
                f"{c['check']} | "
                f"{c['detail']}\n"
            )

        f.write("\nREQUIRED HUMAN DECISIONS\n")
        f.write("-" * 75 + "\n")

        decisions = [
            (
                "Verify HRS V1 versus V2, pin release, "
                "codebook, use terms and eligible "
                "interview/outcome codes."
            ),
            (
                "Lock UCI original hospital provenance, "
                "check source discrepancies and predictor "
                "availability at diagnostic index time."
            ),
            (
                "Use nonoverlapping NHANES releases; "
                "validate codebook and survey weighting."
            ),
            (
                "Verify local cohort provenance, clinical "
                "endpoint, ethics approval or waiver, "
                "consent and authorization."
            ),
            (
                "Retain and separately review the "
                "mathematical body of the prior manuscript."
            ),
            (
                "Translate reviewer comments into "
                "methodological requirements and testable "
                "experimental questions before model training."
            ),
        ]

        for x in decisions:

            f.write("- " + x + "\n")

        f.write(
            "\nNo final eligible cohorts or trained models "
            "produced. Upload aggregate reports only after "
            "checking sensitivity.\n"
        )


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

def main():

    global ARGS, DATA, OUT

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=(
            argparse.RawDescriptionHelpFormatter
        ),
    )

    parser.add_argument(
        "--data",
        default=str(PROJECT / "Data"),
    )

    parser.add_argument(
        "--results",
        default=str(PROJECT / "Results"),
    )

    parser.add_argument(
        "--phase02-inventory",
        help=(
            "Explicit Phase 02 02_File_Inventory.csv; "
            "otherwise find the latest automatically."
        ),
    )

    parser.add_argument(
        "--skip-hash",
        action="store_true",
        help=(
            "Skip SHA-256 checks; produces less "
            "complete provenance evidence."
        ),
    )

    parser.add_argument(
        "--skip-archive-check",
        action="store_true",
        help="Skip HRS archive member byte comparison.",
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(ROLE),
        default=list(ROLE),
        help="Run selected datasets; default is all four.",
    )

    ARGS = parser.parse_args()

    DATA = Path(
        ARGS.data
    ).expanduser().resolve()

    results = Path(
        ARGS.results
    ).expanduser().resolve()

    if not DATA.is_dir():

        parser.error(
            "Data folder does not exist: " + str(DATA)
        )

    if results == DATA or DATA in results.parents:

        parser.error(
            "Results must be outside the Data folder."
        )

    timestamp = dt.datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    OUT = results / (
        "03_Provenance_Integrity_" + timestamp
    )

    OUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("=" * 75)
    print("PHASE 03: DATASET PROVENANCE AND INTEGRITY")
    print("=" * 75)
    print(f"Data directory:    {DATA}")
    print(f"Results directory: {OUT}")
    print("=" * 75)

    phase02_prior(results)

    funcs = {
        HRS: hrs_audit,
        UCI: uci_audit,
        NH: nhanes_audit,
        LOCAL: local_audit,
    }

    for dataset in ROLE:

        if dataset not in ARGS.datasets:

            check(
                dataset,
                "audit selection",
                "REVIEW",
                "This dataset was explicitly not run.",
            )

            continue

        print(
            f"\n=== {dataset} ({ROLE[dataset]}) ===",
            flush=True,
        )

        try:

            funcs[dataset]()

        except Exception as e:

            fail(dataset, "audit execution", e)

    write()

    print("\n" + "=" * 75)
    print("PHASE 03 COMPLETED")
    print("=" * 75)

    print(f"Reports saved to:\n{OUT}")

    print("\nReview these files first:")

    print("  24_Read_First.txt")
    print("  22_Dataset_Gates.csv")
    print("  23_Audit_Summary.json")

    print(
        "\nExecution time: "
        f"{time.monotonic() - START:.2f} seconds"
    )

    print("=" * 75)

    return 0


if __name__ == "__main__":

    sys.exit(main())
