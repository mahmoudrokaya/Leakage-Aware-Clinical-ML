
#!/usr/bin/env python3
"""E05A: Frozen-prediction subgroup fairness audit.

No model training or threshold changes.
Uses E02 and E04 only.
E03 contaminated models and LOCAL are excluded.
"""

from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.util
import hashlib
import sys
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

# ==========================================================
# 1. Project configuration
# ==========================================================

PROJECT = Path(
    r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template"
)

LOCK = "7d71afd0aed85ab9687c7cbc578cf574200a557688ccc7e9161fbb176137bccb"

E04_SHA = "d031d627b2aeda9fed9faff81b0fb40e5570b053df77e2be2605209066b67a30"

E04_FREEZE = "3714d36231d460fe86a73d6d5425550fa61abc7c6e0f4611c8a69ed95b77dc65"

E02_PRED = "e92e201b874c7a29c8ec3f8fcbd31b460ffc131d39d399ccf00088b4f0d16821"

SEED = 20261229
BOOT = 2000

ALGS = (
    "logistic",
    "random_forest",
    "gradient_boosting"
)

STRATEGIES = (
    "class_weight",
    "ROS",
    "SMOTENC"
)

MODES = (
    "retuned",
    "fixed_E02_config"
)

# ==========================================================
# 2. Verified sensitive attribute definitions
# ==========================================================

HRS_URL = (
    "https://hrsdata.isr.umich.edu/"
    "data-products/rand-hrs-archived-data-products"
)

UCI_URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/heart-disease/"
    "heart-disease.names"
)

CDC1 = (
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/"
    "Public/2017/DataFiles/P_DEMO.htm"
)

CDC2 = (
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/"
    "Public/2021/DataFiles/DEMO_L.htm"
)

NH_RACE = {
    1: "Mexican American",
    2: "Other Hispanic",
    3: "Non-Hispanic White",
    4: "Non-Hispanic Black",
    6: "Non-Hispanic Asian",
    7: "Other race including multiracial"
}

MAPS = {
    "HRS": {
        "sex": (
            {1: "Male", 2: "Female"},
            1, "RAGENDER", HRS_URL
        ),
        "race_audit": (
            {
                1: "White/Caucasian",
                2: "Black/African American",
                3: "Other (masked)"
            },
            1, "RARACEM", HRS_URL
        )
    },

    "UCI": {
        "sex": (
            {0: "Female", 1: "Male"},
            1, "sex", UCI_URL
        )
    },

    "NHANES_INTERVIEW": {
        "sex": (
            {1: "Male", 2: "Female"},
            1, "RIAGENDR", CDC1 + "; " + CDC2
        ),
        "race_audit": (
            NH_RACE, 3, "RIDRETH3",
            CDC1 + "; " + CDC2
        )
    },

    "NHANES_EXAM": {
        "sex": (
            {1: "Male", 2: "Female"},
            1, "RIAGENDR", CDC1 + "; " + CDC2
        ),
        "race_audit": (
            NH_RACE, 3, "RIDRETH3",
            CDC1 + "; " + CDC2
        )
    }
}


# ==========================================================
# 3. Integrity utilities
# ==========================================================

def req(ok, message):
    if not bool(ok):
        raise ValueError(message)


def load_e04():

    path = (
        Path(__file__).resolve().parent
        / "07D_E04_Class_Balancing_Analysis.py"
    )

    req(
        path.is_file(),
        "Approved E04 script missing from Code"
    )

    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    req(
        digest == E04_SHA,
        "Approved E04 script changed"
    )

    spec = importlib.util.spec_from_file_location(
        "approved_e04", path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def choose_e04(e4, results, explicit):

    directories = (
        [Path(explicit).resolve()]
        if explicit
        else sorted(results.glob("07D_E04_Balancing_*"))
    )

    approved = []

    for directory in directories:

        path = (
            directory
            / "Share_Reports"
            / "06_E04_Summary.json"
        )

        if not path.is_file():
            continue

        summary = e4.read(path)

        if (
            summary.get("status") == "E04_COMPLETED"
            and summary.get("lock_sha256") == LOCK
            and summary.get("development_sha256") == E04_FREEZE
            and summary.get("E04_script_sha256") == E04_SHA
        ):
            approved.append(directory)

    req(
        len(approved) == 1,
        "Specify exact successful E04 folder using --e04-run"
    )

    directory = approved[0]
    private = directory / "PRIVATE_DO_NOT_UPLOAD"

    summary = e4.read(
        directory / "Share_Reports/06_E04_Summary.json"
    )

    req(
        summary["logical_final_models"] == 126
        and summary["unique_final_models"] == 95
        and summary["private_predictions"] == 333396,
        "Unapproved E04 counts"
    )

    req(
        e4.verify_frozen(private) == E04_FREEZE,
        "E04 development freeze mismatch"
    )

    identity = e4.read(
        directory
        / "Share_Reports/00_E04_Protocol_and_Environment.json"
    )

    req(
        identity["E02_prediction_sha256"] == E02_PRED
        and identity["E02_freeze"] == e4.E02_FREEZE,
        "E04 reference mismatch"
    )

    info = e4.read(
        private / "E04_Prediction_Integrity.json"
    )

    path = private / info["file"]

    req(
        info["development_sha256"] == E04_FREEZE
        and e4.sha(path) == info["sha256"],
        "E04 prediction checksum mismatch"
    )

    data = pd.read_csv(
        path,
        dtype={"row_id": str, "group_id": str}
    )

    req(
        len(data) == info["rows"] == 333396
        and not data.duplicated(
            [
                "task", "split", "algorithm",
                "strategy", "comparison_mode", "row_id"
            ]
        ).any(),
        "E04 prediction registry invalid"
    )

    return private, data, info["sha256"]


# ==========================================================
# 4. Statistical utilities
# ==========================================================

def safe_div(a, b):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    return np.divide(
        a, b,
        out=np.full(np.broadcast(a, b).shape, np.nan),
        where=b != 0
    )


def finite(value):

    return float(value) if np.isfinite(value) else None


def interval(values):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    n = len(values)

    if n < BOOT * 0.90:
        return None, None, n

    lo, hi = np.percentile(values, [2.5, 97.5])

    return float(lo), float(hi), n


def align(predictions, test):

    predictions = predictions.set_index("row_id")

    req(
        predictions.index.is_unique
        and set(predictions.index) == set(test.index),
        "Prediction/test row membership mismatch"
    )

    predictions = predictions.loc[test.index]

    req(
        np.array_equal(
            predictions.y.to_numpy(),
            test.y.to_numpy()
        )
        and np.array_equal(
            predictions.group_id.to_numpy(),
            test.group_id.to_numpy()
        ),
        "Prediction/test label or group mismatch"
    )

    calibrated = predictions.calibrated_probability.to_numpy(float)
    raw = predictions.raw_probability.to_numpy(float)

    req(
        np.isfinite(calibrated).all()
        and np.isfinite(raw).all()
        and np.all((calibrated >= 0) & (calibrated <= 1))
        and np.all((raw >= 0) & (raw <= 1)),
        "Invalid probability"
    )

    req(
        predictions.youden_threshold.nunique() == 1,
        "Threshold not frozen"
    )

    threshold = float(predictions.youden_threshold.iloc[0])

    req(
        np.isfinite(threshold) and 0 <= threshold <= 1,
        "Invalid frozen threshold"
    )

    return raw, calibrated, threshold


# ==========================================================
# 5. Subgroup construction
# ==========================================================

def groups(task, test):

    output = []

    for attribute, definition in MAPS[task].items():

        mapping, reference, source, url = definition

        req(
            attribute in test,
            "Sensitive attribute missing"
        )

        values = pd.to_numeric(
            test[attribute], errors="raise"
        )

        req(
            values.dropna().isin(mapping).all(),
            "Unexpected sensitive code; no inferred mapping"
        )

        for code, label in mapping.items():

            output.append({
                "attribute": attribute,
                "code": code,
                "label": label,
                "reference_code": reference,
                "mask": values.eq(code).to_numpy(),
                "source_variable": source,
                "source_url": url
            })

        output.append({
            "attribute": attribute,
            "code": "MISSING",
            "label": "Missing",
            "reference_code": reference,
            "mask": values.isna().to_numpy(),
            "source_variable": source,
            "source_url": url
        })

    return output


# ==========================================================
# 6. Subgroup fairness and group bootstrap
# ==========================================================

def audit_split(task, split, test, models):

    y = test.y.to_numpy(int)
    N = len(y)

    req(
        set(np.unique(y)) == {0, 1},
        "Test outcome invalid"
    )

    _, group_index = np.unique(
        test.group_id.to_numpy(),
        return_inverse=True
    )

    G = int(group_index.max() + 1)

    subgroup_list = groups(task, test)

    columns = []
    support = []
    points = []
    contrasts = []
    requests = []

    common = {
        "task": task,
        "split": split
    }

    def add(values):

        columns.append(
            np.bincount(
                group_index,
                weights=np.asarray(values, float),
                minlength=G
            ).astype(np.float32)
        )

        return len(columns) - 1

    # ------------------------------------------------------
    # Subgroup support
    # ------------------------------------------------------

    for subgroup in subgroup_list:

        mask = subgroup["mask"]

        n = int(mask.sum())
        pos = int(y[mask].sum())
        unique_groups = int(
            np.unique(group_index[mask]).size
        )

        subgroup.update(
            n=n,
            pos=pos,
            unique_groups=unique_groups,
            ncol=add(mask),
            pcol=add(mask * y)
        )

        support.append({
            **common,
            **{
                k: subgroup[k]
                for k in [
                    "attribute", "code", "label",
                    "reference_code", "source_variable",
                    "source_url", "unique_groups"
                ]
            },
            "rows": n,
            "positive": pos,
            "negative": n - pos,
            "prevalence": finite(safe_div(pos, n)),
            "low_total_support": n < 20,
            "low_adverse_support": pos < 10
        })

    # ------------------------------------------------------
    # Evaluate all frozen model settings
    # ------------------------------------------------------

    for metadata, raw, probability, youden in models:

        req(
            len(probability) == N,
            "Probability length mismatch"
        )

        thresholds = (
            ("fixed_0.5", 0.5),
            ("calibration_Youden", youden)
        )

        for threshold_kind, threshold in thresholds:

            adverse = probability >= threshold
            favorable = ~adverse

            cache = {}

            for subgroup in subgroup_list:

                mask = subgroup["mask"]

                n = subgroup["n"]
                pos = subgroup["pos"]
                neg = n - pos

                favorable_count = int(
                    (mask & favorable).sum()
                )

                tp = int(
                    (mask & adverse & (y == 1)).sum()
                )

                fp = int(
                    (mask & adverse & (y == 0)).sum()
                )

                tn = neg - fp
                fn = pos - tp

                fcol = add(mask & favorable)

                tcol = add(
                    mask & adverse & (y == 1)
                )

                key = (
                    subgroup["attribute"],
                    subgroup["code"]
                )

                cache[key] = (
                    subgroup, favorable_count,
                    tp, fcol, tcol
                )

                low = n < 20 or min(pos, neg) < 10

                points.append({
                    **common,
                    **metadata,
                    "threshold_kind": threshold_kind,
                    "threshold": threshold,
                    "attribute": subgroup["attribute"],
                    "code": subgroup["code"],
                    "label": subgroup["label"],
                    "rows": n,
                    "positive": pos,
                    "negative": neg,
                    "unique_groups": subgroup["unique_groups"],
                    "predicted_favorable": favorable_count,
                    "predicted_adverse": n - favorable_count,
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "favorable_rate": finite(
                        safe_div(favorable_count, n)
                    ),
                    "sensitivity": finite(
                        safe_div(tp, pos)
                    ),
                    "specificity": finite(
                        safe_div(tn, neg)
                    ),
                    "precision": finite(
                        safe_div(tp, tp + fp)
                    ),
                    "raw_AUROC": (
                        float(roc_auc_score(y[mask], raw[mask]))
                        if pos and neg else None
                    ),
                    "raw_AP": (
                        float(average_precision_score(
                            y[mask], raw[mask]
                        ))
                        if pos and neg else None
                    ),
                    "calibrated_Brier": (
                        float(np.mean(
                            (probability[mask] - y[mask]) ** 2
                        ))
                        if n else None
                    ),
                    "low_support": low,
                    "missing_group": subgroup["code"] == "MISSING",
                    "no_adverse_predictions": (
                        n > 0 and n == favorable_count
                    )
                })

            # ----------------------------------------------
            # SPD, DI and EOD contrasts
            # ----------------------------------------------

            for subgroup in subgroup_list:

                if subgroup["code"] in (
                    subgroup["reference_code"], "MISSING"
                ):
                    continue

                a, f, tp, fc, tc = cache[
                    (
                        subgroup["attribute"],
                        subgroup["code"]
                    )
                ]

                b, rf, rtp, rfc, rtc = cache[
                    (
                        subgroup["attribute"],
                        subgroup["reference_code"]
                    )
                ]

                na, nb = a["n"], b["n"]
                pa, pb = a["pos"], b["pos"]

                fa = safe_div(f, na)
                fb = safe_div(rf, nb)

                degenerate = (
                    na > 0 and nb > 0
                    and f == na and rf == nb
                )

                metrics = (
                    (
                        "SPD", fa - fb,
                        min(na, nb) < 20
                    ),
                    (
                        "DI", safe_div(fa, fb),
                        min(na, nb) < 20 or rf < 10
                    ),
                    (
                        "EOD",
                        safe_div(tp, pa) - safe_div(rtp, pb),
                        min(na, nb) < 20 or min(pa, pb) < 10
                    )
                )

                for metric, value, low in metrics:

                    status = (
                        "LOW_SUPPORT" if low
                        else "UNDEFINED" if not np.isfinite(value)
                        else "PENDING"
                    )

                    row = {
                        **common,
                        **metadata,
                        "threshold_kind": threshold_kind,
                        "threshold": threshold,
                        "attribute": subgroup["attribute"],
                        "group_code": subgroup["code"],
                        "group_label": subgroup["label"],
                        "reference_code": b["code"],
                        "reference_label": b["label"],
                        "group_rows": na,
                        "reference_rows": nb,
                        "group_positive": pa,
                        "reference_positive": pb,
                        "metric": metric,
                        "estimate": finite(value),
                        "lower_95": None,
                        "upper_95": None,
                        "valid_replicates": 0,
                        "requested_replicates": BOOT,
                        "low_support": bool(low),
                        "both_groups_no_adverse_predictions": (
                            bool(degenerate)
                        ),
                        "status": status
                    }

                    contrasts.append(row)

                    if status == "PENDING":

                        requests.append((
                            row,
                            a["ncol"], b["ncol"],
                            a["pcol"], b["pcol"],
                            fc, rfc, tc, rtc
                        ))

    # ------------------------------------------------------
    # Paired independent-group bootstrap
    # ------------------------------------------------------

    A = np.column_stack(columns)

    sums = np.empty(
        (BOOT, A.shape[1]),
        dtype=np.float32
    )

    rng = np.random.default_rng(SEED)

    for start in range(0, BOOT, 64):

        n = min(64, BOOT - start)

        weights = np.stack([
            np.bincount(
                rng.integers(0, G, size=G),
                minlength=G
            )
            for _ in range(n)
        ]).astype(np.float32)

        sums[start:start + n] = weights @ A

    for row, an, bn, ap, bp, af, bf, at, bt in requests:

        if row["metric"] == "SPD":

            values = (
                safe_div(sums[:, af], sums[:, an])
                - safe_div(sums[:, bf], sums[:, bn])
            )

        elif row["metric"] == "DI":

            values = safe_div(
                safe_div(sums[:, af], sums[:, an]),
                safe_div(sums[:, bf], sums[:, bn])
            )

        else:

            values = (
                safe_div(sums[:, at], sums[:, ap])
                - safe_div(sums[:, bt], sums[:, bp])
            )

        lo, hi, n = interval(values)

        if lo is None:

            status = "INSUFFICIENT_VALID_REPLICATES"

        elif row["both_groups_no_adverse_predictions"]:

            status = "DEGENERATE_NO_ADVERSE_PREDICTIONS"

        else:

            status = "DESCRIPTIVE_INTERVAL"

        row.update(
            lower_95=lo,
            upper_95=hi,
            valid_replicates=n,
            status=status
        )

    return support, points, contrasts


# ==========================================================
# 7. Main experimental pipeline
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--results",
        default=str(PROJECT / "Results")
    )

    parser.add_argument("--lock-run")
    parser.add_argument("--e02-run")
    parser.add_argument("--e04-run")

    args = parser.parse_args()

    results = Path(args.results).resolve()

    req(
        results.is_dir(),
        "Results directory missing"
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    output = results / (
        "07E1_E05A_Fairness_" + timestamp
    )

    share = output / "Share_Reports"

    share.mkdir(parents=True)

    summary = {
        "status": "E05A_BLOCKED",
        "model_training_performed": False,
        "local": "WITHHELD"
    }

    try:

        # --------------------------------------------------
        # Load and validate previous experiments
        # --------------------------------------------------

        e4 = load_e04()
        e2 = e4.load_e02()
        e1 = e2.get_e01()

        lock = e1.find_lock(
            results, args.lock_run, LOCK
        )

        files, protocol, environment, n = e1.verify_lock(
            lock, LOCK, []
        )

        req(
            n == 71
            and protocol["seed"] == SEED
            and protocol["statistics"]["bootstrap"] == BOOT,
            "Locked protocol mismatch"
        )

        baseline, reference = e4.baseline(
            results, args.e02_run, e2
        )

        req(
            e4.read(
                baseline / "E02_Prediction_Integrity.json"
            )["sha256"] == E02_PRED,
            "E02 prediction file mismatch"
        )

        e04, balanced, e04_prediction_hash = choose_e04(
            e4, results, args.e04_run
        )

        # --------------------------------------------------
        # Record fairness protocol
        # --------------------------------------------------

        definitions = {
            task: {
                attribute: {
                    "mapping": definition[0],
                    "reference": definition[1],
                    "variable": definition[2],
                    "source": definition[3]
                }
                for attribute, definition in attributes.items()
            }
            for task, attributes in MAPS.items()
        }

        policy = {
            "lock_sha256": LOCK,
            "E02_freeze": e4.E02_FREEZE,
            "E04_freeze": E04_FREEZE,
            "E02_prediction_sha256": E02_PRED,
            "E04_prediction_sha256": e04_prediction_hash,
            "script_sha256": e4.sha(Path(__file__)),
            "environment": environment,
            "source_codebook_mapping": definitions,
            "favorable": (
                "Calibrated probability below locked threshold"
            ),
            "SPD": "P(fav|group)-P(fav|reference)",
            "DI": "P(fav|group)/P(fav|reference)",
            "EOD": "TPR(group)-TPR(reference)",
            "support": (
                "At least 20 records per group. EOD additionally "
                "requires at least 10 adverse outcomes per group. "
                "DI requires at least 10 reference favorable predictions."
            ),
            "bootstrap": (
                "2000 independent-group replicates per split; "
                "at least 90% valid; descriptive percentile intervals."
            ),
            "model_policy": (
                "All 21 learned E02 natural classifiers and "
                "all 126 logical E04 configurations. "
                "No dummy or E03 contaminated models."
            ),
            "limitations": (
                "HRS recorded gender and masked race; "
                "UCI recorded sex with no verified patient IDs; "
                "NHANES unweighted sample results. "
                "No cross-source pooling or national inference."
            ),
            "E05B": (
                "Prespecified sex-excluded repeat of the same "
                "21 natural-distribution algorithm/split configurations."
            )
        }

        e4.write(
            share / "00_E05A_Protocol.json",
            policy
        )

        supports = []
        points = []
        contrasts = []
        contexts = 0

        # --------------------------------------------------
        # Evaluate each locked clinical cohort and split
        # --------------------------------------------------

        for task, splits in e1.TASK_SPLITS.items():

            cohort = e1.load_cohort(
                files[task + "_candidate.csv.gz"],
                task
            )

            for split in splits:

                roles = e1.read_roles(
                    files[f"{task}__{split}.csv.gz"],
                    cohort,
                    ["fit", "cal", "test"]
                )

                test = cohort.loc[roles.eq("test")]

                models = []

                for algorithm in ALGS:

                    # Uncontaminated natural E02 reference

                    z = reference[
                        (reference.task == task)
                        & (reference.split == split)
                        & (reference.algorithm == algorithm)
                    ]

                    models.append((
                        {
                            "algorithm": algorithm,
                            "strategy": "none",
                            "comparison_mode": "E02_reference"
                        },
                        *align(z, test)
                    ))

                    # All E04 balancing configurations

                    for strategy in STRATEGIES:

                        for mode in MODES:

                            z = balanced[
                                (balanced.task == task)
                                & (balanced.split == split)
                                & (balanced.algorithm == algorithm)
                                & (balanced.strategy == strategy)
                                & (balanced.comparison_mode == mode)
                            ]

                            models.append((
                                {
                                    "algorithm": algorithm,
                                    "strategy": strategy,
                                    "comparison_mode": mode
                                },
                                *align(z, test)
                            ))

                req(
                    len(models) == 21,
                    "Incorrect model context count"
                )

                s, p, c = audit_split(
                    task, split, test, models
                )

                supports.extend(s)
                points.extend(p)
                contrasts.extend(c)

                contexts += len(models)

                print(
                    f"[E05A] {task}/{split}: "
                    f"{len(models)} frozen models; "
                    f"{len(c)} fairness contrasts",
                    flush=True
                )

        # --------------------------------------------------
        # Post-experiment integrity validation
        # --------------------------------------------------

        req(
            contexts == 147 and len(contrasts) == 2394,
            "Incomplete fairness contrast registry"
        )

        req(
            e2.verify_frozen(baseline) == e4.E02_FREEZE
            and e4.verify_frozen(e04) == E04_FREEZE,
            "Prior model freeze changed"
        )

        # --------------------------------------------------
        # Save aggregate shareable reports
        # --------------------------------------------------

        e4.table(
            share / "01_Subgroup_Support.csv",
            supports
        )

        e4.table(
            share / "02_Subgroup_Performance.csv",
            points
        )

        e4.table(
            share / "03_Fairness_Contrasts.csv",
            contrasts
        )

        summary.update(
            status="E05A_COMPLETED",
            locked_files_verified=n,
            model_contexts=contexts,
            subgroup_support_rows=len(supports),
            subgroup_performance_rows=len(points),
            fairness_contrasts=len(contrasts),
            low_support_contrasts=sum(
                r["low_support"] for r in contrasts
            ),
            degenerate_no_adverse_prediction_contrasts=sum(
                r["both_groups_no_adverse_predictions"]
                for r in contrasts
            ),
            E02_freeze=e4.E02_FREEZE,
            E04_freeze=E04_FREEZE,
            script_sha256=policy["script_sha256"],
            bootstrap_replicates=BOOT
        )

    except Exception as exc:

        summary.update(
            error_type=type(exc).__name__,
            error=str(exc)
        )

        print(
            "[BLOCKED]",
            type(exc).__name__,
            str(exc),
            flush=True
        )

    # ------------------------------------------------------
    # Completion summary
    # ------------------------------------------------------

    (share / "04_E05A_Summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8"
    )

    print(
        f"[{summary['status']}] {output}\n"
        "Upload ONLY Share_Reports. NO training performed.",
        flush=True
    )

    return int(
        summary["status"] != "E05A_COMPLETED"
    )


if __name__ == "__main__":
    raise SystemExit(main())
