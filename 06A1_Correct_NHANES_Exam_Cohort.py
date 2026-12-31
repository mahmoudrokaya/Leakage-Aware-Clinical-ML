#!/usr/bin/env python3
"""Phase 06A1 — rectify NHANES exam eligibility; no model training.
Keep this next to 06A_Construct_Candidate_Cohorts.py. Source files read-only.
Only Share_Reports may be shared; private cohort outputs remain local.
"""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import importlib.util
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE / "06A_Construct_Candidate_Cohorts.py"
EXPECTED = {
    "P_DEMO.xpt": ("WTMECPRP", 15560, 1260, 14300),
    "DEMO_L.xpt": ("WTMEC2YR", 11933, 3073, 8860)
}
# Only named, scientifically non-subnormal measurements and weights.
ZERO_CHECK = {
    "WTMECPRP", "WTMEC2YR", "WTINTPRP", "WTINT2YR", "WTPH2YR",
    "BMXBMI", "BPXOSY1", "BPXOSY2", "BPXOSY3",
    "BPXODI1", "BPXODI2", "BPXODI3", "LBXGH", "LBDHDD", "LBXTC"
}
TINY = 1e-30

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def load_base():
    if not BASE.is_file():
        raise FileNotFoundError(f"Required original script missing: {BASE}")
    spec = importlib.util.spec_from_file_location("phase06a", BASE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def correct_xpt(p, original_reader, reports, normalized):
    d = original_reader(p)
    for c in sorted(ZERO_CHECK.intersection(d.columns)):
        x = pd.to_numeric(d[c], errors="coerce")
        tiny = x.ne(0) & x.abs().lt(TINY)
        if tiny.any():
            normalized.append({"file":p.name, "variable":c,
                               "nonzero_tiny_values":int(tiny.sum())})
            d[c] = x.mask(tiny, 0.0)
    if p.name not in EXPECTED:
        return d
    weight, n, n_interview, n_exam = EXPECTED[p.name]
    for c in (weight, "RIDSTATR", "RIDAGEYR"):
        if c not in d:
            raise ValueError(f"{p.name}: missing {c}")
    st = pd.to_numeric(d.RIDSTATR, errors="coerce")
    w = pd.to_numeric(d[weight], errors="coerce")
    if len(d)!=n or st.eq(1).sum()!=n_interview or st.eq(2).sum()!=n_exam:
        raise ValueError(f"{p.name}: examination-status frequencies differ from official CDC codebook")
    # Require independent agreement after normalization. Do not coerce substantive nonzero weights.
    if not (w[st.eq(1)].eq(0)).all():
        raise ValueError(f"{p.name}: interviewed-only rows have nonzero/missing examination weights after zero normalization")
    if not (np.isfinite(w[st.eq(2)]) & w[st.eq(2)].ge(1)).all():
        raise ValueError(f"{p.name}: examined rows have invalid weights")
    d[weight] = w
    age = pd.to_numeric(d.RIDAGEYR, errors="coerce")
    adult = age.ge(20)
    reports.append({"file":p.name, "demographic_rows":len(d),
        "interview_only":int(st.eq(1).sum()), "examined":int(st.eq(2).sum()),
        "adult_interview_only":int((st.eq(1)&adult).sum()),
        "adult_examined_maximum":int((st.eq(2)&adult).sum()),
        "positive_exam_weight":int(w.gt(0).sum()),"status_weight_agreement":True})
    return d

def main():
    m = load_base()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(m.PROJECT/"Data"))
    ap.add_argument("--results", default=str(m.PROJECT/"Results"))
    ap.add_argument("--phase03", help="Original Phase03 manifest CSV path or containing directory")
    args = ap.parse_args()
    data, results = Path(args.data).resolve(), Path(args.results).resolve()
    if not data.is_dir() or results==data or data in results.parents:
        ap.error("Invalid data/results directories")
    if args.phase03:
        manifest=Path(args.phase03)
        if manifest.is_dir(): manifest /= "01_Provenance_Source_Manifest.csv"
    else:
        files=sorted(results.glob("03_Provenance_Integrity_*/01_Provenance_Source_Manifest.csv"),reverse=True)
        if not files: ap.error("Phase03 manifest not found")
        manifest=files[0]
    if not manifest.is_file(): ap.error("Phase03 manifest not found")
    out=results/("06A1_NHANES_Corrected_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    a=m.Audit(data,out,manifest)
    reports, normalized, cycles = [], [], []
    original_reader=m.xpt
    m.xpt=lambda p: correct_xpt(p,original_reader,reports,normalized)
    error=None
    try:
        m.run_nhanes(a)
        if len(reports)!=2: raise ValueError("Both DEMO files must pass frequency checks")
        interview=pd.read_csv(a.private/"NHANES_INTERVIEW_candidate.csv.gz")
        exam=pd.read_csv(a.private/"NHANES_EXAM_candidate.csv.gz")
        if not set(exam.row_id)<=set(interview.row_id): raise ValueError("Exam cohort is not a subset of interview cohort")
        for i,(cyc,*_) in enumerate(m.CYCLES):
            q=interview[interview.cycle.eq(cyc)]
            x=exam[exam.cycle.eq(cyc)]
            if len(x)>reports[i]["adult_examined_maximum"]:
                raise ValueError("Exam cohort exceeds adult MEC-examined population")
            if len(x)>=len(q):
                raise ValueError("Unexpected absence of examination attrition")
            if not x.mec_weight.gt(0).all(): raise ValueError("Nonpositive corrected exam weight")
            for name,frame in [("interview",q),("exam",x)]:
                cycles.append({"cycle":cyc,"panel":name,"rows":len(frame),
                              "positive":int(frame.y.sum()),"negative":int(len(frame)-frame.y.sum()),
                              **{f"missing_{c}":int(frame[c].isna().sum())
                                 for c in ["bmi","sbp","dbp","hba1c","hdl","total_chol"]}})
        a.gate("NHANES","MEC_exam_eligibility","PASS","Both releases matched CDC RIDSTATR counts; exam weights agree after tiny-value normalization and adult exam cohort cap verified.")
    except Exception as e:
        error=type(e).__name__+": "+str(e)
        a.gate("NHANES","MEC_exam_eligibility","BLOCKED","Inspect console; no corrected cohort may be used.")
        print("[BLOCKED]",error,flush=True)
    for name,rows in [("01_Source_Hash_Check",a.files),("02_DEMO_Exam_Status",reports),
        ("03_Tiny_Number_Normalization",normalized),("04_Cohort_by_Cycle",cycles),
        ("05_Cohort_Flow",a.flow),("06_Feature_Coverage",a.fields),
        ("07_Split_Support",a.splits),("08_Subgroup_Support",a.groups),("09_Gates",a.gates)]:
        pd.DataFrame(rows or [{"status":"NO_ROWS"}]).to_csv(a.share/(name+".csv"),index=False)
    status="BLOCKED" if error or any(g["status"]=="BLOCKED" for g in a.gates) else "CORRECTED_CANDIDATE_ONLY"
    m.write_json(a.share/"10_Run_Summary.json",{
        "status":status,"no_training":True,"base_script_sha256":sha(BASE),
        "source_hashes_checked":len(a.files),
        "MEC_rule":"RIDSTATR=2 and positive reconciled MEC weight; tiny nonzero values <1e-30 in named fields normalized to exact zero",
        "note":"No survey-population inference, no laboratory-specific weight approval, no final cohort lock."})
    m.write_json(a.private/"bundle_manifest.json",{p.name:sha(p) for p in a.private.glob("*.gz")})
    print(f"[{status}] {out}\nUpload ONLY Share_Reports; never the private folder.")
    return int(status=="BLOCKED")
if __name__=="__main__":
    raise SystemExit(main())
