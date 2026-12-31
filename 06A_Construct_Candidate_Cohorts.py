#!/usr/bin/env python3
"""Phase 06A: construct CANDIDATE cohorts and split registries, no model training.

Input: native sources under project/Data and Phase 03 manifest in project/Results.
Output: timestamped folder (PRIVATE_DO_NOT_UPLOAD and Share_Reports).
Only Share_Reports may be considered for upload after checking contents.
Source files are read-only. This is a feasibility step, not final cohort approval.
Python >=3.10; pandas, numpy, scikit-learn, pyreadstat.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT = Path(r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template")
SEED = 20261229
HRS_OLD = 2016 * 12 + 11  # December 2016, zero-based month index
HRS_NEW = 2018 * 12       # January 2018
UCI_COLS = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal num".split()
UCI_SITES = {"Cleveland":("processed.cleveland.data",303),
             "Hungary":("processed.hungarian.data",294),
             "Switzerland":("processed.switzerland.data",123),
             "VA_Long_Beach":("processed.va.data",200)}
HRS_FEATS = {"age":"agey_b","bmi":"bmi","hypertension":"hibpe",
             "diabetes":"diabe","stroke":"stroke","arthritis":"arthre","cesd":"cesd"}
UCI_CORE = "age sex cp trestbps fbs restecg thalach exang oldpeak".split()
FEATURES = {
    "HRS": {"baseline_candidate":list(HRS_FEATS)+["sex"],"demographic":["age","sex"]},
    "UCI": {"common_diagnostic":UCI_CORE,"reduced_diagnostic":["age","sex","cp","trestbps"],
            "expanded_retrospective":UCI_COLS[:-1]},
    "NHANES": {"interview":["age","sex","ever_smoked"],
               "exam":["age","sex","ever_smoked","bmi","sbp","dbp"],
               "lab_exploratory":["age","sex","ever_smoked","bmi","sbp","dbp","hba1c","hdl","total_chol"]}
}
CYCLES = [
    ("2017-March_2020_PrePandemic","P_","",15560,14986,9204,423,"WTINTPRP","WTMECPRP"),
    ("2021-August_2023","","_L",11933,11744,7773,402,"WTINT2YR","WTMEC2YR")
]
PROTOCOL = {
    "version":"06A-candidate-v1",
    "status":"CANDIDATE_ONLY_NOT_APPROVED",
    "seed":SEED,
    "HRS":{"source":"audited RAND 1992-2022 V1 (2022 early release); V2 may be adopted only after re-audit",
           "baseline_waves":list(range(4,16)),"age_min":50,"months_inclusive":[12,36],
           "interview_status":[1,2],"self_report_proxy_code":0,
           "primary_candidate":"Consecutive observed 0 to 0/1 ever-heart code; conditional on follow-up",
           "strict_flag":"next-wave HEARTS agrees with next HEARTE and both HEARTF codes are 0; codebook review pending",
           "fit_cal_latest_label_month":"2016-12","test_earliest_index_month":"2018-01",
           "group_role_fractions":{"fit":0.60,"cal":0.20,"test":0.20},
           "inner_validation_windows":["2006-2009","2010-2013","2014-2016"],
           "timing_limit":"Interview-end month proxy, not verified publication/availability datetime; no prospective claim",
           "race_group":"masked race audit only"},
    "UCI":{"source":"four original 14-column processed hospital files",
           "binary_label":"0 -> 0; 1-4 -> 1","duplicates":"keep first exact full-record within-site duplicate; group complete raw predictor patterns",
           "site_test":"leave-one-hospital-out; purge development groups present in test",
           "chronology":"retrospective diagnosis; reduced panel not verified pre-angiography",
           "calibration_fraction_approx":0.20,"inner_folds":3},
    "NHANES":{"source":"two nonoverlapping survey releases","label":"MCQ160C 1 -> 1, 2 -> 0, other -> excluded",
              "age_min":20,"exam":"positive MEC weight; left joins and no complete-case selection",
              "evaluation":"older cycle development, later cycle evaluation; common task and feature map",
              "estimand":"unweighted sample benchmark initially; preserve design and original weights privately, no national estimates without component-specific review"},
    "local":{"status":"WITHHELD_PENDING_SOURCE_ETHICS_AND_TIMING","original_n":193,
             "no_model_ready_output":True},
    "feature_panels":FEATURES,
    "preprocessing":{"fit_only":"each inner learning subset and final F",
                     "numeric":"median + missing indicator; scaling for LR; drop training-all-missing features with log",
                     "category":"training-only imputation/encoding; unknown category handling; do not use IDs/site/cycle/labels/weights/timestamps as predictors",
                     "smote":"mixed-type valid representation, training-only, feasible minority neighbors; not on one-hot categories"},
    "classifiers":{"dummy":{"strategy":["prior"]},
                   "logistic":{"penalty":["l2"],"C":[0.01,0.1,1,10]},
                   "random_forest":{"n_estimators":[300],"max_depth":[4,8,None],"min_samples_leaf":[2,5]},
                   "gradient_boosting":{"n_estimators":[100,200],"learning_rate":[0.03,0.1],"max_depth":[2,3]}},
    "balancing":{"reference":"none","ROS_target_minority_majority_ratio":1.0,
                 "class_weight":"inverse-frequency within learning fold","SMOTENC_ratio":1.0,
                 "SMOTE_neighbors":5,"infeasible":"report NA, do not silently replace",
                 "tuning":"same search space/budget/splits/seeds across matched strategy comparisons; also fixed-config contrast"},
    "selection":{"primary":"average_precision","tie":"first in prespecified ordered grid",
                 "calibration":"sigmoid on natural C only if each class >=30; otherwise identity with reason",
                 "thresholds":["0.5","development-C Youden J, highest threshold on tie (diagnostic only)"],
                 "no_final_test_tuning":True},
    "metrics":["AUROC","AP (noninterpolated)","Brier","calibration-in-the-large","calibration slope",
               "accuracy","balanced accuracy","sensitivity","specificity","precision","F1","SPD","EOD","DI"],
    "uncertainty":{"bootstrap_replicates":2000,"fixed_test":"paired independent-group bootstrap; conditional on fitted models",
                   "overlapping_splits":"descriptive only","site":"report each, no broad 4-site population inference",
                   "NHANES":"survey-population intervals require survey design and component weight review",
                   "subgroup_support":"count all; <20 total or <10 conditioning cases low support; zero denominator undefined",
                   "multiplicity":"prespecify primary comparisons, Holm if appropriate tests performed"},
    "experiment_ids":["E01","E02","E03","E04","E05","E06","E07"],
    "final_lock_requirements":["source version and permission","clinical outcome and chronology",
        "cohort feasibility and supported splits","predictor and sensitive attribute registry",
        "model/config approval","statistical and challenge protocol approval"]
}

def digest(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""): h.update(block)
    return h.hexdigest()

def private_id(namespace, value):
    return hashlib.sha256(f"{SEED}|{namespace}|{value}".encode()).hexdigest()[:32]

def bucket(value,n=10000):
    return int(hashlib.sha256(f"{SEED}|{value}".encode()).hexdigest()[:16],16)%n

def num(s): return pd.to_numeric(s,errors="coerce")
def code(s,valid): return num(s).where(num(s).isin(valid))
def rng(s,lo,hi): return num(s).where(num(s).between(lo,hi))
def pos(s): return num(s).where(num(s)>0)
def month(y,m):
    y=num(y); m=num(m)
    valid=y.between(1900,2100)&m.between(1,12)&(y%1==0)&(m%1==0)
    return (12*y+m-1).where(valid)
def write_json(p,x): Path(p).write_text(json.dumps(x,indent=2,default=str),encoding="utf-8")

class Audit:
    def __init__(self,data,out,manifest):
        self.data=Path(data); self.out=Path(out)
        self.private=self.out/"PRIVATE_DO_NOT_UPLOAD"
        self.share=self.out/"Share_Reports"
        self.private.mkdir(parents=True); self.share.mkdir()
        self.manifest={str(r.relative_path).replace("\\","/"):str(r.sha256).lower()
                       for r in pd.read_csv(manifest).itertuples()}
        self.files=[]; self.flow=[]; self.splits=[]; self.fields=[]; self.groups=[]; self.gates=[]; self.meta=[]
    def source(self,relative):
        p=self.data/relative; key=p.relative_to(self.data).as_posix()
        expected=self.manifest.get(key,"")
        if len(expected)!=64 or not p.is_file():
            raise RuntimeError(f"Missing audited source: {key}")
        actual=digest(p)
        self.files.append({"path":key,"size_bytes":p.stat().st_size,"sha256":actual,
                           "phase03_match":actual==expected})
        if actual!=expected: raise RuntimeError(f"Phase03 SHA-256 mismatch: {key}")
        return p
    def step(self,task,stage,rows,positive=None):
        self.flow.append({"task":task,"stage":stage,"rows":int(rows),
                          "positive":None if positive is None else int(positive)})
    def gate(self,task,check,status,note):
        self.gates.append({"task":task,"check":check,"status":status,"note":note})
    def cohort(self,task,d,panels):
        if d.empty: raise ValueError("Empty cohort")
        if not d.row_id.is_unique or d.group_id.isna().any() or not d.y.isin([0,1]).all():
            raise ValueError("Invalid row IDs/groups/labels")
        d.to_csv(self.private/f"{task}_candidate.csv.gz",index=False,compression="gzip")
        self.step(task,"eligible_candidate",len(d),d.y.sum())
        for panel,columns in panels.items():
            for c in columns:
                s=d[c]
                self.fields.append({"task":task,"panel":panel,"feature":c,
                                    "rows":len(s),"missing":int(s.isna().sum()),
                                    "missing_fraction":float(s.isna().mean()),
                                    "distinct_nonmissing":s.nunique()})
        for attr in [c for c in ("sex","race_audit") if c in d]:
            for key,sub in d.groupby(attr,dropna=False):
                p=int(sub.y.sum()); n=len(sub)
                self.groups.append({"task":task,"split":"all","role":"all","attribute":attr,"group":str(key),
                                    "rows":n,"positive":p,"negative":n-p,
                                    "unique_groups":sub.group_id.nunique()})
    def split(self,task,name,d,roles,inner=False):
        roles=pd.Series(roles,index=d.index,dtype=str)
        allowed={"inner_train","inner_valid","purged"} if inner else {"fit","cal","test","purged"}
        if not set(roles.unique())<=allowed: raise ValueError("Unexpected split role")
        used=roles[roles!="purged"]; x=d.loc[used.index].assign(role=used)
        pairs=set()
        for role,g in x.groupby("role"):
            keys=set(g.group_id)
            if keys & pairs: raise ValueError(f"Forbidden group overlap: {name}")
            pairs|=keys
        for role in sorted(allowed):
            g=d.loc[roles==role]; n=len(g); p=int(g.y.sum())
            self.splits.append({"task":task,"split":name,"level":"inner" if inner else "outer",
                                "role":role,"rows":n,"participants_or_groups":g.group_id.nunique(),
                                "positive":p,"negative":n-p,"two_classes":p>0 and n-p>0,
                                "index_month_min":g.index_month.min() if "index_month" in g else None,
                                "label_month_max":g.label_month_proxy.max() if "label_month_proxy" in g else None})
        if not inner:
            for role in ("fit","cal","test"):
                for attr in [c for c in ("sex","race_audit") if c in d]:
                    for key,sub in d.loc[roles==role].groupby(attr,dropna=False):
                        p=int(sub.y.sum()); n=len(sub)
                        self.groups.append({"task":task,"split":name,"role":role,"attribute":attr,
                                            "group":str(key),"rows":n,"positive":p,"negative":n-p,
                                            "unique_groups":sub.group_id.nunique()})
        needed=allowed-{"purged"}
        if any(not (len(d.loc[roles==r])>0 and d.loc[roles==r,"y"].nunique()==2) for r in needed):
            self.gate(task,name,"REVIEW","At least one required role has no rows/only one class; no experiment authorized.")
        else:
            self.gate(task,name,"PASS","Known group keys disjoint; all required roles have two classes. Other gates still apply.")
        pd.DataFrame({"row_id":d.row_id,"role":roles}).to_csv(
            self.private/f"{task}__{name}.csv.gz",index=False,compression="gzip")

def stata(path,cols):
    import pyreadstat
    _,meta=pyreadstat.read_dta(str(path),metadataonly=True)
    lookup={c.lower():c for c in meta.column_names}
    missing=[x for x in cols if x not in lookup]
    if missing: raise ValueError("Missing HRS required columns: "+",".join(missing[:20]))
    frame,_=pyreadstat.read_dta(str(path),usecols=[lookup[x] for x in cols])
    frame.columns=frame.columns.str.lower()
    labels=getattr(meta,"variable_value_labels",{}) or {}
    return frame,{c:labels.get(lookup[c],{}) for c in cols if c.endswith(("proxy","heartf","iwstat","hearts","hearte"))}

def xpt(p):
    try:
        import pyreadstat
        d,_=pyreadstat.read_xport(str(p))
    except Exception:
        d=pd.read_sas(p,format="xport",encoding="latin-1")
    d.columns=d.columns.str.upper()
    k=num(d.SEQN)
    if k.isna().any() or not k.is_unique or not (k%1==0).all():
        raise ValueError("Invalid NHANES component keys")
    d["SEQN"]=k.astype("int64")
    return d

def run_hrs(a):
    path=a.source("HRS/raw/randhrs1992_2022v1.dta")
    a.source("HRS/raw/randhrs1992_2022v1.pdf")
    fields=set(HRS_FEATS.values())|{"iwstat","proxy","iwendy","iwendm","hearte","hearts","heartf"}
    cols=["hhidpn","ragender","raracem"]+[f"r{w}{f}" for w in range(4,17) for f in sorted(fields)]
    d,labels=stata(path,cols)
    if len(d)!=45234 or d.hhidpn.isna().any() or not d.hhidpn.is_unique:
        raise ValueError("HRS V1 identity/dimension does not match Phase03")
    for c,m in labels.items(): a.meta.append({"task":"HRS","variable":c,"value_labels":json.dumps(m,default=str)})
    base_ids=d.hhidpn.map(lambda v:private_id("HRS",str(v)))
    frames=[]
    for w in range(4,16):
        q=lambda f:d[f"r{w}{f}"]
        t=lambda f:d[f"r{w+1}{f}"]
        name=f"HRS_w{w:02d}"
        tm=month(q("iwendy"),q("iwendm")); um=month(t("iwendy"),t("iwendm"))
        interval=um-tm
        mask=q("iwstat").isin([1,2])&q("proxy").eq(0)&num(q("agey_b")).ge(50)
        a.step(name,"baseline_self_interview_age50",mask.sum())
        mask &= q("hearte").eq(0)
        a.step(name,"baseline_ever_heart_code0",mask.sum())
        mask &= t("iwstat").isin([1,2])&t("proxy").eq(0)&t("hearte").isin([0,1])
        a.step(name,"valid_observed_next_wave",mask.sum(),t("hearte")[mask].sum())
        mask &= interval.between(12,36)
        a.step(name,"elapsed_12_to_36_months",mask.sum(),t("hearte")[mask].sum())
        # Strict reconstruction is a flag, not a hidden eligibility decision.
        strict=t("hearts").isin([0,1])&t("hearts").eq(t("hearte"))&q("heartf").eq(0)&t("heartf").eq(0)
        flags=pd.DataFrame({
            "row_id":base_ids+"_"+str(w),"group_id":base_ids,"wave":w,
            "y":t("hearte"),"index_month":tm,"label_month_proxy":um,
            "elapsed_months":interval,"strict_code_consistency":strict.astype(int),
            "next_heart_since_last":t("hearts"),"baseline_dispute_flag":q("heartf"),
            "followup_dispute_flag":t("heartf"),"sex":code(d.ragender,[1,2]),
            "race_audit":code(d.raracem,[1,2,3])
        })
        for name2,f in HRS_FEATS.items():
            x=q(f)
            flags[name2]=code(x,[0,1]) if name2 in ("hypertension","diabetes","stroke","arthritis") else (
                rng(x,0,8) if name2=="cesd" else pos(x))
        frames.append(flags.loc[mask].copy())
        a.step(name,"strict_consistent_subset",int((mask&strict).sum()),t("hearte")[mask&strict].sum())
    x=pd.concat(frames,ignore_index=True)
    x.y=x.y.astype(int)
    a.cohort("HRS",x,FEATURES["HRS"])
    # Strict time and known participant separation; interview end is a proxy
    # for label availability (not a verified real-time access timestamp).
    h=x.group_id.map(bucket)
    role=np.select([(h<6000)&(x.label_month_proxy<=HRS_OLD),
                    (h>=6000)&(h<8000)&(x.label_month_proxy<=HRS_OLD),
                    (h>=8000)&(x.index_month>=HRS_NEW)],
                   ["fit","cal","test"],default="purged")
    a.split("HRS","temporal_group",x,role)
    a.step("HRS","strict_eligible_subset",x.strict_code_consistency.sum(),x.loc[x.strict_code_consistency==1,"y"].sum())
    z=x.loc[role=="fit"].copy()
    for j,(start,end) in enumerate([(2006,2010),(2010,2014),(2014,2017)]):
        # Separate groups AND chronological train/validation within F.
        valgroup=z.group_id.map(lambda v:bucket("innerHRS"+v,3)==j)
        train=(~valgroup)&(z.label_month_proxy<start*12)
        val=valgroup&(z.index_month>=start*12)&(z.index_month<end*12)
        subrole=np.select([train,val],["inner_train","inner_valid"],default="purged")
        a.split("HRS",f"temporal_group_inner{j+1}",z,subrole,True)
    a.gate("HRS","clinical chronology","REVIEW","Confirm HRS release, proxy and dispute codes, eligibility and predictor derivation/lags; interview month only a proxy; no incidence/causal/prospective claim.")

def group_split(d,n=5):
    d=d.reset_index(drop=False).rename(columns={"index":"orig_index"})
    # Deterministic selection, no model scores or test data.
    splitter=StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=SEED)
    train,cal=next(splitter.split(d,d.y,d.group_id))
    return d.orig_index.iloc[train].tolist(),d.orig_index.iloc[cal].tolist()

def inner_group(a,task,name,x,fit_ids):
    z=x.loc[fit_ids].copy()
    if z.empty or z.y.nunique()<2 or z.group_id.nunique()<3:
        a.gate(task,name+"_inner","REVIEW","Insufficient inner groups or classes");return
    sg=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED)
    for j,(tr,va) in enumerate(sg.split(z,z.y,z.group_id)):
        rr=pd.Series("inner_train",index=z.index)
        rr.iloc[va]="inner_valid"
        a.split(task,f"{name}_inner{j+1}",z,rr,True)

def run_uci(a):
    a.source("UCI Heart Disease Data/heart+disease/heart-disease.names")
    frames=[]
    domain={"sex":[0,1],"cp":[1,2,3,4],"fbs":[0,1],"restecg":[0,1,2],
            "exang":[0,1],"slope":[1,2,3],"ca":[0,1,2,3],"thal":[3,6,7]}
    for site,(fn,n) in UCI_SITES.items():
        p=a.source("UCI Heart Disease Data/heart+disease/"+fn)
        d=pd.read_csv(p,header=None,na_values=["?"],skipinitialspace=True)
        if d.shape!=(n,14): raise ValueError("Unexpected UCI source shape")
        d.columns=UCI_COLS
        for c in d: d[c]=num(d[c])
        if not d.num.isin(range(5)).all(): raise ValueError("Invalid UCI label")
        a.step("UCI_"+site,"source",len(d),(d.num>0).sum())
        # Exact numeric source record duplicates, retain first within site.
        d=d.loc[~d.duplicated()].copy()
        # Group on unmodified raw predictor signature, before sentinel recoding.
        d["group_id"]=[private_id("UCI",repr(tuple(None if pd.isna(v) else float(v)
                              for v in row))) for row in d[UCI_COLS[:-1]].itertuples(index=False,name=None)]
        d["row_id"]=[private_id("UCI_row",site+"|"+str(i)) for i in d.index]
        d["site"]=site; d["y"]=(d.num>0).astype(int);d=d.drop(columns="num")
        for c,v in domain.items(): d[c]=code(d[c],v)
        for c in ["age","trestbps","chol","thalach"]: d[c]=pos(d[c])
        frames.append(d)
        a.step("UCI_"+site,"after_exact_within_site_dedup",len(d),d.y.sum())
    x=pd.concat(frames,ignore_index=True)
    a.cohort("UCI",x,FEATURES["UCI"])
    for site in UCI_SITES:
        test=x.site.eq(site); tg=set(x.loc[test,"group_id"])
        dev=x.loc[~test&~x.group_id.isin(tg)]
        fit,cal=group_split(dev)
        role=pd.Series("purged",index=x.index)
        role.loc[test]="test";role.loc[fit]="fit";role.loc[cal]="cal"
        a.split("UCI","LOSO_"+site,x,role)
        assert not set(x.loc[role.isin(["fit","cal"]),"site"])&{site}
        inner_group(a,"UCI","LOSO_"+site,x,fit)
    a.gate("UCI","diagnostic timing","REVIEW","No verified pre-test chronology; full panel exploratory. No patient IDs; exact raw predictor grouping does not prove identity.")

def run_nhanes(a):
    frames=[]; ids=[]
    for cyc,pre,suf,nd,nm,nout,npos,iw,mw in CYCLES:
        def src(folder,comp):
            return xpt(a.source(f"NHANES/Downloaded/{cyc}/{folder}/{pre}{comp}{suf}.xpt"))
        dem=src("Demographics","DEMO"); mcq=src("Questionnaire","MCQ")
        if len(dem)!=nd or len(mcq)!=nm or not set(mcq.SEQN)<=set(dem.SEQN):
            raise ValueError("NHANES dimensions / medical keys mismatch")
        ids.append(set(dem.SEQN))
        d=dem[["SEQN","RIDAGEYR","RIAGENDR","RIDRETH3",iw,mw,"SDMVSTRA","SDMVPSU"]].merge(
            mcq[["SEQN","MCQ160C"]],on="SEQN",how="inner",validate="one_to_one")
        d=d.loc[d.MCQ160C.isin([1,2])&d.RIDAGEYR.ge(20)].copy()
        d["y"]=d.MCQ160C.eq(1).astype(int)
        if len(d)!=nout or d.y.sum()!=npos: raise ValueError("NHANES official outcome frequency mismatch")
        d=d.rename(columns={"RIDAGEYR":"age","RIAGENDR":"sex","RIDRETH3":"race_audit",
                    iw:"interview_weight",mw:"mec_weight"})
        d["sex"]=code(d.sex,[1,2])
        smq=src("Questionnaire","SMQ")[["SEQN","SMQ020"]].copy()
        smq["ever_smoked"]=code(smq.SMQ020,[1,2]).map({1:1,2:0})
        d=d.merge(smq[["SEQN","ever_smoked"]],on="SEQN",how="left",validate="one_to_one")
        bmi=src("Examination","BMX")[["SEQN","BMXBMI"]].rename(columns={"BMXBMI":"bmi"})
        bmi["bmi"]=pos(bmi.bmi)
        bp=src("Examination","BPXO")
        bp["sbp"]=pd.concat([pos(bp[f"BPXOSY{i}"]) for i in range(1,4)],axis=1).mean(axis=1)
        bp["dbp"]=pd.concat([pos(bp[f"BPXODI{i}"]) for i in range(1,4)],axis=1).mean(axis=1)
        for lab,var,name in [("GHB","LBXGH","hba1c"),("HDL","LBDHDD","hdl"),("TCHOL","LBXTC","total_chol")]:
            l=src("Laboratory",lab)
            l[name]=pos(l[var])
            w="phlebotomy_weight_"+name
            l[w]=l["WTPH2YR"] if "WTPH2YR" in l else np.nan
            d=d.merge(l[["SEQN",name,w]],on="SEQN",how="left",validate="one_to_one")
        d=d.merge(bmi,on="SEQN",how="left",validate="one_to_one").merge(
            bp[["SEQN","sbp","dbp"]],on="SEQN",how="left",validate="one_to_one")
        d["cycle"]=cyc;d["group_id"]=d.SEQN.map(lambda v:private_id("NHANES_"+cyc,v))
        d["row_id"]=d.group_id
        d=d.drop(columns=["SEQN","MCQ160C"])
        frames.append(d)
        a.step("NHANES_"+cyc,"valid_adult_binary_outcome",len(d),d.y.sum())
    if ids[0]&ids[1]: raise ValueError("Unexpected released SEQN overlap")
    merged=pd.concat(frames,ignore_index=True)
    for task,x,panel in [("NHANES_INTERVIEW",merged,{"interview":FEATURES["NHANES"]["interview"]}),
                         ("NHANES_EXAM",merged.loc[merged.mec_weight.gt(0)].copy().reset_index(drop=True),
                          {k:v for k,v in FEATURES["NHANES"].items() if k!="interview"})]:
        a.cohort(task,x,panel)
        dev=x.loc[x.cycle.eq(CYCLES[0][0])]
        fit,cal=group_split(dev)
        role=pd.Series("test",index=x.index);role.loc[fit]="fit";role.loc[cal]="cal"
        a.split(task,"cycle_transfer",x,role)
        inner_group(a,task,"cycle_transfer",x,fit)
        a.gate(task,"estimand","REVIEW","Retrospective prior CHD, unweighted sample benchmark. Survey weights/strata/PSU retained; lab-specific WTPH2YR needs review, not assumed MEC weight.")
    a.gate("NHANES","combined cycle overlap","REVIEW","Standalone 2017-2018 excluded from independent comparisons; released IDs alone do not establish independence.")

def run_local(a):
    # Verify original file consistency only; no patient-level output.
    a.source("HFAGM/raw/covid_clinical.csv")
    a.gate("LOCAL","authorization_and_source","WITHHELD","Original 193 patients retained; source DOI, ethics/permission, exact endpoint and duplicated AST semantics unresolved. No candidate file or split.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default=str(PROJECT/"Data"))
    p.add_argument("--results",default=str(PROJECT/"Results"))
    p.add_argument("--phase03",help="Explicit Phase03 manifest CSV or containing directory")
    args=p.parse_args()
    data=Path(args.data).resolve();results=Path(args.results).resolve()
    if not data.is_dir(): p.error(f"Data folder missing: {data}")
    if results==data or data in results.parents: p.error("Results must be outside Data")
    if args.phase03:
        m=Path(args.phase03)
        if m.is_dir(): m=m/"01_Provenance_Source_Manifest.csv"
    else:
        matches=sorted(results.glob("03_Provenance_Integrity_*/01_Provenance_Source_Manifest.csv"),reverse=True)
        if not matches: p.error("Phase03 manifest not found; use --phase03")
        m=matches[0]
    if not m.is_file(): p.error("Phase03 manifest missing")
    out=results/("06A_Candidate_Cohorts_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    a=Audit(data,out,m)
    for task,run in [("HRS",run_hrs),("UCI",run_uci),("NHANES",run_nhanes),("LOCAL",run_local)]:
        print(f"[CANDIDATE] {task}",flush=True)
        try:run(a)
        except Exception as e:
            a.gate(task,"execution","BLOCKED",type(e).__name__+": inspect console and source files")
            print(f"[BLOCKED] {task}: {type(e).__name__}: {e}",flush=True)
    for name,rows in [("01_Source_Hash_Check",a.files),("02_Cohort_Flow",a.flow),
                      ("03_Feature_Coverage",a.fields),("04_Split_Support",a.splits),
                      ("05_Subgroup_Support",a.groups),("06_Gates",a.gates),
                      ("07_HRS_Code_Metadata",a.meta)]:
        pd.DataFrame(rows or [{"status":"NO_ROWS"}]).to_csv(a.share/(name+".csv"),index=False)
    write_json(a.share/"08_Proposed_Experimental_Protocol.json",PROTOCOL)
    write_json(a.share/"09_Run_Summary.json",{"status":"CANDIDATE_ONLY",
        "blocked":sum(g["status"]=="BLOCKED" for g in a.gates),
        "review":sum(g["status"] in ("REVIEW","WITHHELD") for g in a.gates),
        "source_hashes_checked":len(a.files),"no_training":True,
        "upload_only":"Share_Reports, after sensitivity review",
        "warnings":["Do not use candidate files as final approved analysis cohorts.",
                    "Inspect support; known group disjointness does not independently prove clinical chronology/identity.",
                    "Never upload PRIVATE_DO_NOT_UPLOAD."]})
    # Hash only the private output bundles (not individual rows); keep private.
    write_json(a.private/"bundle_manifest.json",{p.name:digest(p) for p in a.private.glob("*.gz")})
    print(f"[DONE] {out}\nUpload ONLY Share_Reports after reviewing it. NO training performed.")
    return 1 if any(g["status"]=="BLOCKED" for g in a.gates) else 0
if __name__=="__main__":
    raise SystemExit(main())
