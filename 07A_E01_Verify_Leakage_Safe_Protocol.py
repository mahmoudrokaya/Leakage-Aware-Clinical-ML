#!/usr/bin/env python3
"""E01: independently verify the committed 06B lock and training-only preprocessing.
No classifier, calibration estimator or resampler is fitted. No prediction scores.
No participant-level output. Native sources and locked files are read-only.
"""
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
import argparse
import hashlib
import json
import platform
from collections import Counter
import numpy as np
import pandas as pd

PROJECT = Path(r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template")
# Externally observed committed Phase 06B SHA-256 from 04_Lock_Summary.json.
EXPECTED_LOCK = "7d71afd0aed85ab9687c7cbc578cf574200a557688ccc7e9161fbb176137bccb"
TASK_SPLITS = {
    "HRS":["temporal_group"],
    "UCI":["LOSO_Cleveland","LOSO_Hungary","LOSO_Switzerland","LOSO_VA_Long_Beach"],
    "NHANES_INTERVIEW":["cycle_transfer"],"NHANES_EXAM":["cycle_transfer"],
}
CYCLES = ["2017-March_2020_PrePandemic","2021-August_2023"]
EXPECTED_COUNTS = {"HRS":(138607,5632,27009),"UCI":(918,508,918),
                   "NHANES_INTERVIEW":(16977,825,16977),"NHANES_EXAM":(14557,703,14557)}

def require(ok, message):
    if not bool(ok):
        raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def jread(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def jwrite(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")

def stable_digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()

def version_info():
    info={"python":platform.python_version(),"platform":platform.platform()}
    for p in ["numpy","pandas","scikit-learn","scipy","pyreadstat","imbalanced-learn"]:
        try: info[p]=version(p)
        except PackageNotFoundError: info[p]="not installed"
    return info

def find_lock(results, explicit, expected):
    if explicit:
        return Path(explicit).resolve()
    candidates=[]
    for folder in results.glob("06B_Protocol_*"):
        p=folder/"Share_Reports/04_Lock_Summary.json"
        if p.is_file():
            d=jread(p)
            if d.get("status")=="LOCKED" and d.get("manifest_sha256")==expected:
                candidates.append(folder.resolve())
    require(len(candidates)==1,"Expected exactly one matching committed lock; specify --lock-run.")
    return candidates[0]

def verify_lock(folder, expected, report):
    mf=folder/"PRIVATE_DO_NOT_UPLOAD/06B_Lock_Manifest.json"
    summary=jread(folder/"Share_Reports/04_Lock_Summary.json")
    require(summary["status"]=="LOCKED" and summary["no_training"],"Lock report is not committed")
    require(sha(mf)==expected==summary["manifest_sha256"],"Lock digest does not match reviewed external anchor")
    m=jread(mf)
    require(m["status"]=="LOCKED","Manifest not locked")
    require(len(m["files"])==summary["verified_files"],"Manifest file count mismatch")
    paths=set(); counts=Counter(); files={}
    for item in m["files"]:
        p=Path(item["absolute_path"])
        require(p.is_absolute() and str(p) not in paths,"Invalid or repeated manifest path")
        paths.add(str(p))
        require(p.is_file() and p.stat().st_size==item["bytes"] and sha(p)==item["sha256"],f"Locked file missing or altered: {p.name}")
        counts[item["category"]]+=1
        if item["category"] in ("private_cohort_or_split","protocol"):
            require(p.name not in files,"Ambiguous cohort/protocol filename")
            files[p.name]=p
    report.extend({"category":c,"files":n,"status":"PASS"} for c,n in sorted(counts.items()))
    proto=jread(files["02_Experimental_Protocol.json"])
    require(proto["version"]=="06B-v1" and not proto["model_training_performed"],"Unexpected protocol version or training status")
    require(set(proto["feature_panels"])==set(TASK_SPLITS),"Unexpected modeling cohort registry")
    require(proto["preprocessing"]["no_fit_on_validation_calibration_test"],"Invalid preprocessing policy")
    require(proto["selection"]["no_best_test_model_selection"],"Invalid selection policy")
    require(sum(len(x) for x in proto["classifiers"].values())==19,"Unexpected tuning budget")
    env=version_info()
    # No package installation here. Later SMOTENC requires a recorded environment amendment.
    for p in ["python","numpy","pandas","scikit-learn","scipy"]:
        require(env[p]==m["environment"][p],f"Environment differs from lock: {p}")
    return files,proto,env,len(paths)

def load_cohort(file,task):
    d=pd.read_csv(file,dtype={"row_id":str,"group_id":str})
    require(d.row_id.notna().all() and d.row_id.is_unique and d.group_id.notna().all(),"Invalid cohort identifiers")
    require(d.row_id.str.len().gt(0).all() and d.group_id.str.len().gt(0).all(),"Empty identifiers")
    require(d.y.isin([0,1]).all(),"Nonbinary outcome")
    counts=(len(d),int(d.y.sum()),int(d.group_id.nunique()))
    require(counts==EXPECTED_COUNTS[task],f"{task}: cohort count mismatch")
    return d.set_index("row_id",drop=False)

def read_roles(path,d,active):
    s=pd.read_csv(path,dtype={"row_id":str,"role":str})
    require(list(s.columns)==["row_id","role"],"Unexpected split schema")
    require(s.row_id.notna().all() and s.row_id.is_unique and set(s.row_id)==set(d.index),"Split membership mismatch")
    require(s.role.notna().all() and set(s.role)<=set(active)|{"purged"},"Unknown split role")
    r=s.set_index("row_id").reindex(d.index).role
    groups=[]
    for a in active:
        sub=d.loc[r.eq(a)]
        require(len(sub)>0 and sub.y.nunique()==2,f"No class support: {a}")
        groups.append(set(sub.group_id))
    require(all(not a&b for i,a in enumerate(groups) for b in groups[i+1:]),"Active-role group overlap")
    return r

def structural_check(task, name, d, roles, level, rows, inner=None):
    active=["fit","cal","test"] if level=="outer" else ["inner_train","inner_valid"]
    parts={r:d.loc[roles.eq(r)] for r in active}
    check="known group-disjoint"
    if task=="HRS":
        require(d.age.ge(50).all() and d.elapsed_months.between(12,36).all(),"HRS eligibility")
        require((d.label_month_proxy-d.index_month).eq(d.elapsed_months).all(),"HRS interval inconsistency")
        if level=="outer":
            early=pd.concat([parts["fit"],parts["cal"]])
            late=parts["test"]
            require(early.label_month_proxy.le(2016*12+11).all() and late.index_month.ge(2018*12).all(),"HRS outer time cutoff")
            require(early.label_month_proxy.max()<late.index_month.min(),"HRS temporal overlap")
        else:
            early,late=parts["inner_train"],parts["inner_valid"]
            start,end=[(2006,2010),(2010,2014),(2014,2017)][inner-1]
            require(early.label_month_proxy.lt(start*12).all() and late.index_month.ge(start*12).all()
                    and late.index_month.lt(end*12).all(),"HRS inner window")
            require(early.label_month_proxy.max()<late.index_month.min(),"HRS inner temporal overlap")
        check+="; observed interview time separation"
    elif task=="UCI" and level=="outer":
        site=name.removeprefix("LOSO_")
        require(parts["test"].site.eq(site).all() and set(parts["test"].index)==set(d[d.site.eq(site)].index),"Held-out hospital membership")
        require(not parts["fit"].site.eq(site).any() and not parts["cal"].site.eq(site).any(),"Held-out hospital contamination")
        check+="; source-site separation, true identity unknown"
    elif task.startswith("NHANES"):
        require(d.age.ge(20).all(),"NHANES minimum age")
        if task=="NHANES_EXAM":
            require(d.mec_weight.gt(0).all(),"Invalid exam weight")
        if level=="outer":
            require(parts["fit"].cycle.eq(CYCLES[0]).all() and parts["cal"].cycle.eq(CYCLES[0]).all()
                    and parts["test"].cycle.eq(CYCLES[1]).all(),"Cycle contamination")
            check+="; released-cycle separation"
    for role in active+["purged"]:
        q=d.loc[roles.eq(role)]
        rows.append({"task":task,"split":name,"level":level,"inner":inner or 0,"role":role,
                     "rows":len(q),"positive":int(q.y.sum()),"negative":int(len(q)-q.y.sum()),
                     "unique_groups":int(q.group_id.nunique()),"status":"PASS","scope":check})

class TrainingOnlyPreprocessor:
    """A reusable, single-fit encoder bound to a locked set of learning row IDs.
    Feature state includes only learning-fold values. No y, IDs, group/site metadata
    enter the matrix. Scaling changes numeric values only, not indicator columns.
    No feature state is exported to Share_Reports.
    """
    def __init__(self, columns, categorical, allowed_ids):
        self.columns=tuple(columns)
        self.categorical=set(categorical)&set(columns)
        self.allowed_ids=frozenset(allowed_ids)
        self.state=None
        require(len(self.columns)>0 and len(self.columns)==len(set(self.columns)),"Invalid predictor panel")
        require(len(self.allowed_ids)>0,"Empty allowed learning role")

    def _schema(self,X):
        require(list(X.columns)==list(self.columns),"Predictor allowlist violation")
        require(X.index.is_unique and X.index.notna().all(),"Invalid matrix row IDs")

    @staticmethod
    def _numeric(x):
        a=pd.to_numeric(x,errors="coerce")
        require(int(a.notna().sum())==int(x.notna().sum()),"Unexpected nonnumeric predictor")
        require(np.isfinite(a.dropna()).all(),"Nonfinite predictor")
        return a.to_numpy(dtype=float)

    def fit(self,X):
        require(self.state is None,"Refit is prohibited: create a new training-role encoder")
        self._schema(X)
        require(set(X.index)==self.allowed_ids,"Fit rows are not exactly the locked learning subset")
        numeric={}; categorical={}; dropped=[]
        for c in self.columns:
            a=self._numeric(X[c])
            if c in self.categorical:
                categorical[c]=sorted(float(v) for v in np.unique(a[~np.isnan(a)]))
            elif np.isnan(a).all():
                dropped.append(c)
            else:
                median=float(np.nanmedian(a)); filled=np.where(np.isnan(a),median,a)
                mean=float(filled.mean()); scale=float(filled.std())
                numeric[c]={"median":median,"mean":mean,"scale":scale or 1.0}
        self.state={"numeric":numeric,"categorical":categorical,"dropped":dropped}
        require(numeric or categorical,"No usable predictors")
        return self

    def state_hash(self):
        require(self.state is not None,"Encoder not fitted")
        return stable_digest(self.state)

    def transform(self,X,scaled=False):
        require(self.state is not None,"Transform before fit")
        self._schema(X)
        blocks=[]; names=[]
        for c in self.columns:
            if c in self.state["dropped"]:
                continue
            a=self._numeric(X[c]); missing=np.isnan(a)
            if c in self.state["numeric"]:
                z=self.state["numeric"][c]
                v=np.where(missing,z["median"],a)
                if scaled: v=(v-z["mean"])/z["scale"]
                blocks.extend([v,missing.astype(float)])
                names.extend([c,c+"__missing"])
            else:
                known=self.state["categorical"][c]
                seen=np.zeros(len(a),dtype=bool)
                for j,v in enumerate(known):
                    match=a==v; seen|=match
                    blocks.append(match.astype(float)); names.append(c+"__category_"+str(j))
                blocks.extend([missing.astype(float),(~missing&~seen).astype(float)])
                names.extend([c+"__missing_category",c+"__unknown_category"])
        matrix=np.column_stack(blocks).astype(np.float64,copy=False)
        require(matrix.shape[0]==len(X) and matrix.shape[1]==len(names) and np.isfinite(matrix).all(),"Invalid transformed matrix")
        return matrix,names

def expected_reject(fn,reason):
    try:
        fn()
    except ValueError as exc:
        require(reason in str(exc),"Wrong rejection: "+str(exc))
        return True
    raise ValueError("Guard failed to reject: "+reason)

def audit_panel(task,split,scope,variant,columns,categorical,fit,targets,proto,pp_records,controls,private_states):
    require(set(columns).isdisjoint(proto["forbidden_predictors"]),"Forbidden predictor in panel")
    require(set(columns)<=set(fit.columns),"Panel absent")
    require(fit.y.nunique()==2,"Sensitivity learning set has inadequate class support")
    ids=fit.index
    X=fit.loc[:,columns]
    enc=TrainingOnlyPreprocessor(columns,categorical,ids)
    nonfit=next(v.loc[:,columns] for v in targets.values() if len(v)>0)
    # Check guard on actual non-learning rows, without exporting any values.
    rejected_holdout=expected_reject(lambda:enc.fit(nonfit),"Fit rows are not exactly")
    extra=X.assign(group_id=fit.group_id)
    rejected_metadata=expected_reject(lambda:enc.fit(extra),"Predictor allowlist")
    enc.fit(X)
    initial=enc.state_hash()
    # Independent checks of train-only constants.
    for c,z in enc.state["numeric"].items():
        require(np.isclose(z["median"],float(pd.to_numeric(X[c]).median())),"Numeric median mismatch")
    for c,values in enc.state["categorical"].items():
        require(values==sorted(float(v) for v in pd.to_numeric(X[c]).dropna().unique()),"Category vocabulary mismatch")
    raw,names=enc.transform(X,scaled=False)
    scaled,scaled_names=enc.transform(X,scaled=True)
    require(names==scaled_names,"Scaled/unscaled feature names differ")
    for j,n in enumerate(names):
        if n not in enc.state["numeric"]:
            require(np.array_equal(raw[:,j],scaled[:,j]),"Indicator or category incorrectly scaled")
    # Real held-out transformation: check only shape/finite values, never outcomes or scores.
    for role,part in targets.items():
        require(len(part)>0 and part.y.nunique()==2,f"{variant}: {role} lacks class support")
        require(not set(part.index)&set(ids) and not set(part.group_id)&set(fit.group_id),"Non-learning target overlaps learning")
        a,cols=enc.transform(part.loc[:,columns])
        b,cols2=enc.transform(part.loc[:,columns],scaled=True)
        require(a.shape==b.shape==(len(part),len(names)) and names==cols==cols2,"Target transform shape mismatch")
    # Probe novel categories and missing numeric values on a disposable synthetic row.
    probe=X.iloc[[0]].copy()
    for c in enc.state["numeric"]:
        probe[c]=np.nan
    for c,known in enc.state["categorical"].items():
        value=max(known,default=0.0)+1000.0
        require(value not in known,"Could not construct unknown category")
        probe[c]=value
    z,zn=enc.transform(probe)
    for c in enc.state["numeric"]:
        require(z[0,zn.index(c+"__missing")]==1.0,"Missing indicator control failed")
    for c in enc.state["categorical"]:
        require(z[0,zn.index(c+"__unknown_category")]==1.0,"Unknown category control failed")
    require(initial==enc.state_hash(),"Transform altered fitted state")
    again,_=enc.transform(X)
    require(np.array_equal(again,raw),"Training representation changed after holdout transform")
    rejected_refit=expected_reject(lambda:enc.fit(X),"Refit is prohibited")
    pp_records.append({"task":task,"split":split,"learning_scope":scope,"panel":variant,"learning_rows":len(fit),
        "learning_groups":int(fit.group_id.nunique()),"input_features":len(columns),"output_features":len(names),
        "training_all_missing_numeric_dropped":len(enc.state["dropped"]),
        "heldout_roles_checked":len(targets),"status":"PASS"})
    controls.append({"task":task,"split":split,"learning_scope":scope,"panel":variant,
        "holdout_fit_rejected":rejected_holdout,"metadata_rejected":rejected_metadata,"refit_rejected":rejected_refit,
        "unseen_category_control":True,"missing_indicator_control":True,"fitted_state_unchanged":True,"status":"PASS"})
    private_states.append({"task":task,"split":split,"learning_scope":scope,"panel":variant,
                           "training_id_sha256":stable_digest(sorted(ids)),"transform_state_sha256":initial})

def task_audit(task,files,d,proto,struct,prep,controls,states):
    for name in TASK_SPLITS[task]:
        r=read_roles(files[f"{task}__{name}.csv.gz"],d,["fit","cal","test"])
        structural_check(task,name,d,r,"outer",struct)
        fit=d.loc[r.eq("fit")]
        scopes=[("outer_fit",fit,{"cal":d.loc[r.eq("cal")],"test":d.loc[r.eq("test")]})]
        inner_valid_sets=[]
        for j in range(1,4):
            ri=read_roles(files[f"{task}__{name}_inner{j}.csv.gz"],fit,["inner_train","inner_valid"])
            structural_check(task,name,fit,ri,"inner",struct,j)
            tr=fit.loc[ri.eq("inner_train")];va=fit.loc[ri.eq("inner_valid")]
            inner_valid_sets.append(set(va.index))
            if task!="HRS": require(not ri.eq("purged").any(),"Unexpected inner purged rows")
            scopes.append((f"inner_{j}",tr,{"validation":va}))
        if task!="HRS":
            require(sum(map(len,inner_valid_sets))==len(fit) and set.union(*inner_valid_sets)==set(fit.index),
                    "Inner validation folds do not cover fitting set exactly once")
        pp=proto["feature_panels"][task]
        primary=pp[proto["primary_panels"][task]]
        cat=proto["categorical_features"][task]
        for scope,tr,targets in scopes:
            for variant,cols in pp.items():
                audit_panel(task,name,scope,variant,cols,cat,tr,targets,proto,prep,controls,states)
            audit_panel(task,name,scope,"primary_without_sex",[c for c in primary if c!="sex"],cat,tr,targets,proto,prep,controls,states)
            if task=="HRS":
                q=tr.loc[tr.strict_code_consistency.eq(1)]
                targets_q={r:v.loc[v.strict_code_consistency.eq(1)] for r,v in targets.items()}
                audit_panel(task,name,scope,"primary_strict_code_consistency",primary,cat,q,targets_q,proto,prep,controls,states)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",default=str(PROJECT/"Results"))
    ap.add_argument("--lock-run",help="Committed Phase 06B directory; default locates reviewed digest")
    ap.add_argument("--expected-lock-sha256",default=EXPECTED_LOCK)
    args=ap.parse_args()
    results=Path(args.results).resolve()
    require(results.is_dir(),"Results directory missing")
    expected=args.expected_lock_sha256.lower()
    require(len(expected)==64 and all(c in "0123456789abcdef" for c in expected),"Invalid expected SHA-256")
    out=results/("07A_E01_Protocol_Verification_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    share=out/"Share_Reports"; private=out/"PRIVATE_DO_NOT_UPLOAD"
    share.mkdir(parents=True); private.mkdir()
    hashes=[]; structural=[]; prep=[]; controls=[]; private_states=[]
    verified=0; error=None; env=version_info()
    try:
        folder=find_lock(results,args.lock_run,expected)
        files,proto,env,verified=verify_lock(folder,expected,hashes)
        data={}
        for task in TASK_SPLITS:
            data[task]=load_cohort(files[task+"_candidate.csv.gz"],task)
        i,e=data["NHANES_INTERVIEW"],data["NHANES_EXAM"]
        require(set(e.index)<=set(i.index),"Corrected exam not subset of interview")
        for c in ["group_id","y","cycle","age","sex","ever_smoked"]:
            pd.testing.assert_series_equal(e[c],i.loc[e.index,c],check_dtype=False,check_names=False)
        require((len(data["HRS"].loc[data["HRS"].strict_code_consistency.eq(1)]),
                int(data["HRS"].loc[data["HRS"].strict_code_consistency.eq(1),"y"].sum()))==(131033,5479),
                "HRS strict consistency subset differs")
        for task in TASK_SPLITS:
            print("[E01]",task,flush=True)
            task_audit(task,files,data[task],proto,structural,prep,controls,private_states)
        require(len(prep)==104 and len(controls)==104,"Unexpected number of panel-learning contexts")
        require(len(structural)==91,"Unexpected structural registry size")
        status="E01_PASSED"
    except Exception as exc:
        error=type(exc).__name__+": "+str(exc)
        print("[BLOCKED]",error,flush=True)
        status="E01_BLOCKED"
    for name,rows in [("01_Manifest_Verification",hashes),("02_Structural_Audit",structural),
                      ("03_Preprocessing_Audit",prep),("04_Control_Tests",controls)]:
        pd.DataFrame(rows or [{"status":"NO_ROWS"}]).to_csv(share/(name+".csv"),index=False)
    jwrite(private/"E01_Training_State_Hashes.json",private_states)
    jwrite(share/"05_E01_Summary.json",{
        "status":status,"no_classifier_training":True,"no_resampling":True,"no_predictions":True,
        "locked_manifest_sha256":expected,"E01_script_sha256":sha(Path(__file__)),
        "verified_locked_files":verified,"structural_registry_rows":len(structural),
        "panel_learning_contexts":len(prep),"control_contexts":len(controls),
        "environment":env,"local":"WITHHELD","error_type":None if error is None else error.split(":")[0],
        "scope":"Structural known-group, observed-time, and training-only preprocessing verification only; not proof of clinical timing, patient identity or absence of all leakage.",
        "next":"E02 if E01_PASSED; SMOTENC requires separately recorded dependency for E04."})
    print(f"[{status}] {out}\nUpload ONLY Share_Reports. No classifier training.")
    return int(status!="E01_PASSED")

if __name__=="__main__":
    raise SystemExit(main())
