#!/usr/bin/env python3
"""Phase 06B: audit and optionally lock only previously reviewed cohorts.
No model fitting. No raw data modified. Private rows and manifests stay local.
Run without --commit for a preflight; commit requires explicit V1 justification
and confirmation of applicable data-use permissions. A V2 refresh needs re-audit.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, platform, sys
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd

PROJECT = Path(r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template")
SEED = 20261229
SITES = ["Cleveland", "Hungary", "Switzerland", "VA_Long_Beach"]
CYCLES = ["2017-March_2020_PrePandemic", "2021-August_2023"]
P = {
    "HRS": {"baseline_candidate":["age","bmi","hypertension","diabetes","stroke","arthritis","cesd","sex"],
            "demographic":["age","sex"]},
    "UCI": {"common_diagnostic":["age","sex","cp","trestbps","fbs","restecg","thalach","exang","oldpeak"],
            "reduced_diagnostic":["age","sex","cp","trestbps"],
            "expanded_retrospective":["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"]},
    "NHANES_INTERVIEW":{"interview":["age","sex","ever_smoked"]},
    "NHANES_EXAM":{"interview_matched":["age","sex","ever_smoked"],
                   "exam":["age","sex","ever_smoked","bmi","sbp","dbp"],
                   "lab_exploratory":["age","sex","ever_smoked","bmi","sbp","dbp","hba1c","hdl","total_chol"]}
}
CAT = {"HRS":["sex","hypertension","diabetes","stroke","arthritis"],
       "UCI":["sex","cp","fbs","restecg","exang","slope","ca","thal"],
       "NHANES_INTERVIEW":["sex","ever_smoked"],"NHANES_EXAM":["sex","ever_smoked"]}
# Counts from the reviewed 06A and corrected 06A.1 aggregate reports.
EXPECTED = {"HRS":(138607,5632,27009), "UCI":(918,508,918),
            "NHANES_INTERVIEW":(16977,825,16977),"NHANES_EXAM":(14557,703,14557)}
OUTER = {"HRS":{"temporal_group":{"fit":(63595,2558),"cal":(21479,872),"test":(3792,173),"purged":(49741,2029)}},
         "UCI":{f"LOSO_{s}":dict(zip(["fit","cal","test","purged"], cnt)) for s,cnt in zip(SITES,[
          [(492,287),(123,82),(303,139),(0,0)],[(500,320),(125,82),(293,106),(0,0)],
          [(636,308),(159,85),(123,115),(0,0)],[(575,287),(144,73),(199,148),(0,0)]])},
         "NHANES_INTERVIEW":{"cycle_transfer":{"fit":(7363,327),"cal":(1841,96),"test":(7773,402),"purged":(0,0)}},
         "NHANES_EXAM":{"cycle_transfer":{"fit":(6814,288),"cal":(1704,93),"test":(6039,322),"purged":(0,0)}}}
MODEL_GRID = {
 "dummy":[{"strategy":"prior"}],
 "logistic":[{"penalty":"l2","C":c,"solver":"lbfgs","max_iter":2000} for c in [.01,.1,1,10]],
 "random_forest":[{"n_estimators":300,"max_depth":d,"min_samples_leaf":l,"max_features":"sqrt","random_state":SEED} for d in [4,8,None] for l in [2,5]],
 "gradient_boosting":[{"n_estimators":n,"learning_rate":lr,"max_depth":d,"random_state":SEED} for n in [100,200] for lr in [.03,.1] for d in [2,3]]
}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""): h.update(b)
    return h.hexdigest()

def write_json(p,obj):
    p.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")

def require(ok,msg):
    if not bool(ok): raise ValueError(msg)

def unique_dir(results, value, glob, label):
    if value:
        p=Path(value).resolve()
    else:
        dirs=sorted(x for x in results.glob(glob) if x.is_dir())
        require(len(dirs)==1,f"Expected exactly one {label} folder; specify its path explicitly.")
        p=dirs[0].resolve()
    require(p.is_dir(),f"Missing {label} directory: {p}")
    return p

def read_json(p): return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def safe_file(root, relative):
    root=Path(root).resolve(); p=(root/relative).resolve()
    require(p.is_relative_to(root) and p.is_file(),f"Missing or unsafe file: {relative}")
    return p

def check_y(d):
    require(d.y.notna().all() and d.y.isin([0,1]).all(),"Nonbinary or missing outcome")

def stats(d):
    return (len(d),int(d.y.sum()))

def cohort(p, task):
    d=pd.read_csv(p,dtype={"row_id":str,"group_id":str})
    require({"row_id","group_id","y"}<=set(d.columns),f"{task}: required fields absent")
    require(d.row_id.notna().all() and d.group_id.notna().all() and d.row_id.is_unique,f"{task}: bad ID")
    require(d.row_id.str.len().gt(0).all() and d.group_id.str.len().gt(0).all(),f"{task}: blank ID")
    check_y(d)
    require((len(d),int(d.y.sum()),d.group_id.nunique())==EXPECTED[task],f"{task}: candidate count differs from reviewed reports")
    require(set(sum(P[task].values(),[]))<=set(d.columns),f"{task}: allowed predictors absent")
    for c in set(sum(P[task].values(),[])):
        a=pd.to_numeric(d[c],errors="coerce")
        require(d[c].notna().sum()==a.notna().sum() and np.isfinite(a.dropna()).all(),f"{task}: invalid predictor values in {c}")
    return d.set_index("row_id",drop=False)

def roles(p,d,allowed,name,expected=None):
    s=pd.read_csv(p,dtype={"row_id":str,"role":str})
    require(s.columns.tolist()==["row_id","role"],f"{name}: unexpected columns")
    require(s.row_id.notna().all() and s.row_id.is_unique and set(s.row_id)==set(d.index),f"{name}: invalid row membership")
    require(s.role.notna().all() and set(s.role)<=set(allowed),f"{name}: invalid role")
    s=s.set_index("row_id").reindex(d.index).role
    groups={}
    rows=[]
    for r in allowed:
        q=d.loc[s.eq(r)]
        if r!="purged":
            require(len(q)>0 and q.y.nunique()==2,f"{name}: insufficient class support in {r}")
            groups[r]=set(q.group_id)
        if expected is not None:
            require(stats(q)==tuple(expected[r]),f"{name}: {r} count differs from reviewed report")
        rows.append({"split":name,"role":r,"rows":len(q),"positive":int(q.y.sum()),
                     "negative":int(len(q)-q.y.sum()),"unique_groups":int(q.group_id.nunique())})
    g=list(groups)
    for i,x in enumerate(g):
        for y in g[i+1:]: require(not groups[x]&groups[y],f"{name}: group overlap {x}/{y}")
    return s,rows

def common_splits(task,d,run,files,records):
    pref=run/"PRIVATE_DO_NOT_UPLOAD"
    for name,expected in OUTER[task].items():
        f=f"{task}__{name}.csv.gz"
        s,rows=roles(files[f],d,["fit","cal","test","purged"],f"{task}/{name}",expected)
        records.extend(rows)
        fit=d.loc[s.eq("fit")]
        test=d.loc[s.eq("test")]
        cal=d.loc[s.eq("cal")]
        if task=="HRS":
            q=d.loc[s.isin(["fit","cal"])]
            require(q.label_month_proxy.le(2016*12+11).all(),"HRS fit/cal outcome cutoff")
            require(test.index_month.ge(2018*12).all(),"HRS test index cutoff")
            require(q.label_month_proxy.max()<test.index_month.min(),"HRS outer temporal overlap")
        elif task=="UCI":
            site=name.removeprefix("LOSO_")
            require(test.site.eq(site).all() and set(test.index)==set(d.index[d.site.eq(site)]),
                    f"{name}: held-out hospital incomplete")
            require(not fit.site.eq(site).any() and not cal.site.eq(site).any(),f"{name}: held-out site in development")
        else:
            require(fit.cycle.eq(CYCLES[0]).all() and cal.cycle.eq(CYCLES[0]).all() and test.cycle.eq(CYCLES[1]).all(),
                    f"{name}: cycle overlap")
        # Inner manifests cover exactly the outer fitting rows, never calibration/test.
        val_members=[]
        for j in range(1,4):
            fn=f"{task}__{name}_inner{j}.csv.gz"
            si,ri=roles(files[fn],fit,["inner_train","inner_valid","purged"],f"{task}/{name}/inner{j}")
            records.extend(ri)
            tr=fit.loc[si.eq("inner_train")]; va=fit.loc[si.eq("inner_valid")]
            if task=="HRS":
                start,end=[(2006,2010),(2010,2014),(2014,2017)][j-1]
                require(tr.label_month_proxy.lt(start*12).all() and va.index_month.ge(start*12).all()
                        and va.index_month.lt(end*12).all(),f"{name}: inner chronological failure")
                require(tr.label_month_proxy.max()<va.index_month.min(),f"{name}: inner temporal overlap")
            else:
                require(not si.eq("purged").any(),f"{name}: unexpected inner purge")
            val_members.append(set(va.index))
        if task!="HRS":
            require(sum(map(len,val_members))==len(fit) and set.union(*val_members)==set(fit.index),
                    f"{name}: inner validation folds fail exactly-once coverage")

def protocol(justification):
    return {
      "version":"06B-v1","seed":SEED,"model_training_performed":False,
      "source_decision":{"HRS":"RAND HRS 1992-2022 V1, May 2025 archive; V2 not yet re-audited",
          "V1_justification":justification or "Pending explicit approval",
          "UCI":"four original processed hospital files","NHANES":"06A.1 corrected 2017-March 2020 and 2021-August 2023",
          "LOCAL":"193-patient cohort reserved; no modeling, no row export, pending provenance, ethics and endpoint review"},
      "claims":{"HRS":"next observed reported heart-status transition, age >=50, self interviewed, 12-36 months, conditional on observed follow-up; retrospective temporal holdout; not incident diagnosis or prospective deployment",
          "UCI":"retrospective diagnostic classification; site holdout; no verified patient IDs or pretest chronology",
          "NHANES":"retrospective self-reported prior CHD; cross-cycle unweighted sample benchmark only, not national prevalence or external validation of a different task",
          "local":"not cleared; verification only after separate amendment"},
      "primary_panels":{"HRS":"baseline_candidate","UCI":"common_diagnostic","NHANES_INTERVIEW":"interview","NHANES_EXAM":"exam"},
      "feature_panels":P,"categorical_features":CAT,
      "extras":{"HRS":"demographic and strict-code-consistency sensitivity, restrict frozen split roles; no resplitting",
                "UCI":"reduced and expanded retrospective sensitivity",
                "NHANES_EXAM":"interview_matched and lab_exploratory sensitivity on exact same examination rows and split roles; not independent from interview cohort"},
      "forbidden_predictors":["row_id","group_id","y","race_audit","site","cycle","wave","index_month","label_month_proxy",
                              "elapsed_months","strict_code_consistency","next_heart_since_last","baseline_dispute_flag",
                              "followup_dispute_flag","interview_weight","mec_weight","SDMVSTRA","SDMVPSU"],
      "predictor_policy":"Strict allowlist: only the named panel columns may enter a model; metadata never enters preprocessing.",
      "split_protocol":{"HRS":"participant-disjoint, outcome month before cutoff, later baseline test; 3 forward inner splits",
                        "UCI":"4 leave-one-hospital-out outer splits; 3 group inner folds",
                        "NHANES":"older cycle development; later cycle test; 3 group inner folds",
                        "fit_only":"preprocessing, resampling, feature encoding and hyperparameter fitting",
                        "calibration_only":"natural calibration split, sigmoid calibration and diagnostic Youden threshold",
                        "test":"natural, fixed test roles; no selection, preprocessing fit, threshold tuning or repeated adaptive inspection"},
      "preprocessing":{"numeric":"training median, missing indicator for each retained numeric feature; scale numeric only for logistic; drop training-all-missing features and record",
                      "categorical":"training-derived one-hot categories; explicit missing and unknown handling, no arbitrary numeric ordering",
                      "SMOTENC":"impute and encode categories with training-only ordinal codes prior to synthesis; treat categorical missing indicators as categorical; one-hot after synthesis; keep synthesis within active learning fold",
                      "no_fit_on_validation_calibration_test":True},
      "classifiers":MODEL_GRID,
      "balancing":{"none":"reference; natural distribution",
                   "class_weight":"inverse-frequency N/(2*n_y) from active training labels; sklearn sample_weight where applicable",
                   "ROS":"training only, target minority:majority 1:1, fixed seed",
                   "SMOTENC":"training only, target 1:1, k=5 provided >=6 minority rows and valid mixed features; otherwise NA",
                   "dummy":"no resampling or weighting","matching":"same fold roles and ordered grid for matched comparisons; fixed-config contrast uses unbalanced-selected config"},
      "selection":{"primary":"mean unweighted inner-fold average precision of raw probability predictions; highest wins, first ordered configuration on exact tie",
                  "final_refit":"refit selected config on outer F only",
                  "calibration":"sigmoid on unresampled C when each class >=30, otherwise identity and record reason; fit on clipped logits (epsilon 1e-6)",
                  "thresholds":{"primary":0.5,"secondary":"C-only Youden J; highest threshold among maximizing finite observed probabilities (and 0,1); descriptive, not clinical utility"},
                  "no_best_test_model_selection":True},
      "metrics":{"discrimination":["AUROC","noninterpolated average precision"],
                 "classification":["balanced accuracy","accuracy","sensitivity","specificity","precision","F1"],
                 "calibration":["Brier","calibration-in-the-large","calibration slope"],
                 "calibration_note":"intercept with logit offset; slope and intercept jointly fitted for slope; undefined/nonconvergence recorded NA",
                 "fairness":"SPD=P(predicted favorable|g)-P(predicted favorable|ref); DI=ratio of those favorable rates; EOD=TPR adverse(g)-TPR adverse(ref); favorable=predicted no adverse outcome",
                 "sensitive_groups":"coded sex within each dataset; HRS/NHANES race codes audit only; group codes/labels checked against source codebook before reporting; female vs male reference, race non-reference vs codebook-confirmed White reference",
                 "support":"total <20 or fewer than 10 denominator-conditioning cases: low support, no inferential claim; zero denominator undefined; missing sensitive values separately counted",
                 "sex_sensitivity":"repeat matched primary panel without sex as predictor for E05; no race input"},
      "statistics":{"bootstrap":2000,"seed":SEED,"confidence":0.95,
                    "estimator":"paired fixed-test independent-group bootstrap: HRS participant, UCI site-specific observed group, NHANES released person; conditional on fitted models and selected sample",
                    "interval":"percentile; skip and count degenerate resamples; require >=90% valid replicates; NA otherwise",
                    "site_reporting":"UCI four site-specific results, unweighted macro summary descriptive, never treat held-out sites as iid patient-level pooled predictions",
                    "NHANES":"unweighted sample metrics and conditional intervals only, no national claims; use survey-design analysis separately if justified",
                    "multiplicity":"HRS primary and UCI site-specific pairwise AP contrasts versus logistic; 3 balancing contrasts vs none for each nominated classifier; report effect/CI descriptively, apply Holm within declared family if formal tests are performed; no adaptive family after results"},
      "experiments":{
          "E01":"independent verification of locked IDs, membership, timing proxies, predictor whitelist and train-only transformations; no classifier scores required",
          "E02":"dummy, logistic, RF, GB natural-distribution baselines (primary panels); tune only inner validation",
          "E03":"separate deliberate leakage challenges on disposable copies; compare matched fixed test when possible; row-random/time-incompatible protocols descriptive, not paired; never modify locked files",
          "E04":"none, weights, ROS, SMOTENC on same splits; comparison within algorithm, matched tuning and fixed-config contrasts; feasibility failures explicit",
          "E05":"subgroup support and disparities using locked thresholds; sex-excluded sensitivity; no low-support superiority claim",
          "E06":"NHANES independent cross-cycle benchmark; do not pool incompatible outcome definitions; exam feature panels matched on rows",
          "E07":"inject labeled group/temporal/duplicate/predictor/preprocessing violations into disposable manifests; report detection and false flags by challenge type, including clean controls; no claims of perfect clinical provenance"
      },
      "lock_policy":"Later change requires a new version, reason, new hash and re-audit; post-test amendments labeled exploratory."
    }

def version_info():
    out={"python":platform.python_version(),"platform":platform.platform()}
    for p in ["numpy","pandas","scikit-learn","imbalanced-learn","pyreadstat","scipy"]:
        try: out[p]=version(p)
        except PackageNotFoundError: out[p]="not installed"
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",default=str(PROJECT/"Data")); ap.add_argument("--results",default=str(PROJECT/"Results"))
    ap.add_argument("--phase03"); ap.add_argument("--phase06a"); ap.add_argument("--phase06a1")
    ap.add_argument("--commit",action="store_true")
    ap.add_argument("--hrs-v1-justification",default="")
    ap.add_argument("--confirm-data-use",action="store_true",help="Confirm permission and institutional requirements for HRS/UCI/NHANES; not local source clearance")
    ap.add_argument("--verify-lock",help="Reverify every file in an existing PRIVATE_DO_NOT_UPLOAD/06B_Lock_Manifest.json")
    args=ap.parse_args()
    if args.verify_lock:
        mp=Path(args.verify_lock).resolve()
        manifest=read_json(mp)
        require(manifest["status"]=="LOCKED","Not a committed lock")
        summary=read_json(mp.parent.parent/"Share_Reports/04_Lock_Summary.json")
        require(summary["status"]=="LOCKED" and summary["manifest_sha256"]==sha(mp),"Lock manifest digest does not match summary")
        for item in manifest["files"]:
            p=Path(item["absolute_path"])
            require(p.is_file() and sha(p)==item["sha256"],f"Changed or missing locked file: {p}")
        print(f"Verified {len(manifest['files'])} locked files. No training.");return 0
    data,results=Path(args.data).resolve(),Path(args.results).resolve()
    require(data.is_dir() and results.is_dir() and results!=data and data not in results.parents,"Invalid data/results roots")
    a=unique_dir(results,args.phase06a,"06A_Candidate_Cohorts_*","Phase06A")
    b=unique_dir(results,args.phase06a1,"06A1_NHANES_Corrected_*","Phase06A.1")
    c=unique_dir(results,args.phase03,"03_Provenance_Integrity_*","Phase03")
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out=results/f"06B_Protocol_{stamp}"; share=out/"Share_Reports"; private=out/"PRIVATE_DO_NOT_UPLOAD"
    share.mkdir(parents=True);private.mkdir()
    checks=[]; records=[]; registered={}
    def lockfile(p,category,expected=None):
        p=Path(p).resolve(); require(p.is_file(),f"File absent: {p}")
        digest=sha(p); require(expected is None or digest==str(expected).lower(),f"Hash mismatch: {p.name}")
        registered[str(p)]={"absolute_path":str(p),"sha256":digest,"category":category,"bytes":p.stat().st_size}
        return p
    def check(name,note): checks.append({"check":name,"status":"PASS","note":note})
    prot=protocol(args.hrs_v1_justification.strip())
    try:
        ma=read_json(lockfile(a/"Share_Reports/09_Run_Summary.json","prior_report"))
        mb=read_json(lockfile(b/"Share_Reports/10_Run_Summary.json","prior_report"))
        require(ma["status"]=="CANDIDATE_ONLY" and ma["no_training"] and ma["blocked"]==0,"06A baseline status invalid")
        require(mb["status"]=="CORRECTED_CANDIDATE_ONLY" and mb["no_training"],"06A.1 corrected status invalid")
        lockfile(a/"Share_Reports/08_Proposed_Experimental_Protocol.json","prior_report")
        ga=pd.read_csv(lockfile(a/"Share_Reports/06_Gates.csv","prior_report"))
        gb=pd.read_csv(lockfile(b/"Share_Reports/09_Gates.csv","prior_report"))
        require(not ga.status.eq("BLOCKED").any() and not gb.status.eq("BLOCKED").any(),"Prior blocking gate")
        require(((gb.check=="MEC_exam_eligibility")&(gb.status=="PASS")).any(),"Corrected MEC eligibility not passed")
        dm=pd.read_csv(lockfile(b/"Share_Reports/02_DEMO_Exam_Status.csv","prior_report"))
        require(dm.examined.tolist()==[14300,8860] and dm.interview_only.tolist()==[1260,3073]
                and dm.adult_examined_maximum.tolist()==[8544,6064] and dm.status_weight_agreement.astype(str).str.lower().eq("true").all(),
                "CDC examination check mismatch")
        tiny=pd.read_csv(lockfile(b/"Share_Reports/03_Tiny_Number_Normalization.csv","prior_report"))
        require(((tiny.file=="DEMO_L.xpt")&(tiny.variable=="WTMEC2YR")&(tiny.nonzero_tiny_values==3073)).any(),"Correction does not match reviewed run")
        check("prior_gates","06A and corrected 06A.1 match reviewed status")
        mf=pd.read_csv(lockfile(c/"01_Provenance_Source_Manifest.csv","source_manifest"))
        require(mf.relative_path.is_unique,"Duplicate Phase03 paths")
        old=dict(zip(mf.relative_path.str.replace("\\","/",regex=False),mf.sha256.astype(str).str.lower()))
        for run in [a,b]:
            hashes=pd.read_csv(lockfile(run/"Share_Reports/01_Source_Hash_Check.csv","prior_report"))
            require(len(hashes)==(24 if run==a else 16),"Unexpected source report size")
            require(hashes.path.is_unique and hashes.phase03_match.astype(str).str.lower().eq("true").all(),"Prior hash verification failed")
            for r in hashes.itertuples():
                if run==a and (r.path.startswith("NHANES/") or r.path.startswith("HFAGM/")): continue
                require(r.path in old and old[r.path]==r.sha256.lower(),"Source hash not approved in Phase03")
                lockfile(safe_file(data,r.path),"native_source",r.sha256)
        check("source_hashes","HRS/UCI + corrected NHANES native files rehashed and reconciled against Phase03")
        datasets={}
        for task in EXPECTED:
            run=a if task in ["HRS","UCI"] else b
            priv=run/"PRIVATE_DO_NOT_UPLOAD"
            bm=read_json(lockfile(priv/"bundle_manifest.json","bundle_manifest"))
            names=[f"{task}_candidate.csv.gz"]
            for name in OUTER[task]:
                names += [f"{task}__{name}.csv.gz"]+[f"{task}__{name}_inner{i}.csv.gz" for i in range(1,4)]
            fs={}
            for n in names:
                require(n in bm and isinstance(bm[n],str),f"Manifest missing {n}")
                fs[n]=lockfile(safe_file(priv,n),"private_cohort_or_split",bm[n])
            d=cohort(fs[names[0]],task)
            datasets[task]=d
            if task=="HRS":
                require(d.age.ge(50).all() and d.wave.isin(range(4,16)).all(),"HRS age/wave eligibility")
                require(d.elapsed_months.between(12,36).all() and (d.label_month_proxy-d.index_month).eq(d.elapsed_months).all(),"HRS interval eligibility")
                q=d.loc[d.strict_code_consistency.eq(1)]
                require(stats(q)==(131033,5479),"HRS strict sensitivity count mismatch")
            if task=="UCI":
                require(set(d.site)==set(SITES),"UCI site labels")
                require(d.group_id.is_unique,"UCI known duplicate predictor groups remain")
            if task.startswith("NHANES"):
                require(d.age.ge(20).all() and d.group_id.is_unique and set(d.cycle)==set(CYCLES),"NHANES adult/person/cycle check")
                if task=="NHANES_EXAM": require(d.mec_weight.gt(0).all(),"Corrected NHANES examination weight")
            common_splits(task,d,run,fs,records)
            check(task,"Cohort counts, private bundle hashes, outer and inner membership, class support and design constraints verified")
        i,e=datasets["NHANES_INTERVIEW"],datasets["NHANES_EXAM"]
        require(set(e.index)<=set(i.index),"NHANES exam cohort not subset of corrected interview cohort")
        for col in ["group_id","y","cycle","age","sex","ever_smoked"]:
            pd.testing.assert_series_equal(e[col],i.loc[e.index,col],check_dtype=False,check_names=False)
        check("NHANES_matching","Examination cohort is a consistent subset; matched panels use examination split roles")
        # Record audit scripts if available; the actual cohorts and source files are still hash checked.
        code_dir=Path(__file__).resolve().parent
        for n in ["06A_Construct_Candidate_Cohorts.py","06A1_Correct_NHANES_Exam_Cohort.py"]:
            p=code_dir/n
            require(p.is_file(),f"Missing code prerequisite {n}")
            lockfile(p,"construction_code")
        base=registered[str((code_dir/"06A_Construct_Candidate_Cohorts.py").resolve())]["sha256"]
        require(base==mb["base_script_sha256"],"06A construction script differs from the one used for correction")
        lockfile(Path(__file__),"locking_code")
        check("construction_code","Construction scripts hashed; 06A matches corrected-run recorded hash")
        # Explicitly require permission and version acceptance only at commit.
        status="PREFLIGHT_PASSED_NOT_LOCKED"
        if args.commit:
            require(args.confirm_data_use,"Commit requires explicit HRS/UCI/NHANES data-use confirmation")
            require(len(args.hrs_v1_justification.strip())>=20,"Commit requires explicit substantive V1 justification")
            status="LOCKED"
        else:
            checks.append({"check":"approval","status":"PENDING","note":"No commit requested; HRS V1 justification and data-use confirmation required"})
        write_json(share/"02_Experimental_Protocol.json",prot)
        lockfile(share/"02_Experimental_Protocol.json","protocol")
        if status=="LOCKED":
            write_json(private/"06B_Lock_Manifest.json",{"status":status,"created_utc":stamp,"files":list(registered.values()),"environment":version_info()})
            lock_sha=sha(private/"06B_Lock_Manifest.json")
        else: lock_sha=None
        write_json(share/"04_Lock_Summary.json",{"status":status,"no_training":True,
           "manifest_sha256":lock_sha,"verified_files":len(registered),"cohort_counts":EXPECTED,"environment":version_info(),
           "HRS_version":"V1 archive; V2 needs separate audit","local":"WITHHELD",
           "note":"Lock integrity is not clinical validation; claims limited by protocol. Private manifest remains local."})
    except Exception as err:
        checks.append({"check":"preflight","status":"BLOCKED","note":type(err).__name__+": inspect local console"})
        write_json(share/"04_Lock_Summary.json",{"status":"BLOCKED","no_training":True})
        print("[BLOCKED]",type(err).__name__,str(err)); status="BLOCKED"
    pd.DataFrame(checks).to_csv(share/"01_Lock_Checks.csv",index=False)
    pd.DataFrame(records or [{"status":"NO_ROWS"}]).to_csv(share/"03_Split_Registry.csv",index=False)
    print(f"[{status}] {out}\nUpload ONLY Share_Reports. No model training.")
    return int(status=="BLOCKED")

if __name__=="__main__":
    raise SystemExit(main())
