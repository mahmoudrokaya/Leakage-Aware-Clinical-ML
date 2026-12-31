#!/usr/bin/env python3
"""E06: NHANES cross-cycle benchmarking and prespecified HRS/UCI sensitivities.
All secondary panels follow 06B and E01. Retune naturally on original inner roles;
HRS strict-code sensitivity restricts existing roles, never resplits.
All development frozen before test scoring. No Local data; no E03 invalid models.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, importlib.util, json, os, sys, time
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT=Path(r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template")
LOCK="7d71afd0aed85ab9687c7cbc578cf574200a557688ccc7e9161fbb176137bccb"
E05B_SHA="1125ffa75f606cc3310e6337ce2d7b6f862f9ce5c9684925a38561a9fbee01db"
E05B_FREEZE="7563d53c0c391cc53a36d5f769008ca0c06fd75a69b7e6b1ebcdadb5f90d0b50"
SEED=20261229
BOOT=2000
ALGS=("logistic","random_forest","gradient_boosting")
PANELS={"HRS":("demographic","primary_strict_code_consistency"),
        "UCI":("reduced_diagnostic","expanded_retrospective"),
        "NHANES_EXAM":("interview_matched","lab_exploratory")}
STRICT="primary_strict_code_consistency"
THRESHOLDS=("fixed_0.5","calibration_Youden")

def req(ok,msg):
    if not bool(ok):raise ValueError(msg)

def import_e05b():
    p=Path(__file__).resolve().parent/"07E2_E05B_Sex_Excluded_Sensitivity.py"
    req(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==E05B_SHA,"Approved E05B script missing or changed")
    spec=importlib.util.spec_from_file_location("approved_e05b",p)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def find_e05b(e2,e5b,results,explicit):
    folders=[Path(explicit).resolve()] if explicit else sorted(results.glob("07E2_E05B_Sex_Excluded_*"))
    good=[]
    for d in folders:
        f=d/"Share_Reports/09_E05B_Summary.json"
        if not f.is_file():continue
        s=e2.read(f)
        if s.get("status")=="E05B_COMPLETED" and s.get("script_sha256")==E05B_SHA and s.get("development_sha256")==E05B_FREEZE:good.append(d)
    req(len(good)==1,"Specify exact successful E05B folder with --e05b-run")
    d=good[0];s=e2.read(d/"Share_Reports/09_E05B_Summary.json")
    req(s["inner_fits"]==378 and s["final_models"]==21 and s["paired_fairness_rows"]==342 and s["locked_files_verified"]==71,"E05B summary mismatch")
    req(e5b.verify(e2,d/"PRIVATE_DO_NOT_UPLOAD")==E05B_FREEZE,"E05B development mismatch")
    return e2.sha(d/"Share_Reports/09_E05B_Summary.json")

def get_cols(proto,task,panel):
    primary=proto["primary_panels"][task]
    cols=list(proto["feature_panels"][task][primary if panel==STRICT else panel])
    req(not set(cols)&set(proto["forbidden_predictors"]),"Forbidden predictor in secondary panel")
    req(len(cols)==len(set(cols)) and len(cols)>0,"Invalid panel")
    return cols,proto["categorical_features"][task]

def subset(d,panel):
    return d.loc[d.strict_code_consistency.eq(1)] if panel==STRICT else d

def get_scopes(e1,d,task,split,panel,files):
    r=e1.read_roles(files[f"{task}__{split}.csv.gz"],d,["fit","cal","test"])
    fullF=d.loc[r.eq("fit")]
    F=subset(fullF,panel);C=subset(d.loc[r.eq("cal")],panel);T=subset(d.loc[r.eq("test")],panel)
    inner=[]
    for j in (1,2,3):
        ri=e1.read_roles(files[f"{task}__{split}_inner{j}.csv.gz"],fullF,["inner_train","inner_valid"])
        tr=subset(fullF.loc[ri.eq("inner_train")],panel)
        va=subset(fullF.loc[ri.eq("inner_valid")],panel)
        inner.append((f"inner_{j}",tr,va))
    for a,b in [(F,C),(F,T),(C,T)]+[(tr,va) for _,tr,va in inner]:
        req(len(a)>0 and len(b)>0 and a.y.nunique()==b.y.nunique()==2,"Restricted role has insufficient class support")
        req(not set(a.index)&set(b.index) and not set(a.group_id)&set(b.group_id),"Restricted group overlap")
    return F,C,T,inner

def prep(e1,e2,states,cols,cat,task,split,panel,scope,tr,va):
    enc,a,b,c,d=e2.prep_fit(e1,states,task,split,scope,panel,cols,cat,tr,va)
    audit={"task":task,"split":split,"panel":panel,"scope":scope,"fit_rows":len(tr),"fit_positive":int(tr.y.sum()),
           "holdout_rows":len(va),"holdout_positive":int(va.y.sum()),"fit_groups":int(tr.group_id.nunique()),
           "fit_id_sha256":e1.stable_digest(sorted(tr.index)),"state_sha256":enc.state_hash(),"features":";".join(cols),
           "encoded_features":a.shape[1],"all_missing_numeric_dropped":";".join(enc.state["dropped"]),
           "matches_E01":True,"holdout_resampling":0,"group_overlap":0,"strict_role_restriction":panel==STRICT}
    return (enc,a,b,c,d,tr.y.to_numpy(int),va.y.to_numpy(int)),audit

def develop(e1,e2,proto,files,states,data,private,jobs):
    trials=[];selected=[];audit=[]
    for k in ("trials","models"):(private/k).mkdir(exist_ok=True)
    for task,variants in PANELS.items():
        d=data[task]
        for split in e1.TASK_SPLITS[task]:
            for panel in variants:
                cols,cat=get_cols(proto,task,panel)
                F,C,_,folds=get_scopes(e1,d,task,split,panel,files)
                inner=[]
                for scope,tr,va in folds:
                    v,a=prep(e1,e2,states,cols,cat,task,split,panel,scope,tr,va);inner.append(v);audit.append(a)
                outer,a=prep(e1,e2,states,cols,cat,task,split,panel,"outer_fit",F,C);audit.append(a)
                for alg in ALGS:
                    grid=proto["classifiers"][alg];name=f"{task}__{split}__{panel}__{alg}";tt=[]
                    for idx,params in enumerate(grid):
                        for j in (1,2,3):
                            path=private/"trials"/f"{name}__c{idx:02d}__f{j}.json"
                            ident={"task":task,"split":split,"panel":panel,"algorithm":alg,"config_index":idx,"fold":j,"parameters":params}
                            if path.exists():
                                rec=e2.read(path);req(all(rec[k]==v for k,v in ident.items()) and np.isfinite(rec["validation_AP"]),"Invalid trial checkpoint")
                            else:
                                _,a,b,c,dv,y,vy=inner[j-1];start=time.perf_counter()
                                clf=e2.fit_model(alg,params,b if alg=="logistic" else a,y,jobs)
                                p=e2.prob(clf,dv if alg=="logistic" else c)
                                rec={**ident,"validation_AP":float(average_precision_score(vy,p)),"validation_AUROC":float(roc_auc_score(vy,p)),"seconds":time.perf_counter()-start}
                                e2.write(path,rec);print(f"[INNER] {name} c{idx+1} f{j}",flush=True)
                            tt.append(rec)
                    trials.extend(tt)
                    means=[float(np.mean([r["validation_AP"] for r in tt if r["config_index"]==idx])) for idx in range(len(grid))]
                    best=max(range(len(grid)),key=lambda i:means[i])
                    enc,a,b,c,dv,y,cy=outer
                    meta=private/"models"/(name+".json");binary=private/"models"/(name+".joblib")
                    if meta.exists():
                        rec=e2.read(meta)
                        req(rec["selected_index"]==best and rec["parameters"]==grid[best] and rec["model_sha256"]==e2.sha(binary)
                            and rec["preprocess_sha256"]==enc.state_hash() and rec["columns"]==cols,"Invalid refit checkpoint")
                    else:
                        start=time.perf_counter();clf=e2.fit_model(alg,grid[best],b if alg=="logistic" else a,y,jobs)
                        raw=e2.prob(clf,dv if alg=="logistic" else c);cal=e2.sigmoid_fit(cy,raw);thr=e2.youden(cy,e2.calibrate(raw,cal))
                        tmp=binary.with_suffix(".tmp");joblib.dump(clf,tmp,compress=3);os.replace(tmp,binary)
                        rec={"task":task,"split":split,"panel":panel,"algorithm":alg,"columns":cols,"selected_index":best,"parameters":grid[best],
                             "mean_inner_AP":means[best],"preprocess_state":enc.state,"preprocess_sha256":enc.state_hash(),"calibrator":cal,
                             "youden_threshold":thr,"model_sha256":e2.sha(binary),"fit_seconds":time.perf_counter()-start}
                        e2.write(meta,rec);print(f"[DEVELOPED] {name}",flush=True)
                    selected.append(rec)
    req(len(trials)==648 and len(selected)==36 and len(audit)==48,"Unexpected secondary-panel budget")
    return trials,selected,audit

def freeze(e2,private,audit):
    reg=private/"E06_Preprocessing_Audit.json"
    if reg.exists():req(e2.read(reg)==audit,"Audit checkpoint changed")
    else:e2.write(reg,audit)
    paths=[reg,private/"E06_Run_Identity.json"]+[f for folder in ("trials","models") for f in (private/folder).glob("*") if f.suffix in (".json",".joblib")]
    req(len(paths)==722,"Unexpected development checkpoint count")
    manifest={p.relative_to(private).as_posix():e2.sha(p) for p in sorted(paths)}
    f=private/"E06_Development_Frozen.json"
    if f.exists():req(e2.read(f)==manifest,"Development freeze changed")
    else:e2.write(f,manifest)
    return e2.sha(f)

def verify(e2,private):
    f=private/"E06_Development_Frozen.json";m=e2.read(f)
    req(len(m)==722,"Unexpected freeze count")
    for k,v in m.items():req(e2.sha(private/k)==v,"Altered E06 frozen checkpoint")
    return e2.sha(f)

def cohort_overlap(e1,data,files):
    # Same released person IDs and prior-CHD targets; no pooling of interview/exam.
    I,E=data["NHANES_INTERVIEW"],data["NHANES_EXAM"]
    ri=e1.read_roles(files["NHANES_INTERVIEW__cycle_transfer.csv.gz"],I,["fit","cal","test"])
    re=e1.read_roles(files["NHANES_EXAM__cycle_transfer.csv.gz"],E,["fit","cal","test"])
    req(set(E.index)<=set(I.index),"Examination cohort is not an interview subset")
    req(np.array_equal(I.loc[E.index].y.to_numpy(),E.y.to_numpy()) and np.array_equal(I.loc[E.index].group_id.to_numpy(),E.group_id.to_numpy()),"NHANES shared labels/groups differ")
    result=[]
    for a in ("fit","cal","test"):
        for b in ("fit","cal","test"):
            A=set(I.loc[ri.eq(a)].group_id);B=set(E.loc[re.eq(b)].group_id)
            overlap=len(A&B)
            result.append({"interview_role":a,"exam_role":b,"interview_groups":len(A),"exam_groups":len(B),"shared_person_groups":overlap,
                           "interpretation":"Cross-task overlap, not within-task train/test leakage; do not treat tasks as independent studies."})
            if (a=="test")!=(b=="test"):req(overlap==0,"Unexpected cross-cycle person overlap")
    return result

def primary_ref(e1,e2,e5,proto,files,data,reference):
    result=[]
    for task,splits in e1.TASK_SPLITS.items():
        d=data[task];panel=proto["primary_panels"][task]
        for split in splits:
            r=e1.read_roles(files[f"{task}__{split}.csv.gz"],d,["fit","cal","test"]);T=d.loc[r.eq("test")]
            y=T.y.to_numpy(int);w=np.ones(len(y))
            for alg in ("dummy",)+ALGS:
                z=reference[(reference.task==task)&(reference.split==split)&(reference.algorithm==alg)]
                raw,p,thr=e5.align(z,T);cache=(e2.rank_cache(raw),e2.rank_cache(p))
                for label,t in (("fixed_0.5",.5),("calibration_Youden",thr)):
                    scores=e2.metrics(y,raw,p,w,t,cache)
                    result.append({"task":task,"split":split,"panel":panel,"algorithm":alg,"threshold_kind":label,"threshold":t,
                                   "test_rows":len(y),"test_positive":int(y.sum()),"reference":"frozen_E02",**{k:e2.finite(v) for k,v in scores.items()}})
    req(len(result)==56,"Primary reference registry incomplete")
    return result

def score(e1,e2,e5,e5b,proto,files,data,reference,private,selected,share):
    frozen=verify(e2,private)
    points=[];deltas=[];preds=[];coverage=[]
    refs=primary_ref(e1,e2,e5,proto,files,data,reference)
    for task,variants in PANELS.items():
        cohort=data[task];primary=proto["primary_panels"][task]
        for split in e1.TASK_SPLITS[task]:
            for panel in variants:
                cols,cat=get_cols(proto,task,panel)
                F,C,T,_=get_scopes(e1,cohort,task,split,panel,files)
                y=T.y.to_numpy(int);_,g=np.unique(T.group_id.to_numpy(),return_inverse=True);G=int(g.max()+1)
                rng=np.random.default_rng(SEED)
                W=np.stack([np.bincount(rng.integers(0,G,size=G),minlength=G) for _ in range(BOOT)]).astype(np.float32)
                for role,d in (("fit",F),("cal",C),("test",T)):
                    for col in cols:
                        missing=int(d[col].isna().sum())
                        coverage.append({"task":task,"split":split,"panel":panel,"role":role,"feature":col,"rows":len(d),
                                         "positive":int(d.y.sum()),"missing":missing,"missing_fraction":missing/len(d)})
                for alg in ALGS:
                    rec=next(z for z in selected if z["task"]==task and z["split"]==split and z["panel"]==panel and z["algorithm"]==alg)
                    enc=e1.TrainingOnlyPreprocessor(cols,cat,F.index);enc.state=rec["preprocess_state"]
                    req(enc.state_hash()==rec["preprocess_sha256"],"Encoder freeze mismatch")
                    X,_=enc.transform(T[cols],scaled=alg=="logistic")
                    f=private/"models"/f"{task}__{split}__{panel}__{alg}.joblib"
                    req(e2.sha(f)==rec["model_sha256"],"Model artifact changed")
                    raw=e2.prob(joblib.load(f),X);p=e2.calibrate(raw,rec["calibrator"]);thr=rec["youden_threshold"]
                    z=reference[(reference.task==task)&(reference.split==split)&(reference.algorithm==alg)]
                    if panel==STRICT:
                        req(set(T.index)<=set(z.row_id),"Strict test not a subset of E02")
                        z=z[z.row_id.isin(T.index)]
                    base=e5.align(z,T)
                    meta={"task":task,"split":split,"panel":panel,"reference_panel":primary,"algorithm":alg,
                          "test_population":"strict_subset_same_rows" if panel==STRICT else "identical_full_test_rows",
                          "strict_training_calibration_restriction":panel==STRICT,"calibration_kind":rec["calibrator"]["kind"],
                          "comparison_mode":"retuned_natural_distribution"}
                    a,b=e5b.metrics_pair(e2,y,g,W,(base,(raw,p,thr)),meta);points.extend(a)
                    for q in b:
                        q["reference_value"]=q.pop("with_sex");q["candidate_value"]=q.pop("without_sex")
                        q["delta_candidate_minus_reference"]=q.pop("delta_without_minus_with")
                        deltas.append(q)
                    preds.append(pd.DataFrame({"task":task,"split":split,"panel":panel,"algorithm":alg,"row_id":T.index,"group_id":T.group_id.to_numpy(),
                                               "y":y,"raw_probability":raw,"calibrated_probability":p,"youden_threshold":thr}))
                print(f"[E06 TEST] {task}/{split}/{panel}",flush=True)
    req(len(points)==72 and len(deltas)==864 and len(preds)==36,"Incomplete secondary-panel evaluation")
    req(verify(e2,private)==frozen,"Development changed during test")
    pred=pd.concat(preds,ignore_index=True);req(not pred.duplicated(["task","split","panel","algorithm","row_id"]).any(),"Duplicate prediction registry")
    path=private/"E06_Test_Predictions.csv.gz";tmp=private/"E06_Test_Predictions.tmp"
    pred.to_csv(tmp,index=False,compression="gzip");os.replace(tmp,path)
    e2.write(private/"E06_Prediction_Integrity.json",{"file":path.name,"sha256":e2.sha(path),"rows":len(pred),"development_sha256":frozen})
    # Explicit benchmark view includes frozen primary NHANES and same-row secondary panels.
    nh=[{**q,"origin":"E02_frozen_primary"} for q in refs if q["task"].startswith("NHANES")]
    nh.extend({**q,"origin":"E06_matched_secondary"} for q in points if q["task"]=="NHANES_EXAM")
    req(len(nh)==28,"NHANES benchmark view incomplete")
    for name,rows in [("04_All_Primary_References.csv",refs),("05_Secondary_Panel_Performance.csv",points),
                      ("06_Paired_Panel_Deltas.csv",deltas),("07_NHANES_Cross_Cycle_Benchmark.csv",nh),
                      ("08_Feature_Coverage_by_Role.csv",coverage)]:
        e2.atomic_table(share/name,rows)
    return {"primary_reference_rows":len(refs),"secondary_performance_rows":len(points),"paired_delta_rows":len(deltas),
            "NHANES_benchmark_rows":len(nh),"coverage_rows":len(coverage),"private_prediction_rows":len(pred)}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--results",default=str(PROJECT/"Results"))
    for k in ("lock-run","e01-run","e02-run","e05b-run","resume"):p.add_argument("--"+k)
    p.add_argument("--jobs",type=int,default=-1);p.add_argument("--develop-only",action="store_true")
    args=p.parse_args();res=Path(args.results).resolve();req(res.is_dir(),"Missing results directory")
    out=Path(args.resume).resolve() if args.resume else res/("07F_E06_Panels_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    share=out/"Share_Reports";private=out/"PRIVATE_DO_NOT_UPLOAD"
    if args.resume:req(share.is_dir() and private.is_dir(),"Invalid resume path")
    else:share.mkdir(parents=True);private.mkdir()
    summary_path=share/"10_E06_Summary.json";summary={"status":"E06_BLOCKED","local":"WITHHELD"}
    try:
        e5b=import_e05b();e5=e5b.import_e05a();e4=e5.load_e04();e2=e4.load_e02();e1=e2.get_e01()
        if summary_path.exists():req(e2.read(summary_path).get("status")!="E06_COMPLETED","Already completed")
        lock=e1.find_lock(res,args.lock_run,LOCK);files,proto,env,n=e1.verify_lock(lock,LOCK,[])
        req(n==71 and proto["seed"]==SEED and proto["statistics"]["bootstrap"]==BOOT,"Locked protocol mismatch")
        _,states=e2.find_e01(res,args.e01_run);base,reference=e4.baseline(res,args.e02_run,e2)
        req(e2.read(base/"E02_Prediction_Integrity.json")["sha256"]==e5.E02_PRED,"E02 prediction anchor mismatch")
        prior=find_e05b(e2,e5b,res,args.e05b_run)
        identity={"script_sha256":e2.sha(Path(__file__)),"lock_sha256":LOCK,"E02_freeze":e4.E02_FREEZE,"E02_prediction_sha256":e5.E02_PRED,
                  "E05B_summary_sha256":prior,"E05B_development_sha256":E05B_FREEZE,"environment":env,"jobs":args.jobs,"seed":SEED,
                  "panels":{t:list(v) for t,v in PANELS.items()},"expected_inner_fits":648,"expected_final_models":36,
                  "E06A":"NHANES prior self-reported CHD cross-cycle unweighted sample benchmarks; interview and exam cohorts overlap; compare exam features on identical exam rows; lab panel exploratory, missingness retained",
                  "E06B":"prespecified HRS demographic and strict-code consistency; UCI reduced/expanded retrospective sensitivity; strict HRS train/cal/test restricted according to existing flag",
                  "policy":"Natural distribution, exact E01 preprocessing states, original ordered inner grids and first tie, calibration and thresholds on C only, all development frozen before test performance.",
                  "contrast":"Secondary retuned versus frozen E02 primary, paired on identical test rows; strict HRS compares restricted-retuned versus original full-development model on strict test subset; no claim of causality or independent validation.",
                  "local":"WITHHELD"}
        f=private/"E06_Run_Identity.json"
        if f.exists():req(e2.read(f)==identity,"Resume identity changed")
        else:e2.write(f,identity)
        e2.write(share/"00_E06_Protocol.json",identity)
        if (private/"E06_Development_Frozen.json").exists():verify(e2,private)
        data={t:e1.load_cohort(files[t+"_candidate.csv.gz"],t) for t in e1.TASK_SPLITS}
        overlap=cohort_overlap(e1,data,files);e2.atomic_table(share/"09_NHANES_Cohort_Overlap.csv",overlap)
        trials,selected,audit=develop(e1,e2,proto,files,states,data,private,args.jobs)
        frozen=freeze(e2,private,audit)
        e2.atomic_table(share/"01_Preprocessing_Audit.csv",audit)
        e2.atomic_table(share/"02_Inner_Validation.csv",[{**q,"parameters":json.dumps(q["parameters"],sort_keys=True)} for q in trials])
        e2.atomic_table(share/"03_Selected_Configurations.csv",[{k:(json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v) for k,v in q.items() if k not in ("preprocess_state","model_sha256")} for q in selected])
        summary.update(status="E06_DEVELOPMENT_FROZEN",locked_files_verified=n,inner_fits=len(trials),final_models=len(selected),preprocessing_contexts=len(audit),
                       development_sha256=frozen,E02_freeze=e4.E02_FREEZE,script_sha256=identity["script_sha256"],test_scores_generated=False)
        e2.write(summary_path,summary)
        if not args.develop_only:
            summary.update(score(e1,e2,e5,e5b,proto,files,data,reference,private,selected,share))
            req(e2.verify_frozen(base)==e4.E02_FREEZE,"E02 freeze altered")
            summary.update(status="E06_COMPLETED",test_scores_generated=True);e2.write(summary_path,summary)
    except Exception as exc:
        print("[BLOCKED]",type(exc).__name__,str(exc),flush=True)
        if not summary_path.exists() or json.loads(summary_path.read_text(encoding="utf-8-sig")).get("status")!="E06_COMPLETED":
            summary.update(status="E06_BLOCKED",error_type=type(exc).__name__,error=str(exc))
            summary_path.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
        else:summary=json.loads(summary_path.read_text(encoding="utf-8-sig"))
    print(f"[{summary['status']}] {out}\nUpload ONLY Share_Reports after review.",flush=True)
    return int(summary["status"]=="E06_BLOCKED")
if __name__=="__main__":raise SystemExit(main())
