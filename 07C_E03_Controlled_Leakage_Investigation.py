#!/usr/bin/env python3
"""E03: deliberate INVALID leakage arms on disposable copies.
Compares raw AUROC/AP with E02 on identical test records and fixed E02
hyperparameters. No contaminated classifier is valid for clinical use.
No changes to the locked data, E01 or E02 files. No local cohort.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, importlib.util, json, os, sys, time
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT=Path(r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template")
LOCK="7d71afd0aed85ab9687c7cbc578cf574200a557688ccc7e9161fbb176137bccb"
E02_SHA="cb5785b65486a43b709f4d7df2c5ffa4dd4055f56942f9f8b651ca95e1aaeee5"
E02_FREEZE="4a732e36735757a8306eaef288cb22c1db3cfdb9cdbababfd1f7a663bbb1d81f"
SEED=20261229
BOOT=2000
ALGS=["logistic","random_forest","gradient_boosting"]
COMMON=["global_preprocessing","test_record_exposure","noisy_outcome_proxy","exact_outcome_copy"]
HRS_ONLY=["prior_test_participant_exposure","future_training_exposure"]
DESCRIPTIONS={
 "global_preprocessing":"Fit imputation, scaling and category vocabulary to F+C+T; train classifier only on original F; T labels not used for preprocessing.",
 "test_record_exposure":"Expose exact test records from 20% of test groups in training; replace equal counts by class in F; same F size and class counts.",
 "noisy_outcome_proxy":"Add synthetic copy of true outcome independently flipped with probability 0.10 in F and T; invalid future/outcome-informed feature.",
 "exact_outcome_copy":"Add exact true outcome to F and T as an explicit positive control; tautological, not a clinically available variable.",
 "prior_test_participant_exposure":"HRS only: substitute earlier purged records from test participants; no shared row IDs, no post-cutoff labels, matched F size and class counts.",
 "future_training_exposure":"HRS only: substitute purged later records belonging to original fitting participants, with outcome month at or after first test index month; no test/calibration participant exposure; matched F size and class counts."
}

def req(x,msg):
    if not bool(x):raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def write(p,d):
    p=Path(p);tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8");os.replace(tmp,p)
def table(p,rows):
    p=Path(p);tmp=p.with_name(p.name+".tmp");pd.DataFrame(rows).to_csv(tmp,index=False);os.replace(tmp,p)
def stamp():return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
def rng_for(*a):
    key="|".join(map(str,(SEED,*a)))
    return np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16],16))
def load_e02():
    p=Path(__file__).resolve().parent/"07B_E02_Conventional_Baseline_Evaluation.py"
    req(p.is_file() and sha(p)==E02_SHA,"Approved E02 code absent or changed.")
    s=importlib.util.spec_from_file_location("approved_e02",p)
    m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m
def find_baseline(results,explicit):
    folders=[Path(explicit).resolve()] if explicit else sorted(results.glob("07B_E02_Baselines_*"))
    selected=[]
    for d in folders:
        p=d/"Share_Reports/06_E02_Summary.json"
        if p.is_file():
            s=read(p)
            if s.get("status")=="E02_COMPLETED" and s.get("lock_sha256")==LOCK and s.get("development_manifest_sha256")==E02_FREEZE and s.get("E02_script_sha256")==E02_SHA:
                selected.append(d)
    req(len(selected)==1,"Specify exact approved E02 folder with --e02-run")
    return selected[0]
def load_reference(e2,base):
    private=base/"PRIVATE_DO_NOT_UPLOAD"
    req(e2.verify_frozen(private)==E02_FREEZE,"E02 frozen manifest differs from reviewed fingerprint")
    info=read(private/"E02_Prediction_Integrity.json")
    f=private/info["file"];req(info["development_manifest_sha256"]==E02_FREEZE and sha(f)==info["sha256"],"E02 prediction integrity failure")
    p=pd.read_csv(f,dtype={"row_id":str,"group_id":str})
    req(len(p)==info["rows"]==74088,"Reference prediction count differs")
    req(not p.duplicated(["task","split","algorithm","row_id"]).any(),"Repeated reference prediction")
    return private,p,pd.read_csv(base/"Share_Reports/03_Test_Performance.csv")

def matching_swap(fit,pool,rng,cap=1.0):
    """Swap, not augment: strictly preserve F size and exactly preserve class counts."""
    req(fit.index.is_unique and pool.index.is_unique and not set(fit.index)&set(pool.index),"Swap pool overlaps F")
    selected=[];removed=[]
    for y in (0,1):
        a=fit.index[fit.y.eq(y)].to_numpy()
        b=pool.index[pool.y.eq(y)].to_numpy()
        n=min(len(b),int(np.floor(len(a)*cap)))
        if n:
            selected.extend(rng.choice(b,size=n,replace=False).tolist())
            removed.extend(rng.choice(a,size=n,replace=False).tolist())
    req(bool(selected),"No feasible exposure in specified challenge")
    replacement=dict(zip(removed,selected))
    result=pd.concat([fit.drop(index=removed),pool.loc[selected]],axis=0).loc[[replacement.get(i,i) for i in fit.index]]
    req(result.index.is_unique and len(result)==len(fit) and int(result.y.sum())==int(fit.y.sum()),"Swap changed sample size or label distribution")
    return result,len(selected),len(removed)

def create_arm(arm,task,split,d,roles,cols,cat):
    f=d.loc[roles.eq("fit")].copy();c=d.loc[roles.eq("cal")].copy();t=d.loc[roles.eq("test")].copy()
    train=f.copy();encoding=f.copy();test=t.copy()
    columns=list(cols);categorical=list(cat)
    extra={"training_substituted_rows":0,"training_removed_rows":0,"synthetic_proxy_flip_F":None,"synthetic_proxy_flip_T":None}
    rng=rng_for(task,split,arm)
    if arm=="global_preprocessing":
        encoding=pd.concat([f,c,t]).copy()
        req(encoding.index.is_unique,"Global encoding input contains duplicate rows")
    elif arm=="test_record_exposure":
        groups=np.array(sorted(t.group_id.unique()))
        count=max(1,int(np.ceil(.2*len(groups))))
        selected=set(rng.choice(groups,size=count,replace=False))
        pool=t[t.group_id.isin(selected)]
        train,n,k=matching_swap(f,pool,rng)
        encoding=train
        extra.update(training_substituted_rows=n,training_removed_rows=k)
    elif arm in ("noisy_outcome_proxy","exact_outcome_copy"):
        name="__SYNTHETIC_INVALID_OUTCOME_PROXY__"
        rate=.10 if arm=="noisy_outcome_proxy" else 0.
        for x,key in [(train,"F"),(test,"T")]:
            flips=rng.random(len(x))<rate
            x[name]=np.logical_xor(x.y.to_numpy(dtype=int),flips).astype(int)
            extra["synthetic_proxy_flip_"+key]=float(flips.mean())
        columns.append(name);categorical.append(name);encoding=train
    elif arm=="prior_test_participant_exposure":
        req(task=="HRS","HRS-specific arm on incorrect dataset")
        purged=d.loc[roles.eq("purged")]
        pool=purged[purged.group_id.isin(set(t.group_id))&purged.label_month_proxy.le(2016*12+11)]
        train,n,k=matching_swap(f,pool,rng,cap=.20)
        req(not set(train.index)&set(t.index) and train.label_month_proxy.le(2016*12+11).all(),"Group-only arm also leaked chronology or row IDs")
        encoding=train;extra.update(training_substituted_rows=n,training_removed_rows=k)
    elif arm=="future_training_exposure":
        req(task=="HRS","HRS-specific arm on incorrect dataset")
        purged=d.loc[roles.eq("purged")]
        pool=purged[purged.group_id.isin(set(f.group_id))&purged.label_month_proxy.ge(t.index_month.min())]
        train,n,k=matching_swap(f,pool,rng,cap=.20)
        req(not set(train.group_id)&(set(t.group_id)|set(c.group_id)),"Temporal-only arm includes test/cal groups")
        encoding=train;extra.update(training_substituted_rows=n,training_removed_rows=k)
    else:raise ValueError("Unknown attack arm")
    req(len(train)==len(f) and int(train.y.sum())==int(f.y.sum()),"Challenge changed training size/prevalence")
    req(test.index.equals(t.index) and test.y.equals(t.y),"Challenge altered test membership or labels")
    exact=len(set(train.index)&set(t.index))
    shared=len(set(train.group_id)&set(t.group_id))
    enc_test=len(set(encoding.index)&set(t.index))
    enc_cal=len(set(encoding.index)&set(c.index))
    future=int(train.label_month_proxy.ge(t.index_month.min()).sum()) if task=="HRS" else None
    if arm=="global_preprocessing":req(enc_test==len(t) and enc_cal==len(c) and exact==0,"Global fit sentinel failed")
    if arm=="test_record_exposure":req(exact>0 and shared>0,"No exact record exposure")
    if arm=="prior_test_participant_exposure":req(shared>0 and exact==0 and future==0,"Group-only exposure not realized")
    if arm=="future_training_exposure":req(future>0 and exact==0 and shared==0,"Future-only exposure not realized")
    if arm in ("noisy_outcome_proxy","exact_outcome_copy"):req(exact==0 and shared==0,"Proxy control altered split")
    evidence={"task":task,"split":split,"arm":arm,"train_rows":len(train),"train_positive":int(train.y.sum()),
              "test_rows":len(t),"test_positive":int(t.y.sum()),"classifier_fit_test_rows":exact,
              "classifier_fit_test_groups":shared,"encoder_fit_test_rows":enc_test,"encoder_fit_cal_rows":enc_cal,
              "future_outcome_rows_HRS":future,**extra}
    return train,encoding,test,columns,categorical,evidence

def reference_model(e1,e2,refs,report,base_priv,d,roles,task,split,proto):
    f=d.loc[roles.eq("fit")];t=d.loc[roles.eq("test")]
    panel=proto["primary_panels"][task];cols=proto["feature_panels"][task][panel];cat=proto["categorical_features"][task]
    selected={};clean={}
    for alg in ALGS:
        stem=e2.artifact_name(task,split,alg)
        rec=read(base_priv/"models"/(stem+".json"))
        req(rec["panel"]==panel and rec["parameters"]==proto["classifiers"][alg][rec["selected_index"]],"Reference configuration altered")
        enc=e1.TrainingOnlyPreprocessor(cols,cat,f.index);enc.state=rec["preprocess_state"]
        req(enc.state_hash()==rec["preprocess_sha256"],"Reference preprocessor altered")
        modelpath=base_priv/"models"/(stem+".joblib")
        req(sha(modelpath)==rec["model_sha256"],"Reference model altered")
        X,_=enc.transform(t.loc[:,cols],scaled=alg=="logistic")
        prediction=e2.prob(joblib.load(modelpath),X)
        p=refs[(refs.task==task)&(refs.split==split)&(refs.algorithm==alg)].set_index("row_id")
        req(set(p.index)==set(t.index) and p.index.is_unique,"Reference test IDs mismatch")
        p=p.loc[t.index]
        req(np.array_equal(p.y.to_numpy(),t.y.to_numpy()) and np.array_equal(p.group_id.to_numpy(),t.group_id.to_numpy()),"Reference test group/label mismatch")
        raw=p.raw_probability.to_numpy()
        req(np.allclose(prediction,raw,rtol=1e-8,atol=1e-10),"Frozen reference predictions not reproducible")
        row=report[(report.task==task)&(report.split==split)&(report.algorithm==alg)&(report.threshold_kind=="fixed_0.5")]
        req(len(row)==1 and np.isclose(roc_auc_score(t.y,raw),float(row.raw_AUROC.iloc[0])) and np.isclose(average_precision_score(t.y,raw),float(row.raw_AP.iloc[0])),"E02 report disagrees with fixed predictions")
        clean[alg]=raw;selected[alg]=rec["parameters"]
    return clean,selected

def challenge(e1,e2,train,encoding,test,cols,cat,alg,params,jobs):
    # Intentionally bind the disposable encoder to its specified (possibly invalid) fit population.
    enc=e1.TrainingOnlyPreprocessor(cols,cat,encoding.index).fit(encoding.loc[:,cols])
    X,names=enc.transform(train.loc[:,cols],scaled=alg=="logistic")
    T,names2=enc.transform(test.loc[:,cols],scaled=alg=="logistic")
    req(names==names2,"Challenge feature dimension mismatch")
    model=e2.fit_model(alg,params,X,train.y.to_numpy(dtype=int),jobs)
    return e2.prob(model,T)
def checkpoint(private,stem,identity,test,compute):
    meta=private/(stem+".json");f=private/(stem+".csv.gz")
    if meta.exists():
        old=read(meta)
        req(old["identity"]==identity and sha(f)==old["prediction_sha256"],"E03 checkpoint differs")
        d=pd.read_csv(f,dtype={"row_id":str})
        req(d.row_id.is_unique and d.row_id.tolist()==list(test.index),"Checkpoint test order mismatch")
        p=d.probability.to_numpy()
    else:
        start=time.perf_counter();p=compute()
        tmp=private/(stem+".tmp")
        pd.DataFrame({"row_id":test.index,"probability":p}).to_csv(tmp,index=False,compression="gzip")
        os.replace(tmp,f)
        write(meta,{"identity":identity,"prediction_sha256":sha(f),"seconds":time.perf_counter()-start})
        # Use the persisted representation consistently in new and resumed runs.
        p=pd.read_csv(f).probability.to_numpy()
    req(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"Invalid challenge scores")
    return p
def paired(e2,y,groups,reference,variants,task,split):
    _,g=np.unique(groups,return_inverse=True);G=int(g.max()+1)
    rc={a:e2.rank_cache(p) for a,p in reference.items()}
    vc={k:e2.rank_cache(p) for k,p in variants.items()}
    vals={k:[[],[]] for k in variants}
    rng=np.random.default_rng(SEED)
    for _ in range(BOOT):
        w=np.bincount(rng.integers(0,G,size=G),minlength=G)[g].astype(float)
        if np.dot(w,y)==0 or np.dot(w,1-y)==0:
            for v in vals.values():v[0].append(np.nan);v[1].append(np.nan)
            continue
        r={a:e2.discrimination(y,p,w,rc[a]) for a,p in reference.items()}
        for key,p in variants.items():
            a,arm=key
            delta=np.array(e2.discrimination(y,p,w,vc[key]))-np.array(r[a])
            for j in range(2):vals[key][j].append(delta[j])
    rows=[]
    for (alg,arm),v in vals.items():
        for metric,x in zip(("raw_AUROC","raw_AP"),v):
            lo,hi,n=e2.ci(x)
            p=variants[(alg,arm)];base=reference[alg]
            metric_fn=roc_auc_score if metric=="raw_AUROC" else average_precision_score
            delta=float(metric_fn(y,p)-metric_fn(y,base))
            rows.append({"task":task,"split":split,"algorithm":alg,"arm":arm,"metric":metric,"delta_vs_clean":delta,
                        "lower_95":lo,"upper_95":hi,"valid_replicates":n,"requested_replicates":BOOT})
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",default=str(PROJECT/"Results"));ap.add_argument("--e02-run");ap.add_argument("--lock-run");ap.add_argument("--resume")
    ap.add_argument("--jobs",type=int,default=-1)
    args=ap.parse_args();results=Path(args.results).resolve();req(results.is_dir(),"Results folder missing")
    out=Path(args.resume).resolve() if args.resume else results/("07C_E03_Leakage_"+stamp())
    share=out/"Share_Reports";private=out/"PRIVATE_DO_NOT_UPLOAD"
    if args.resume:req(share.is_dir() and private.is_dir(),"Invalid resume path")
    else:share.mkdir(parents=True);private.mkdir()
    status="E03_BLOCKED"
    try:
        sp=share/"05_E03_Summary.json"
        if sp.exists():req(read(sp).get("status")!="E03_COMPLETED","Already completed")
        e2=load_e02();e1=e2.get_e01()
        lock=e1.find_lock(results,args.lock_run,LOCK)
        files,proto,env,n=e1.verify_lock(lock,LOCK,[])
        req(n==71,"Locked file count changed")
        base=find_baseline(results,args.e02_run)
        bpriv,refs,e02report=load_reference(e2,base)
        run={"protocol_version":"E03-v1","phase06B_lock":LOCK,"E02_freeze":E02_FREEZE,
             "script_sha256":sha(Path(__file__)),"E02_script_sha256":E02_SHA,"environment":env,"jobs":args.jobs,
             "seed":SEED,"arms":DESCRIPTIONS,"models":ALGS,"expected_invalid_fits":90,
             "comparisons":"same frozen test rows, raw metrics; fixed E02-selected hyperparameters; no calibration, balancing or test-tuning",
             "timing":"Detailed E03 arms finalized after E02 results, before E03 execution; staged descriptive controlled challenges, not pre-E02 confirmatory tests.",
             "warning":"Deliberately invalid predictions. Findings show sensitivity to the specified contamination, not evidence of real-world leakage or clinical performance."}
        rp=private/"E03_run_identity.json"
        if rp.exists():req(read(rp)==run,"Resume identity changed")
        else:write(rp,run)
        write(share/"01_E03_Challenge_Protocol.json",run)
        evidence=[];perf=[];intervals=[];nclean=0
        for task,splits in e1.TASK_SPLITS.items():
            d=e1.load_cohort(files[task+"_candidate.csv.gz"],task)
            panel=proto["primary_panels"][task];cols=proto["feature_panels"][task][panel];cat=proto["categorical_features"][task]
            for split in splits:
                roles=e1.read_roles(files[f"{task}__{split}.csv.gz"],d,["fit","cal","test"])
                T=d.loc[roles.eq("test")];y=T.y.to_numpy(dtype=int)
                clean,configs=reference_model(e1,e2,refs,e02report,bpriv,d,roles,task,split,proto);nclean+=len(clean)
                variants={}
                for arm in COMMON+(HRS_ONLY if task=="HRS" else []):
                    train,encoding,test,columns,categorical,ev=create_arm(arm,task,split,d,roles,cols,cat)
                    evidence.append(ev)
                    for alg in ALGS:
                        stem=f"{task}__{split}__{arm}__{alg}"
                        ident={"task":task,"split":split,"arm":arm,"algorithm":alg,"params":configs[alg],
                               "training_ids_sha256":e1.stable_digest(sorted(train.index)),
                               "encoder_ids_sha256":e1.stable_digest(sorted(encoding.index)),
                               "test_ids_sha256":e1.stable_digest(list(test.index))}
                        p=checkpoint(private,stem,ident,test,lambda:challenge(e1,e2,train,encoding,test,columns,categorical,alg,configs[alg],args.jobs))
                        variants[(alg,arm)]=p
                        a0=roc_auc_score(y,clean[alg]);a1=roc_auc_score(y,p)
                        p0=average_precision_score(y,clean[alg]);p1=average_precision_score(y,p)
                        perf.append({"task":task,"split":split,"arm":arm,"algorithm":alg,"test_rows":len(y),"test_positive":int(y.sum()),
                                     "clean_AUROC":a0,"invalid_AUROC":a1,"delta_AUROC":a1-a0,
                                     "clean_AP":p0,"invalid_AP":p1,"delta_AP":p1-p0,
                                     "classification":"INVALID_CHALLENGE_ONLY"})
                        print(f"[E03] {task}/{split}/{arm}/{alg} complete",flush=True)
                intervals.extend(paired(e2,y,T.group_id.to_numpy(),clean,variants,task,split))
        req(len(perf)==90 and len(evidence)==30 and len(intervals)==180 and nclean==21,"Incomplete E03 experiment registry")
        req(e2.verify_frozen(bpriv)==E02_FREEZE,"E02 artifact changed during E03")
        _,_,_,rechecked=e1.verify_lock(lock,LOCK,[])
        req(rechecked==71,"Lock re-verification failed")
        table(share/"02_Realized_Contamination.csv",evidence)
        table(share/"03_Matched_Performance.csv",perf)
        table(share/"04_Paired_Delta_Intervals.csv",intervals)
        status="E03_COMPLETED"
        write(sp,{"status":status,"lock_sha256":LOCK,"E02_freeze":E02_FREEZE,"E03_script_sha256":run["script_sha256"],
                  "clean_reference_reproductions":nclean,"dirty_challenge_models":len(perf),"challenge_contexts":len(evidence),
                  "paired_intervals":len(intervals),"bootstrap_replicates_per_split":BOOT,
                  "locked_files_reverified":rechecked,"local":"WITHHELD","all_challenge_models_invalid":True})
    except Exception as exc:
        print("[BLOCKED]",type(exc).__name__,str(exc),flush=True)
        if not sp.exists() or read(sp).get("status")!="E03_COMPLETED":
            write(sp,{"status":status,"error_type":type(exc).__name__,"note":"Inspect console; use only completed E03 reports."})
    print(f"[{status}] {out}\nUpload ONLY Share_Reports; invalid models never used as clinical results.")
    return int(status!="E03_COMPLETED")
if __name__=="__main__":raise SystemExit(main())
