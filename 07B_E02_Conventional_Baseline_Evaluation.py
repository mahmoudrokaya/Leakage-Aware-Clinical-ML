#!/usr/bin/env python3
"""E02 locked natural-distribution baselines. Run next to approved 07A E01 script.
All development completes and is hashed before fixed-test prediction.
Resume interrupted runs using --resume <run folder>. Never upload private files.
No resampling, no local clinical cohort, no test-based model selection.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, importlib.util, json, os, sys, time, warnings
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit, logit
from scipy.optimize import brentq, minimize
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.exceptions import ConvergenceWarning

PROJECT=Path(r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template")
LOCK="7d71afd0aed85ab9687c7cbc578cf574200a557688ccc7e9161fbb176137bccb"
E01_SHA="d3b9af7a19d771800613c6454f95986eeebb81be419b200259b5b612e3267ae2"
ALGS=["dummy","logistic","random_forest","gradient_boosting"]
NBOOT=2000
SEED=20261229
EPS=1e-6

def req(ok,msg):
    if not bool(ok): raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def write(p,x):
    p=Path(p);tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,p)
def atomic_table(p,rows):
    p=Path(p);tmp=p.with_name(p.name+".tmp")
    pd.DataFrame(rows).to_csv(tmp,index=False);os.replace(tmp,p)
def now():return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
def finite(x):return float(x) if np.isfinite(x) else None
def get_e01():
    p=Path(__file__).resolve().parent/"07A_E01_Verify_Leakage_Safe_Protocol.py"
    req(p.is_file() and sha(p)==E01_SHA,"Approved E01 script missing or changed")
    spec=importlib.util.spec_from_file_location("approved_e01",p)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m
def find_e01(results,explicit):
    if explicit: folders=[Path(explicit).resolve()]
    else: folders=sorted(results.glob("07A_E01_Protocol_Verification_*"))
    valid=[]
    for folder in folders:
        f=folder/"Share_Reports/05_E01_Summary.json"
        if not f.is_file():continue
        s=read(f)
        if s.get("status")=="E01_PASSED" and s.get("locked_manifest_sha256")==LOCK and s.get("E01_script_sha256")==E01_SHA:
            valid.append(folder)
    req(len(valid)==1,"Specify exact successful E01 folder with --e01-run")
    r=valid[0];s=read(r/"Share_Reports/05_E01_Summary.json")
    req(s["verified_locked_files"]==71 and s["structural_registry_rows"]==91 and s["panel_learning_contexts"]==104 and s["control_contexts"]==104 and s["no_classifier_training"],"Unapproved E01 result")
    states=read(r/"PRIVATE_DO_NOT_UPLOAD/E01_Training_State_Hashes.json")
    req(len(states)==104,"E01 private state registry missing contexts")
    lookup={(x["task"],x["split"],x["learning_scope"],x["panel"]):x for x in states}
    req(len(lookup)==104,"Duplicate E01 state keys")
    return r,lookup

def build_model(alg,config,jobs):
    pars=dict(config)
    if alg=="dummy":return DummyClassifier(**pars)
    if alg=="logistic":return LogisticRegression(**pars)
    if alg=="random_forest":return RandomForestClassifier(**pars,n_jobs=jobs)
    if alg=="gradient_boosting":return GradientBoostingClassifier(**pars)
    raise ValueError("Unexpected algorithm")
def fit_model(alg,config,X,y,jobs):
    model=build_model(alg,config,jobs)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model.fit(X,y)
    req(not any(issubclass(z.category,ConvergenceWarning) for z in w),f"Nonconvergence in {alg}; no unregistered retry")
    req(list(model.classes_)==[0,1],"Model classes mismatch")
    return model
def prob(model,X):
    p=model.predict_proba(X)[:,1].astype(float)
    req(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"Invalid probability")
    return p
def clipped_logits(p):return logit(np.clip(p,EPS,1-EPS))
def sigmoid_fit(y,p):
    if min(int(y.sum()),int(len(y)-y.sum()))<30:
        return {"kind":"identity","reason":"insufficient calibration class support"}
    z=clipped_logits(p)
    if np.ptp(z)==0:
        return {"kind":"sigmoid_constant","intercept":float(logit(y.mean())),"slope":0.0}
    model=LogisticRegression(penalty=None,solver="lbfgs",max_iter=2000,tol=1e-10)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always");model.fit(z.reshape(-1,1),y)
    req(not any(issubclass(x.category,ConvergenceWarning) for x in w),"Calibration nonconvergence")
    c={"kind":"sigmoid","intercept":float(model.intercept_[0]),"slope":float(model.coef_[0,0])}
    req(np.isfinite([c["intercept"],c["slope"]]).all(),"Invalid calibration fit")
    return c
def calibrate(p,c):
    return p.copy() if c["kind"]=="identity" else expit(c["intercept"]+c["slope"]*clipped_logits(p))
def youden(y,p):
    # Exact integer numerator for J; highest threshold when tied.
    vals=np.unique(np.r_[0.0,p,1.0])
    order=np.argsort(p); q=p[order]; labels=y[order]
    cum=np.r_[0,np.cumsum(labels,dtype=np.int64)]
    i=np.searchsorted(q,vals,side="left")
    pos=int(y.sum());neg=len(y)-pos
    tp=pos-cum[i];fp=neg-(i-cum[i])
    num=tp*neg-fp*pos
    return float(vals[num==num.max()].max())

def prep_fit(m,states,task,split,scope,panel,columns,cat,tr,other):
    enc=m.TrainingOnlyPreprocessor(columns,cat,tr.index).fit(tr.loc[:,columns])
    reference=states[(task,split,scope,panel)]
    req(reference["training_id_sha256"]==m.stable_digest(sorted(tr.index)) and reference["transform_state_sha256"]==enc.state_hash(),
        f"E01 state mismatch: {task}/{split}/{scope}")
    x0,n=enc.transform(tr.loc[:,columns]); x1,n1=enc.transform(tr.loc[:,columns],scaled=True)
    a,b=enc.transform(other.loc[:,columns]); c,d=enc.transform(other.loc[:,columns],scaled=True)
    req(n==n1==b==d,"Preprocessing dimension mismatch")
    return enc,x0,x1,a,c
def matrices(m,states,task,split,panel,cols,cat,d,r,files):
    fit=d.loc[r.eq("fit")];cal=d.loc[r.eq("cal")]
    inner=[]
    for j in range(1,4):
        roles=m.read_roles(files[f"{task}__{split}_inner{j}.csv.gz"],fit,["inner_train","inner_valid"])
        tr=fit.loc[roles.eq("inner_train")];va=fit.loc[roles.eq("inner_valid")]
        _,a,b,c,e=prep_fit(m,states,task,split,f"inner_{j}",panel,cols,cat,tr,va)
        inner.append((a,b,c,e,tr.y.to_numpy(dtype=int),va.y.to_numpy(dtype=int)))
    enc,a,b,c,e=prep_fit(m,states,task,split,"outer_fit",panel,cols,cat,fit,cal)
    return inner,(enc,a,b,c,e,fit.y.to_numpy(dtype=int),cal.y.to_numpy(dtype=int))
def artifact_name(task,split,alg):return f"{task}__{split}__{alg}"

def development(m,proto,files,states,data,private,jobs):
    trial_dir=private/"trials";models=private/"models"
    trial_dir.mkdir(exist_ok=True);models.mkdir(exist_ok=True)
    trials=[]; dev=[]
    for task,splits in m.TASK_SPLITS.items():
        d=data[task];panel=proto["primary_panels"][task];cols=proto["feature_panels"][task][panel];cat=proto["categorical_features"][task]
        for split in splits:
            r=m.read_roles(files[f"{task}__{split}.csv.gz"],d,["fit","cal","test"])
            cached=None
            for alg in ALGS:
                stem=artifact_name(task,split,alg);meta=models/(stem+".json");modelpath=models/(stem+".joblib")
                all_trials=[]
                for idx,config in enumerate(proto["classifiers"][alg]):
                    for fold in range(1,4):
                        f=trial_dir/f"{stem}__c{idx:02d}__f{fold}.json"
                        identity={"task":task,"split":split,"algorithm":alg,"config_index":idx,"fold":fold,"parameters":config}
                        if f.exists():
                            t=read(f);req(all(t[k]==v for k,v in identity.items()) and np.isfinite(t["validation_AP"]),"Invalid trial checkpoint")
                        else:
                            if cached is None:cached=matrices(m,states,task,split,panel,cols,cat,d,r,files)
                            a,b,c,e,y,vy=cached[0][fold-1]
                            t0=time.perf_counter()
                            model=fit_model(alg,config,b if alg=="logistic" else a,y,jobs)
                            p=prob(model,e if alg=="logistic" else c)
                            t={**identity,"validation_AP":float(average_precision_score(vy,p)),
                               "validation_AUROC":float(roc_auc_score(vy,p)),"seconds":time.perf_counter()-t0}
                            write(f,t)
                            print(f"[INNER] {task}/{split}/{alg} config {idx+1} fold {fold}: complete",flush=True)
                        all_trials.append(t)
                trials.extend(all_trials)
                means=[float(np.mean([q["validation_AP"] for q in all_trials if q["config_index"]==idx])) for idx in range(len(proto["classifiers"][alg]))]
                best=max(range(len(means)),key=lambda j:means[j])
                selected=proto["classifiers"][alg][best]
                if meta.exists():
                    rec=read(meta)
                    req(rec["selected_index"]==best and rec["parameters"]==selected and rec["model_sha256"]==sha(modelpath),"Final model checkpoint mismatch")
                else:
                    if cached is None:cached=matrices(m,states,task,split,panel,cols,cat,d,r,files)
                    enc,a,b,c,e,y,cy=cached[1];t0=time.perf_counter()
                    model=fit_model(alg,selected,b if alg=="logistic" else a,y,jobs)
                    raw=prob(model,e if alg=="logistic" else c)
                    cal=sigmoid_fit(cy,raw); cp=calibrate(raw,cal);thr=youden(cy,cp)
                    temp=modelpath.with_suffix(".tmp");joblib.dump(model,temp,compress=3);os.replace(temp,modelpath)
                    rec={"task":task,"split":split,"algorithm":alg,"panel":panel,"selected_index":best,
                         "parameters":selected,"mean_inner_AP":means[best],"calibrator":cal,"youden_threshold":thr,
                         "fit_seconds":time.perf_counter()-t0,"preprocess_state":enc.state,
                         "preprocess_sha256":enc.state_hash(),"model_sha256":sha(modelpath)}
                    write(meta,rec)
                    print(f"[DEVELOPED] {task}/{split}/{alg}",flush=True)
                req(rec["preprocess_sha256"]==states[(task,split,"outer_fit",panel)]["transform_state_sha256"],"Model preprocessing state changed")
                dev.append(rec)
    req(len(dev)==28 and len(trials)==399,"Unexpected complete development budget")
    return trials,dev

def freeze(private,dev):
    files=[p for folder in ("trials","models") for p in (private/folder).glob("*") if p.suffix in (".json",".joblib")]
    req(len(files)==399+56,"Unexpected development checkpoint count")
    bundle={p.relative_to(private).as_posix():sha(p) for p in sorted(files)}
    f=private/"development_frozen.json"
    if f.exists():req(read(f)==bundle,"Frozen development files have changed")
    else:write(f,bundle)
    return sha(f)
def verify_frozen(private):
    f=private/"development_frozen.json";manifest=read(f)
    for name,digest in manifest.items():
        req(sha(private/name)==digest,"Frozen artifact modified")
    return sha(f)

def rank_cache(p):
    _,inverse=np.unique(p,return_inverse=True)
    return inverse,int(inverse.max()+1)
def discrimination(y,p,w,cache):
    ix,k=cache
    pos=np.bincount(ix,weights=w*y,minlength=k)
    neg=np.bincount(ix,weights=w*(1-y),minlength=k)
    P=pos.sum();N=neg.sum()
    if P==0 or N==0:return np.nan,np.nan
    auc=np.sum(pos*(np.cumsum(neg)-0.5*neg))/(P*N)
    cp=np.cumsum(pos[::-1]);ct=np.cumsum((pos+neg)[::-1])
    precision=np.divide(cp,ct,out=np.zeros_like(cp),where=ct>0)
    ap=np.sum(pos[::-1]*precision)/P
    return float(auc),float(ap)
def ratio(a,b):return a/b if b>0 else np.nan
def classification(y,p,w,threshold):
    pred=p>=threshold;tp=float(w[(y==1)&pred].sum());tn=float(w[(y==0)&~pred].sum())
    fp=float(w[(y==0)&pred].sum());fn=float(w[(y==1)&~pred].sum())
    sens=ratio(tp,tp+fn);spec=ratio(tn,tn+fp)
    return {"accuracy":ratio(tp+tn,tp+tn+fp+fn),"balanced_accuracy":(sens+spec)/2,"sensitivity":sens,"specificity":spec,
            "precision":ratio(tp,tp+fp),"f1":ratio(2*tp,2*tp+fp+fn),"tp":tp,"tn":tn,"fp":fp,"fn":fn}
def calibration_diag(y,p):
    z=clipped_logits(p);P=int(y.sum())
    if P in (0,len(y)):return None,None
    citl=float(brentq(lambda a:float(expit(z+a).sum()-P),-100,100))
    if np.ptp(z)==0:return citl,None
    z0=z[y==0];z1=z[y==1]
    if z0.max()<=z1.min() or z1.max()<=z0.min():return citl,None
    # Stable unpenalized logistic calibration fit, with standardization for optimizer.
    mu=float(z.mean());sd=float(z.std());zz=(z-mu)/sd
    def obj(v):
        u=v[0]+v[1]*zz
        return float((np.logaddexp(0,u)-y*u).sum())
    def grad(v):
        a=expit(v[0]+v[1]*zz)-y
        return np.array([a.sum(),np.dot(a,zz)])
    r=minimize(obj,[float(logit(y.mean())),0.0],jac=grad,method="BFGS",options={"gtol":1e-6,"maxiter":1000})
    if not np.isfinite(r.x).all() or (not r.success and np.linalg.norm(grad(r.x))>1e-4):return citl,None
    return citl,float(r.x[1]/sd)
def metrics(y,raw,p,w,threshold,caches):
    u,v=discrimination(y,raw,w,caches[0]);a,b=discrimination(y,p,w,caches[1])
    return {"raw_AUROC":u,"raw_AP":v,"calibrated_AUROC":a,"calibrated_AP":b,
            "raw_Brier":float(np.dot(w,(raw-y)**2)/w.sum()),"calibrated_Brier":float(np.dot(w,(p-y)**2)/w.sum()),
            **classification(y,p,w,threshold)}
BOOT_METRICS=["raw_AUROC","raw_AP","calibrated_AUROC","calibrated_AP","raw_Brier","calibrated_Brier",
              "accuracy","balanced_accuracy","sensitivity","specificity","precision","f1"]
def ci(values):
    a=np.asarray(values,dtype=float);v=a[np.isfinite(a)]
    if len(v)<.9*NBOOT:return None,None,int(len(v))
    lo,hi=np.percentile(v,[2.5,97.5]);return float(lo),float(hi),int(len(v))

def test_evaluate(m,proto,files,data,dev,private,share):
    # No model fitting, calibrator fitting or threshold selection in this stage.
    verified=verify_frozen(private)
    report=[];intervals=[];contrasts=[];predictions=[]
    for task,splits in m.TASK_SPLITS.items():
        d=data[task]
        for split in splits:
            r=m.read_roles(files[f"{task}__{split}.csv.gz"],d,["fit","cal","test"])
            t=d.loc[r.eq("test")];fit=d.loc[r.eq("fit")]
            y=t.y.to_numpy(dtype=int); n=len(t); w=np.ones(n)
            pmap={};cmap={};thmap={}
            for alg in ALGS:
                rec=next(x for x in dev if x["task"]==task and x["split"]==split and x["algorithm"]==alg)
                panel=rec["panel"];cols=proto["feature_panels"][task][panel];cat=proto["categorical_features"][task]
                enc=m.TrainingOnlyPreprocessor(cols,cat,fit.index)
                enc.state=rec["preprocess_state"]
                req(enc.state_hash()==rec["preprocess_sha256"],"Frozen encoder state mismatch")
                X,_=enc.transform(t.loc[:,cols],scaled=alg=="logistic")
                f=private/"models"/(artifact_name(task,split,alg)+".joblib")
                req(sha(f)==rec["model_sha256"],"Model file changed")
                model=joblib.load(f);raw=prob(model,X); p=calibrate(raw,rec["calibrator"])
                pmap[alg]=(raw,p);cmap[alg]=(rank_cache(raw),rank_cache(p))
                thmap[alg]={"fixed_0.5":0.5,"calibration_Youden":rec["youden_threshold"]}
                citl,slope=calibration_diag(y,p); raw_citl,raw_slope=calibration_diag(y,raw)
                for label,thr in thmap[alg].items():
                    z=metrics(y,raw,p,w,thr,cmap[alg])
                    report.append({"task":task,"split":split,"panel":panel,"algorithm":alg,"balancing":"none",
                        "test_rows":n,"test_positive":int(y.sum()),"threshold_kind":label,"threshold":thr,
                        "calibration_kind":rec["calibrator"]["kind"],**{k:finite(v) for k,v in z.items()},
                        "calibration_intercept":citl,"calibration_slope":slope,"raw_calibration_intercept":raw_citl,
                        "raw_calibration_slope":raw_slope})
                pred=pd.DataFrame({"task":task,"split":split,"algorithm":alg,"row_id":t.index,
                                   "group_id":t.group_id.to_numpy(),"y":y,"raw_probability":raw,"calibrated_probability":p,
                                   "fixed_threshold":0.5,"youden_threshold":rec["youden_threshold"]})
                predictions.append(pred)
            # Identical independent-group multiplicities across all algorithms.
            _,group=np.unique(t.group_id.to_numpy(),return_inverse=True); G=int(group.max()+1)
            rng=np.random.default_rng(SEED)
            samples={(a,kind,k):[] for a in ALGS for kind in thmap[a] for k in BOOT_METRICS}
            deltas={a:[] for a in ALGS if a!="logistic"}
            for _ in range(NBOOT):
                counts=np.bincount(rng.integers(0,G,size=G),minlength=G)
                wb=counts[group].astype(float); aps={}
                if np.dot(wb,y)==0 or np.dot(wb,1-y)==0:
                    for a in samples:samples[a].append(np.nan)
                    for a in deltas:deltas[a].append(np.nan)
                    continue
                for alg,(raw,p) in pmap.items():
                    # Rank metrics shared by both thresholds, no repeated fitting.
                    z=metrics(y,raw,p,wb,0.5,cmap[alg]);aps[alg]=z["raw_AP"]
                    for k in BOOT_METRICS:samples[(alg,"fixed_0.5",k)].append(z[k])
                    z.update(classification(y,p,wb,thmap[alg]["calibration_Youden"]))
                    for k in BOOT_METRICS:samples[(alg,"calibration_Youden",k)].append(z[k])
                for alg in deltas:deltas[alg].append(aps[alg]-aps["logistic"])
            for (alg,kind,k),values in samples.items():
                lo,hi,valid=ci(values)
                intervals.append({"task":task,"split":split,"algorithm":alg,"threshold_kind":kind,"metric":k,
                                  "lower_95":lo,"upper_95":hi,"valid_replicates":valid,"requested_replicates":NBOOT})
            for alg,values in deltas.items():
                lo,hi,valid=ci(values)
                p1=pmap[alg][0];p0=pmap["logistic"][0]
                delta=float(average_precision_score(y,p1)-average_precision_score(y,p0))
                contrasts.append({"task":task,"split":split,"algorithm":alg,"reference":"logistic","metric":"raw_AP",
                                  "difference":delta,"lower_95":lo,"upper_95":hi,"valid_replicates":valid,
                                  "interpretation":"descriptive paired conditional interval; no hypothesis test"})
            print(f"[TEST EVALUATED] {task}/{split}",flush=True)
    req(len(report)==56 and len(predictions)==28 and len(contrasts)==21,"Incomplete fixed-test evaluation")
    req(verify_frozen(private)==verified,"Development changed during testing")
    pred=pd.concat(predictions,ignore_index=True)
    target=private/"E02_Test_Predictions.csv.gz";tmp=private/"E02_Test_Predictions.tmp"
    pred.to_csv(tmp,index=False,compression="gzip");os.replace(tmp,target)
    atomic_table(share/"03_Test_Performance.csv",report)
    atomic_table(share/"04_Paired_Bootstrap_Intervals.csv",intervals)
    atomic_table(share/"05_Paired_AP_Contrasts.csv",contrasts)
    write(private/"E02_Prediction_Integrity.json",{"file":target.name,"sha256":sha(target),"rows":len(pred),"development_manifest_sha256":verified})
    return len(report),len(intervals),len(contrasts),len(pred)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",default=str(PROJECT/"Results"));ap.add_argument("--lock-run");ap.add_argument("--e01-run")
    ap.add_argument("--resume");ap.add_argument("--jobs",type=int,default=-1,help="RF parallel workers; default all CPU cores")
    ap.add_argument("--develop-only",action="store_true",help="Stop after all 28 models are frozen, before test scoring")
    args=ap.parse_args();results=Path(args.results).resolve();req(results.is_dir(),"Results directory absent")
    out=Path(args.resume).resolve() if args.resume else results/("07B_E02_Baselines_"+now())
    share=out/"Share_Reports";private=out/"PRIVATE_DO_NOT_UPLOAD"
    if args.resume:req(share.is_dir() and private.is_dir(),"Resume path not a prior E02 folder")
    else:share.mkdir(parents=True);private.mkdir()
    status="E02_BLOCKED"
    try:
        if (share/"06_E02_Summary.json").exists():
            req(read(share/"06_E02_Summary.json")["status"]!="E02_COMPLETED","E02 already completed; use saved reports, do not rerun")
        m=get_e01();folder=m.find_lock(results,args.lock_run,LOCK)
        files,proto,environment,n_verified=m.verify_lock(folder,LOCK,[])
        er,states=find_e01(results,args.e01_run)
        req(n_verified==71 and proto["seed"]==SEED and proto["statistics"]["bootstrap"]==NBOOT,"Lock budget mismatch")
        data={task:m.load_cohort(files[task+"_candidate.csv.gz"],task) for task in m.TASK_SPLITS}
        spec={"E02_script_sha256":sha(Path(__file__)),"E01_script_sha256":E01_SHA,"lock_sha256":LOCK,
              "E01_state_registry_sha256":sha(er/"PRIVATE_DO_NOT_UPLOAD/E01_Training_State_Hashes.json"),
              "environment":environment,"jobs":args.jobs,"scope":"natural-distribution primary panels only",
              "expected_inner_fits":399,"expected_final_models":28}
        run_file=private/"E02_Run_Identity.json"
        if run_file.exists():req(read(run_file)==spec,"Resume identity differs; no changed code or environment permitted")
        else:write(run_file,spec)
        trials,dev=development(m,proto,files,states,data,private,args.jobs)
        frozen=freeze(private,dev)
        atomic_table(share/"01_Inner_Validation.csv",[{**x,"parameters":json.dumps(x["parameters"],sort_keys=True)} for x in trials])
        atomic_table(share/"02_Selected_Configurations.csv",[{k:v for k,v in x.items() if k not in ["preprocess_state","preprocess_sha256","model_sha256","calibrator","parameters"]}
                     |{"parameters":json.dumps(x["parameters"],sort_keys=True),"calibrator":x["calibrator"]["kind"]} for x in dev])
        summary={"status":"E02_DEVELOPMENT_FROZEN","lock_sha256":LOCK,"E01_script_sha256":E01_SHA,
                 "E02_script_sha256":spec["E02_script_sha256"],"development_manifest_sha256":frozen,
                 "inner_fits":len(trials),"final_models":len(dev),"n_verified_locked_files":n_verified,
                 "test_scores_generated":False,"balancing":"none","local":"WITHHELD","environment":environment,
                 "interval_scope":"2000 paired independent-group bootstrap, conditional on fixed fitted models; raw AP contrast; calibration intercept/slope point estimates only"}
        write(share/"06_E02_Summary.json",summary)
        if not args.develop_only:
            nr,nb,nc,npred=test_evaluate(m,proto,files,data,dev,private,share)
            summary.update(status="E02_COMPLETED",test_scores_generated=True,performance_rows=nr,interval_rows=nb,
                           contrast_rows=nc,private_prediction_rows=npred)
            write(share/"06_E02_Summary.json",summary)
        status=summary["status"]
    except Exception as exc:
        print("[BLOCKED]",type(exc).__name__,str(exc),flush=True)
        # Preserve already-completed report if an accidental rerun was attempted.
        existing=share/"06_E02_Summary.json"
        if not existing.exists() or read(existing).get("status")!="E02_COMPLETED":
            write(existing,{"status":"E02_BLOCKED","error_type":type(exc).__name__,"lock_sha256":LOCK,
                            "note":"Inspect local console; do not interpret incomplete results. Resume same run after resolving."})
    print(f"[{status}] {out}\nUpload ONLY Share_Reports.",flush=True)
    return int(status=="E02_BLOCKED")

if __name__=="__main__":
    raise SystemExit(main())
