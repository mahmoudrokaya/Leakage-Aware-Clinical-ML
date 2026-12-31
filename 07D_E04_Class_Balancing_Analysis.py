#!/usr/bin/env python3
"""E04: compare three balancing methods with locked E02 natural baselines.
No test or calibration resampling. Separate retuned and fixed-configuration
comparisons. All development frozen before fixed-test evaluation.
Requires imbalanced-learn 0.14.0; do not update the locked core packages.
"""
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import argparse, hashlib, importlib.util, json, os, sys, time, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.exceptions import ConvergenceWarning

PROJECT=Path(r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template")
LOCK="7d71afd0aed85ab9687c7cbc578cf574200a557688ccc7e9161fbb176137bccb"
E02_SHA="cb5785b65486a43b709f4d7df2c5ffa4dd4055f56942f9f8b651ca95e1aaeee5"
E02_FREEZE="4a732e36735757a8306eaef288cb22c1db3cfdb9cdbababfd1f7a663bbb1d81f"
STRATEGIES=["class_weight","ROS","SMOTENC"]; ALGS=["logistic","random_forest","gradient_boosting"]
SEED=20261229
BOOT=2000
METRICS=["raw_AP","raw_AUROC","calibrated_Brier","balanced_accuracy","sensitivity","specificity","precision","f1"]

def req(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def write(p,x):
    p=Path(p);tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8");os.replace(tmp,p)
def table(p,rows):
    p=Path(p);tmp=p.with_name(p.name+".tmp");pd.DataFrame(rows).to_csv(tmp,index=False);os.replace(tmp,p)
def stamp():return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
def load_e02():
    p=Path(__file__).resolve().parent/"07B_E02_Conventional_Baseline_Evaluation.py"
    req(p.is_file() and sha(p)==E02_SHA,"Approved E02 code absent/changed")
    spec=importlib.util.spec_from_file_location("approved_e02",p);m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
def baseline(results,explicit,e2):
    dirs=[Path(explicit).resolve()] if explicit else sorted(results.glob("07B_E02_Baselines_*"))
    good=[]
    for d in dirs:
        p=d/"Share_Reports/06_E02_Summary.json"
        if p.is_file():
            s=read(p)
            if s.get("status")=="E02_COMPLETED" and s.get("lock_sha256")==LOCK and s.get("development_manifest_sha256")==E02_FREEZE and s.get("E02_script_sha256")==E02_SHA:good.append(d)
    req(len(good)==1,"Specify exact approved E02 folder with --e02-run")
    p=good[0]/"PRIVATE_DO_NOT_UPLOAD"
    req(e2.verify_frozen(p)==E02_FREEZE,"E02 frozen checkpoint manifest mismatch")
    info=read(p/"E02_Prediction_Integrity.json");file=p/info["file"]
    req(info["development_manifest_sha256"]==E02_FREEZE and sha(file)==info["sha256"],"E02 prediction checksum mismatch")
    preds=pd.read_csv(file,dtype={"row_id":str,"group_id":str})
    req(len(preds)==info["rows"]==74088 and not preds.duplicated(["task","split","algorithm","row_id"]).any(),"E02 prediction registry invalid")
    return p,preds

def natural_encoder(e1,states,task,split,scope,panel,cols,cat,train):
    e=e1.TrainingOnlyPreprocessor(cols,cat,train.index).fit(train[cols])
    ref=states[(task,split,scope,panel)]
    req(e.state_hash()==ref["transform_state_sha256"] and e1.stable_digest(sorted(train.index))==ref["training_id_sha256"],
        "Natural learning preprocessing no longer matches E01")
    return e

def smote_mixed(e,X,y):
    """Create SMOTENC input on natural fitting rows only.
    Standardize continuous columns for neighbour distance; categorical codes
    and numerical missing indicators are treated as categorical. Decode the
    same train-derived vocabulary after synthesis (never SMOTE on one-hot).
    """
    from imblearn.over_sampling import SMOTENC
    arrays=[];cat_indices=[];layout=[]
    for c in e.columns:
        if c in e.state["dropped"]:continue
        a=e._numeric(X[c]);miss=np.isnan(a)
        if c in e.state["numeric"]:
            z=e.state["numeric"][c]
            standardized=(np.where(miss,z["median"],a)-z["mean"])/z["scale"]
            i=len(arrays);arrays.extend([standardized,miss.astype(float)])
            cat_indices.append(i+1);layout.append((c,"num",i))
        else:
            known=e.state["categorical"][c]
            codes=np.full(len(a),len(known),dtype=float)
            for j,v in enumerate(known):codes[a==v]=j
            req(np.all(miss|(codes<len(known))),"Unexpected category in training")
            i=len(arrays);arrays.append(codes);cat_indices.append(i);layout.append((c,"cat",i))
    A=np.column_stack(arrays)
    req(0<len(cat_indices)<A.shape[1],"SMOTENC requires continuous and categorical fields")
    counts=np.bincount(y,minlength=2)
    req(counts.min()>=6,"SMOTENC infeasible: fewer than six minority learning rows")
    if counts[0]==counts[1]:B,yy=A.copy(),y.copy()
    else:
        sampler=SMOTENC(categorical_features=cat_indices,sampling_strategy="auto",random_state=SEED,k_neighbors=5)
        B,yy=sampler.fit_resample(A,y)
    B=np.asarray(B,dtype=float);yy=np.asarray(yy,dtype=int)
    req(np.isfinite(B).all() and np.array_equal(yy[:len(y)],y),"Synthetic sample prefix or values invalid")
    req(np.allclose(B[:len(y)],A,rtol=0,atol=1e-12),"SMOTENC did not preserve natural records")
    req(np.bincount(yy,minlength=2)[0]==np.bincount(yy,minlength=2)[1],"SMOTENC target ratio not achieved")
    raw=[];scaled=[];repaired=0
    for c,kind,i in layout:
        if kind=="num":
            z=e.state["numeric"][c];flag=B[:,i+1]
            req(np.isin(flag,[0,1]).all(),"Synthetic missing indicator not categorical")
            values=B[:,i].copy();imp=(z["median"]-z["mean"])/z["scale"]
            repaired+=int(np.sum((flag.astype(bool))&~np.isclose(values,imp)))
            values[flag==1]=imp
            raw.extend([values*z["scale"]+z["mean"],flag]);scaled.extend([values,flag])
        else:
            known=e.state["categorical"][c];code=B[:,i]
            req(np.isin(code,np.arange(len(known)+1)).all(),"Synthetic category outside training vocabulary")
            block=[(code==j).astype(float) for j in range(len(known)+1)]
            block.append(np.zeros(len(B),dtype=float)) # explicit unknown category; absent in train
            raw.extend(block);scaled.extend(block)
    x0=np.column_stack(raw);x1=np.column_stack(scaled)
    ref0,n=e.transform(X);ref1,n1=e.transform(X,scaled=True)
    req(n==n1 and np.allclose(x0[:len(y)],ref0,rtol=1e-10,atol=1e-8)
        and np.allclose(x1[:len(y)],ref1,rtol=1e-10,atol=1e-8),"SMOTENC reconstruction differs from E01 representation")
    # Preserve original matrix values exactly; reconstructed synthetic rows only.
    x0[:len(y)]=ref0;x1[:len(y)]=ref1
    return x0,x1,yy,repaired

def balance(e,train,cols,strategy):
    X=train[cols];y=train.y.to_numpy(dtype=int);counts=np.bincount(y,minlength=2)
    req(counts.min()>0,"One-class learning subset")
    weights=None;repaired=0
    if strategy=="SMOTENC":
        a,b,yy,repaired=smote_mixed(e,X,y)
    else:
        a,_=e.transform(X);b,_=e.transform(X,scaled=True);yy=y.copy()
        if strategy=="class_weight":
            weights=len(y)/(2.0*counts[y])
        elif strategy=="ROS":
            minority=int(np.argmin(counts));n=int(counts.max()-counts.min())
            rng=np.random.default_rng(SEED)
            ix=np.r_[np.arange(len(y)),rng.choice(np.flatnonzero(y==minority),size=n,replace=True)]
            a=a[ix];b=b[ix];yy=y[ix]
        else:raise ValueError("Unknown balancing strategy")
    after=np.bincount(yy,minlength=2)
    if strategy in ("ROS","SMOTENC"):req(after[0]==after[1],"Oversampling ratio invalid")
    if weights is not None:req(np.isclose(weights[yy==0].sum(),weights[yy==1].sum()),"Class weights fail equal mass")
    weight_mass=after.astype(float) if weights is None else np.bincount(yy,weights=weights,minlength=2)
    reg={"before_rows":len(y),"before_negative":int(counts[0]),"before_positive":int(counts[1]),
         "after_rows":len(yy),"after_negative":int(after[0]),"after_positive":int(after[1]),
         "added_training_rows":len(yy)-len(y),"weighted_negative_mass":float(weight_mass[0]),
         "weighted_positive_mass":float(weight_mass[1]),"synthetic_missing_values_reconciled":repaired,
         "resampled_holdout_rows":0}
    return a,b,yy,weights,reg

def scope_data(e1,states,task,split,scope,panel,cols,cat,train,valid,strategy):
    req(not set(train.index)&set(valid.index) and not set(train.group_id)&set(valid.group_id),"Pre-resampling role overlap")
    e=natural_encoder(e1,states,task,split,scope,panel,cols,cat,train)
    before=e.state_hash()
    a,b,y,w,reg=balance(e,train,cols,strategy)
    v0,n=e.transform(valid[cols]);v1,n1=e.transform(valid[cols],scaled=True)
    req(n==n1 and a.shape[1]==b.shape[1]==v0.shape[1] and e.state_hash()==before,"Resampling altered encoder/validation")
    reg.update(task=task,split=split,scope=scope,strategy=strategy,validation_rows=len(valid),
               learning_groups=int(train.group_id.nunique()),encoder_state_sha256=before)
    return (e,a,b,y,w,v0,v1,valid.y.to_numpy(dtype=int)),reg

def fit(e2,alg,params,X,y,w,jobs):
    model=e2.build_model(alg,params,jobs)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        if w is None:model.fit(X,y)
        else:model.fit(X,y,sample_weight=w)
    req(not any(issubclass(z.category,ConvergenceWarning) for z in ws),"Classifier nonconvergence")
    req(list(model.classes_)==[0,1],"Unexpected fitted classes")
    return model

def selected_e02(base,task,split,alg):
    return read(base/"models"/f"{task}__{split}__{alg}.json")

def develop(e1,e2,proto,files,states,data,base,private,jobs):
    trial_dir=private/"trials";model_dir=private/"models"
    trial_dir.mkdir(exist_ok=True);model_dir.mkdir(exist_ok=True)
    trials=[];selection=[];audits=[]
    for task,splits in e1.TASK_SPLITS.items():
        d=data[task];panel=proto["primary_panels"][task];cols=proto["feature_panels"][task][panel];cat=proto["categorical_features"][task]
        for split in splits:
            r=e1.read_roles(files[f"{task}__{split}.csv.gz"],d,["fit","cal","test"])
            F=d.loc[r.eq("fit")];C=d.loc[r.eq("cal")]
            pairs=[]
            for j in range(1,4):
                ri=e1.read_roles(files[f"{task}__{split}_inner{j}.csv.gz"],F,["inner_train","inner_valid"])
                pairs.append((f"inner_{j}",F.loc[ri.eq("inner_train")],F.loc[ri.eq("inner_valid")]))
            pairs.append(("outer_fit",F,C))
            for strategy in STRATEGIES:
                # Cache one strategy/split at a time, identical sampled rows for all algorithms/configs.
                cache=[]
                for scope,tr,va in pairs:
                    x,reg=scope_data(e1,states,task,split,scope,panel,cols,cat,tr,va,strategy)
                    cache.append(x);audits.append(reg)
                for alg in ALGS:
                    grid=proto["classifiers"][alg];baseline_rec=selected_e02(base,task,split,alg)
                    fixed=int(baseline_rec["selected_index"])
                    req(grid[fixed]==baseline_rec["parameters"],"E02 fixed configuration changed")
                    stem=f"{task}__{split}__{strategy}__{alg}";tt=[]
                    for idx,params in enumerate(grid):
                        for j in range(1,4):
                            path=trial_dir/f"{stem}__c{idx:02d}__f{j}.json"
                            ident={"task":task,"split":split,"strategy":strategy,"algorithm":alg,"config_index":idx,"fold":j,"parameters":params}
                            if path.exists():
                                rec=read(path)
                                req(all(rec[k]==v for k,v in ident.items()) and np.isfinite(rec["validation_AP"]),"Invalid resumed trial")
                            else:
                                _,x0,x1,y,w,v0,v1,vy=cache[j-1];start=time.perf_counter()
                                mdl=fit(e2,alg,params,x1 if alg=="logistic" else x0,y,w,jobs)
                                p=e2.prob(mdl,v1 if alg=="logistic" else v0)
                                rec={**ident,"validation_AP":float(average_precision_score(vy,p)),"validation_AUROC":float(roc_auc_score(vy,p)),"seconds":time.perf_counter()-start}
                                write(path,rec);print(f"[E04 INNER] {stem} c{idx+1} f{j}",flush=True)
                            tt.append(rec)
                    trials.extend(tt)
                    means=[float(np.mean([q["validation_AP"] for q in tt if q["config_index"]==idx])) for idx in range(len(grid))]
                    best=max(range(len(grid)),key=lambda i:means[i])
                    for idx in sorted({best,fixed}):
                        name=f"{stem}__c{idx:02d}";meta=model_dir/(name+".json");binary=model_dir/(name+".joblib")
                        if meta.exists():
                            rec=read(meta);req(rec["parameters"]==grid[idx] and rec["model_sha256"]==sha(binary),"Invalid model checkpoint")
                        else:
                            e,x0,x1,y,w,c0,c1,cy=cache[3]
                            start=time.perf_counter();mdl=fit(e2,alg,grid[idx],x1 if alg=="logistic" else x0,y,w,jobs)
                            p=e2.prob(mdl,c1 if alg=="logistic" else c0);cal=e2.sigmoid_fit(cy,p)
                            thr=e2.youden(cy,e2.calibrate(p,cal))
                            tmp=binary.with_suffix(".tmp");joblib.dump(mdl,tmp,compress=3);os.replace(tmp,binary)
                            rec={"parameters":grid[idx],"preprocess_state":e.state,"preprocess_sha256":e.state_hash(),
                                 "calibrator":cal,"youden_threshold":thr,"model_sha256":sha(binary),"fit_seconds":time.perf_counter()-start}
                            write(meta,rec);print(f"[E04 FIT] {name}",flush=True)
                        req(rec["preprocess_sha256"]==states[(task,split,"outer_fit",panel)]["transform_state_sha256"],"Final preprocessor changed")
                    for mode,idx in [("retuned",best),("fixed_E02_config",fixed)]:
                        name=f"{stem}__c{idx:02d}"
                        selection.append({"task":task,"split":split,"panel":panel,"strategy":strategy,"algorithm":alg,
                            "comparison_mode":mode,"selected_index":idx,"E02_selected_index":fixed,
                            "mean_inner_AP":means[idx],"shared_fixed_retuned_artifact":best==fixed,"artifact":name,"parameters":json.dumps(grid[idx],sort_keys=True)})
                del cache
    req(len(trials)==1134 and len(selection)==126 and len(audits)==84,"E04 development budget mismatch")
    return trials,selection,audits

def freeze(private,selection):
    p=private/"E04_Selection_Registry.json"
    if p.exists():req(read(p)==selection,"Selection registry differs")
    else:write(p,selection)
    fs=[p]+[f for folder in ["trials","models"] for f in (private/folder).glob("*") if f.suffix in (".json",".joblib")]
    data={f.relative_to(private).as_posix():sha(f) for f in sorted(fs)}
    target=private/"E04_Development_Frozen.json"
    if target.exists():req(read(target)==data,"Development manifest differs")
    else:write(target,data)
    return sha(target)
def verify_frozen(private):
    p=private/"E04_Development_Frozen.json"
    for f,h in read(p).items():req(sha(private/f)==h,"E04 frozen file changed")
    return sha(p)

def clean_reference(ref,task,split,alg,T):
    z=ref[(ref.task==task)&(ref.split==split)&(ref.algorithm==alg)].set_index("row_id")
    req(z.index.is_unique and set(z.index)==set(T.index),"E02 test membership differs")
    z=z.loc[T.index];req(np.array_equal(z.y.to_numpy(),T.y.to_numpy()) and np.array_equal(z.group_id.to_numpy(),T.group_id.to_numpy()),"E02 test labels/groups differ")
    req(z.youden_threshold.nunique()==1,"E02 threshold inconsistent")
    return z.raw_probability.to_numpy(),z.calibrated_probability.to_numpy(),float(z.youden_threshold.iloc[0])

def score(e1,e2,proto,files,data,ref,private,selection,share):
    frozen=verify_frozen(private);point=[];deltas=[];all_preds=[]
    for task,splits in e1.TASK_SPLITS.items():
        d=data[task]
        for split in splits:
            r=e1.read_roles(files[f"{task}__{split}.csv.gz"],d,["fit","cal","test"]);T=d.loc[r.eq("test")];F=d.loc[r.eq("fit")]
            y=T.y.to_numpy(dtype=int);w=np.ones(len(y))
            panel=proto["primary_panels"][task];cols=proto["feature_panels"][task][panel];cat=proto["categorical_features"][task]
            base={alg:clean_reference(ref,task,split,alg,T) for alg in ALGS}
            variants={};unique={};specs={};point_lookup={}
            for rec in selection:
                if rec["task"]!=task or rec["split"]!=split:continue
                alg=rec["algorithm"];name=rec["artifact"];k=(alg,rec["strategy"],rec["comparison_mode"])
                if name not in unique:
                    m=read(private/"models"/(name+".json"));enc=e1.TrainingOnlyPreprocessor(cols,cat,F.index)
                    enc.state=m["preprocess_state"];req(enc.state_hash()==m["preprocess_sha256"],"Frozen preprocessing changed")
                    X,_=enc.transform(T[cols],scaled=alg=="logistic")
                    f=private/"models"/(name+".joblib");req(sha(f)==m["model_sha256"],"Model artifact changed")
                    raw=e2.prob(joblib.load(f),X);p=e2.calibrate(raw,m["calibrator"])
                    unique[name]=(raw,p,m["youden_threshold"],m["calibrator"]["kind"])
                raw,p,thr,cal_kind=unique[name];variants[k]=(raw,p,thr);specs[k]=rec
                cache=(e2.rank_cache(raw),e2.rank_cache(p))
                citl,slope=e2.calibration_diag(y,p)
                raw_citl,raw_slope=e2.calibration_diag(y,raw)
                for label,threshold in [("fixed_0.5",.5),("calibration_Youden",thr)]:
                    z=e2.metrics(y,raw,p,w,threshold,cache)
                    point_lookup[(k,label)]=z
                    point.append({**{q:rec[q] for q in ["task","split","panel","strategy","algorithm","comparison_mode","artifact"]},
                        "test_rows":len(y),"test_positive":int(y.sum()),"threshold_kind":label,"threshold":threshold,"calibration_kind":cal_kind,
                        **{q:e2.finite(v) for q,v in z.items()},"calibration_intercept":citl,"calibration_slope":slope,
                        "raw_calibration_intercept":raw_citl,"raw_calibration_slope":raw_slope})
                all_preds.append(pd.DataFrame({"task":task,"split":split,"algorithm":alg,"strategy":rec["strategy"],"comparison_mode":rec["comparison_mode"],
                    "row_id":T.index,"group_id":T.group_id.to_numpy(),"y":y,"raw_probability":raw,
                    "calibrated_probability":p,"youden_threshold":thr}))
            # Paired bootstrap, identical group multiplicities for all strategies and E02.
            basecache={a:(e2.rank_cache(x[0]),e2.rank_cache(x[1])) for a,x in base.items()}
            varcache={k:(e2.rank_cache(x[0]),e2.rank_cache(x[1])) for k,x in variants.items()}
            def both(x,weights,cache):
                a,p,t=x;z=e2.metrics(y,a,p,weights,.5,cache);q=dict(z);q.update(e2.classification(y,p,weights,t))
                return {"fixed_0.5":z,"calibration_Youden":q}
            basepoints={a:both(x,w,basecache[a]) for a,x in base.items()}
            samples={(k,th,metric):[] for k in variants for th in ("fixed_0.5","calibration_Youden") for metric in METRICS}
            _,g=np.unique(T.group_id.to_numpy(),return_inverse=True);G=int(g.max()+1);rng=np.random.default_rng(SEED)
            for _ in range(BOOT):
                wb=np.bincount(rng.integers(0,G,size=G),minlength=G)[g].astype(float)
                if np.dot(wb,y)==0 or np.dot(wb,1-y)==0:
                    for v in samples.values():v.append(np.nan)
                    continue
                bb={a:both(x,wb,basecache[a]) for a,x in base.items()}
                for k,x in variants.items():
                    zz=both(x,wb,varcache[k])
                    for th in zz:
                        for metric in METRICS:samples[(k,th,metric)].append(zz[th][metric]-bb[k[0]][th][metric])
            for (k,th,metric),v in samples.items():
                a,strategy,mode=k;lo,hi,n=e2.ci(v)
                effect=point_lookup[(k,th)][metric]-basepoints[a][th][metric]
                deltas.append({"task":task,"split":split,"algorithm":a,"strategy":strategy,"comparison_mode":mode,
                    "threshold_kind":th,"metric":metric,"delta_vs_natural":e2.finite(effect),"lower_95":lo,"upper_95":hi,
                    "valid_replicates":n,"requested_replicates":BOOT})
            print(f"[E04 TEST] {task}/{split} completed",flush=True)
    req(len(point)==252 and len(deltas)==2016 and len(all_preds)==126,"Incomplete E04 evaluation")
    req(verify_frozen(private)==frozen,"Development modified during evaluation")
    f=private/"E04_Test_Predictions.csv.gz";tmp=private/"E04_Test_Predictions.tmp"
    pred=pd.concat(all_preds,ignore_index=True);pred.to_csv(tmp,index=False,compression="gzip");os.replace(tmp,f)
    write(private/"E04_Prediction_Integrity.json",{"file":f.name,"rows":len(pred),"sha256":sha(f),"development_sha256":frozen})
    table(share/"04_Test_Performance.csv",point);table(share/"05_Paired_Delta_Intervals.csv",deltas)
    return len(point),len(deltas),len(pred)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--results",default=str(PROJECT/"Results"))
    ap.add_argument("--lock-run");ap.add_argument("--e01-run");ap.add_argument("--e02-run");ap.add_argument("--resume")
    ap.add_argument("--jobs",type=int,default=-1);ap.add_argument("--develop-only",action="store_true")
    args=ap.parse_args();results=Path(args.results).resolve();req(results.is_dir(),"Results folder missing")
    out=Path(args.resume).resolve() if args.resume else results/("07D_E04_Balancing_"+stamp())
    share=out/"Share_Reports";private=out/"PRIVATE_DO_NOT_UPLOAD"
    if args.resume:req(share.is_dir() and private.is_dir(),"Invalid resume folder")
    else:share.mkdir(parents=True);private.mkdir()
    summary_path=share/"06_E04_Summary.json";status="E04_BLOCKED"
    try:
        if summary_path.exists():req(read(summary_path).get("status")!="E04_COMPLETED","Already completed")
        req(version("imbalanced-learn")=="0.14.0","Install imbalanced-learn 0.14.0 without modifying core locked packages")
        from imblearn.over_sampling import SMOTENC # verifies import compatibility
        e2=load_e02();e1=e2.get_e01();lock=e1.find_lock(results,args.lock_run,LOCK)
        files,proto,env,n=e1.verify_lock(lock,LOCK,[])
        req(n==71 and proto["statistics"]["bootstrap"]==BOOT and proto["seed"]==SEED,"Locked protocol mismatch")
        _,states=e2.find_e01(results,args.e01_run);base,ref=baseline(results,args.e02_run,e2)
        # All actual configurations have both classes and mixed raw features, and the
        # reviewed E01 supports >=6 minority rows. Fail explicitly on infeasibility;
        # never silently substitute techniques or alter their grids.
        data={t:e1.load_cohort(files[t+"_candidate.csv.gz"],t) for t in e1.TASK_SPLITS}
        identity={"E04_script_sha256":sha(Path(__file__)),"lock_sha256":LOCK,"E02_freeze":E02_FREEZE,"E02_code_sha256":E02_SHA,
            "E02_prediction_sha256":read(base/"E02_Prediction_Integrity.json")["sha256"],
            "environment":env,"added_dependency":"imbalanced-learn==0.14.0","original_dependency_status":"not installed",
            "jobs":args.jobs,"seed":SEED,"strategies":STRATEGIES,"expected_inner_fits":1134,
            "selection":"retuned mean inner raw AP; fixed unbalanced E02-selected config; reuse identical configuration artifacts",
            "SMOTENC":"natural training-state median/standardized continuous distances, ordinal categories and categorical missing indicators, k=5; restore one-hot and raw numeric scale for trees; reconcile synthesized numeric values when missing flag=1",
            "policy":"raw/calibrated test metrics and paired fixed-test descriptive intervals; calibration and threshold fitted on untouched C; never use contaminated E03 models"}
        f=private/"E04_Run_Identity.json"
        if f.exists():req(read(f)==identity,"Resume identity changed")
        else:write(f,identity)
        write(share/"00_E04_Protocol_and_Environment.json",identity)
        if (private/"E04_Development_Frozen.json").exists():verify_frozen(private)
        trials,selection,audits=develop(e1,e2,proto,files,states,data,base,private,args.jobs)
        frozen=freeze(private,selection)
        table(share/"01_Resampling_Audit.csv",audits)
        table(share/"02_Inner_Validation.csv",[{**q,"parameters":json.dumps(q["parameters"],sort_keys=True)} for q in trials])
        table(share/"03_Selected_Configurations.csv",selection)
        unique=len({q["artifact"] for q in selection})
        summary={"status":"E04_DEVELOPMENT_FROZEN","lock_sha256":LOCK,"E02_freeze":E02_FREEZE,"E04_script_sha256":identity["E04_script_sha256"],
            "development_sha256":frozen,"inner_fits":len(trials),"logical_final_models":len(selection),"unique_final_models":unique,
            "resampling_contexts":len(audits),"test_scores_generated":False,"local":"WITHHELD","environment":env}
        write(summary_path,summary)
        if not args.develop_only:
            p,b,rows=score(e1,e2,proto,files,data,ref,private,selection,share)
            req(e2.verify_frozen(base)==E02_FREEZE,"E02 reference altered")
            summary.update(status="E04_COMPLETED",test_scores_generated=True,performance_rows=p,paired_interval_rows=b,private_predictions=rows)
            write(summary_path,summary)
        status=summary["status"]
    except Exception as exc:
        print("[BLOCKED]",type(exc).__name__,str(exc),flush=True)
        if not summary_path.exists() or read(summary_path).get("status")!="E04_COMPLETED":
            write(summary_path,{"status":status,"error_type":type(exc).__name__,"note":"Inspect console; no substitute or altered protocol; incomplete results are not valid."})
    print(f"[{status}] {out}\nUpload ONLY Share_Reports.",flush=True);return int(status=="E04_BLOCKED")
if __name__=="__main__":raise SystemExit(main())
