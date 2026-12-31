#!/usr/bin/env python3
"""E05B: matched natural-distribution sex-exclusion sensitivity.
Same locked fit/cal/test and inner-fold roles, same ordered grids as E02.
Fit new encoders and classifiers only within learning roles; freeze before testing.
Sex and race remain audit-only in E05B. Upload ONLY Share_Reports.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, os, sys, time
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT=Path(r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template")
LOCK="7d71afd0aed85ab9687c7cbc578cf574200a557688ccc7e9161fbb176137bccb"
E05A_SHA="9aeb7cddcad74dac5e9e92e4acd207519c15aac2332160cc28f28fa44d032249"
SEED=20261229
BOOT=2000
ALGS=("logistic","random_forest","gradient_boosting")
THRESHOLDS=("fixed_0.5","calibration_Youden")

def req(ok,msg):
    if not bool(ok):raise ValueError(msg)

def import_e05a():
    p=Path(__file__).resolve().parent/"07E1_E05A_Subgroup_Fairness_Audit.py"
    req(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==E05A_SHA,
        "Approved E05A script missing or altered; keep exact successfully executed file")
    spec=importlib.util.spec_from_file_location("approved_e05a",p)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m

def find_e05a(e4,res,explicit):
    folders=[Path(explicit).resolve()] if explicit else sorted(res.glob("07E1_E05A_Fairness_*"))
    good=[]
    for folder in folders:
        f=folder/"Share_Reports/04_E05A_Summary.json"
        if not f.is_file():continue
        s=e4.read(f)
        if s.get("status")=="E05A_COMPLETED" and s.get("E02_freeze")==e4.E02_FREEZE and s.get("script_sha256")==E05A_SHA:
            good.append(folder)
    req(len(good)==1,"Specify exact successful E05A results folder with --e05a-run")
    f=good[0]/"Share_Reports/04_E05A_Summary.json";s=e4.read(f)
    req(s["locked_files_verified"]==71 and s["model_contexts"]==147 and s["fairness_contrasts"]==2394 and s["model_training_performed"] is False,"Unexpected E05A report")
    return e4.sha(f)

def panels(proto,task):
    name=proto["primary_panels"][task]
    full=list(proto["feature_panels"][task][name]);cat=proto["categorical_features"][task]
    req(full.count("sex")==1,"Expected one sex input in primary panel")
    reduced=[c for c in full if c!="sex"]
    req(not set(reduced)&set(proto["forbidden_predictors"]) and "race_audit" not in reduced,"Forbidden reduced predictor")
    return name,full,reduced,cat

def prepare(e1,states,task,split,scope,panel,full,cols,cat,fit,other):
    req(not set(fit.index)&set(other.index) and not set(fit.group_id)&set(other.group_id),"Learning/holdout overlap")
    fullenc=e1.TrainingOnlyPreprocessor(full,cat,fit.index).fit(fit[full])
    state=states[(task,split,scope,panel)]
    ids=e1.stable_digest(sorted(fit.index))
    req(ids==state["training_id_sha256"] and fullenc.state_hash()==state["transform_state_sha256"],"Natural full-panel encoder no longer matches E01")
    enc=e1.TrainingOnlyPreprocessor(cols,cat,fit.index).fit(fit[cols])
    projected={"numeric":{k:v for k,v in fullenc.state["numeric"].items() if k!="sex"},
               "categorical":{k:v for k,v in fullenc.state["categorical"].items() if k!="sex"},
               "dropped":[k for k in fullenc.state["dropped"] if k!="sex"]}
    req(enc.state==projected,"Reduced encoder differs beyond removing sex")
    a,n=enc.transform(fit[cols]);b,n1=enc.transform(fit[cols],scaled=True)
    c,n2=enc.transform(other[cols]);d,n3=enc.transform(other[cols],scaled=True)
    req(n==n1==n2==n3 and not any(x=="sex" or x.startswith("sex__") for x in n),"Reduced matrix schema failure")
    audit={"task":task,"split":split,"scope":scope,"panel":panel,"fit_rows":len(fit),"holdout_rows":len(other),
           "fit_positive":int(fit.y.sum()),"training_id_sha256":ids,"original_state_sha256":fullenc.state_hash(),
           "reduced_state_sha256":enc.state_hash(),"full_predictors":";".join(full),"reduced_predictors":";".join(cols),
           "encoded_features":len(n),"only_sex_removed":True,"resampled_holdout_rows":0,"group_overlap":0}
    return (enc,a,b,c,d,fit.y.to_numpy(int),other.y.to_numpy(int)),audit

def develop(e1,e2,proto,files,states,data,base,private,jobs):
    trials=[];selected=[];audits=[]
    for folder in ["trials","models"]:(private/folder).mkdir(exist_ok=True)
    for task,splits in e1.TASK_SPLITS.items():
        d=data[task];panel,full,cols,cat=panels(proto,task)
        for split in splits:
            r=e1.read_roles(files[f"{task}__{split}.csv.gz"],d,["fit","cal","test"])
            F,C=d.loc[r.eq("fit")],d.loc[r.eq("cal")]
            inner=[]
            for j in (1,2,3):
                ri=e1.read_roles(files[f"{task}__{split}_inner{j}.csv.gz"],F,["inner_train","inner_valid"])
                v,a=prepare(e1,states,task,split,f"inner_{j}",panel,full,cols,cat,F.loc[ri.eq("inner_train")],F.loc[ri.eq("inner_valid")])
                inner.append(v);audits.append(a)
            outer,a=prepare(e1,states,task,split,"outer_fit",panel,full,cols,cat,F,C);audits.append(a)
            for alg in ALGS:
                name=f"{task}__{split}__{alg}";grid=proto["classifiers"][alg];tt=[]
                orig=e2.read(base/"models"/(name+".json"))
                req(grid[orig["selected_index"]]==orig["parameters"],"E02 model grid mismatch")
                for k,params in enumerate(grid):
                    for j in (1,2,3):
                        f=private/"trials"/f"{name}__c{k:02d}__f{j}.json"
                        ident={"task":task,"split":split,"algorithm":alg,"config_index":k,"fold":j,"parameters":params}
                        if f.exists():
                            rec=e2.read(f);req(all(rec[z]==v for z,v in ident.items()) and np.isfinite(rec["validation_AP"]),"Invalid trial checkpoint")
                        else:
                            _,a,b,c,dv,y,vy=inner[j-1];start=time.perf_counter()
                            clf=e2.fit_model(alg,params,b if alg=="logistic" else a,y,jobs)
                            p=e2.prob(clf,dv if alg=="logistic" else c)
                            rec={**ident,"validation_AP":float(average_precision_score(vy,p)),
                                 "validation_AUROC":float(roc_auc_score(vy,p)),"seconds":time.perf_counter()-start}
                            e2.write(f,rec);print(f"[INNER] {name} c{k+1} f{j}",flush=True)
                        tt.append(rec)
                trials.extend(tt)
                means=[float(np.mean([x["validation_AP"] for x in tt if x["config_index"]==k])) for k in range(len(grid))]
                best=max(range(len(grid)),key=lambda k:means[k])
                enc,a,b,c,dv,y,cy=outer
                meta=private/"models"/(name+".json");binary=private/"models"/(name+".joblib")
                if meta.exists():
                    rec=e2.read(meta)
                    req(rec["selected_index"]==best and rec["parameters"]==grid[best] and rec["model_sha256"]==e2.sha(binary)
                        and rec["preprocess_sha256"]==enc.state_hash() and rec["columns"]==cols,"Invalid final checkpoint")
                else:
                    start=time.perf_counter();clf=e2.fit_model(alg,grid[best],b if alg=="logistic" else a,y,jobs)
                    p=e2.prob(clf,dv if alg=="logistic" else c);cal=e2.sigmoid_fit(cy,p)
                    thr=e2.youden(cy,e2.calibrate(p,cal))
                    tmp=binary.with_suffix(".tmp");joblib.dump(clf,tmp,compress=3);os.replace(tmp,binary)
                    rec={"task":task,"split":split,"algorithm":alg,"panel":panel,"columns":cols,"selected_index":best,
                         "parameters":grid[best],"E02_selected_index":orig["selected_index"],"mean_inner_AP":means[best],
                         "preprocess_state":enc.state,"preprocess_sha256":enc.state_hash(),"calibrator":cal,
                         "youden_threshold":thr,"model_sha256":e2.sha(binary),"fit_seconds":time.perf_counter()-start}
                    e2.write(meta,rec);print(f"[DEVELOPED] {name}",flush=True)
                selected.append(rec)
    req(len(trials)==378 and len(selected)==21 and len(audits)==28,"Unexpected development counts")
    return trials,selected,audits

def freeze(e2,private,audits):
    reg=private/"E05B_Preprocessing_Audit.json"
    if reg.exists():req(e2.read(reg)==audits,"Preprocessing audit changed")
    else:e2.write(reg,audits)
    paths=[reg,private/"E05B_Run_Identity.json"]+[p for k in ("trials","models") for p in (private/k).glob("*") if p.suffix in (".json",".joblib")]
    req(len(paths)==422,"Unexpected checkpoint count")
    manifest={p.relative_to(private).as_posix():e2.sha(p) for p in sorted(paths)}
    f=private/"E05B_Development_Frozen.json"
    if f.exists():req(e2.read(f)==manifest,"Frozen development changed")
    else:e2.write(f,manifest)
    return e2.sha(f)

def verify(e2,private):
    path=private/"E05B_Development_Frozen.json"
    manifest=e2.read(path);req(len(manifest)==422,"Bad freeze count")
    for k,v in manifest.items():req(e2.sha(private/k)==v,"Changed E05B checkpoint")
    return e2.sha(path)

def metrics_pair(e2,y,group,W,pair,meta):
    # E02 vs E05B; separate calibration-derived thresholds for each model.
    w=np.ones(len(y));base,new=pair
    cache=[(e2.rank_cache(a),e2.rank_cache(p)) for a,p,t in pair]
    def both(x,ww,cc):
        raw,p,thr=x
        z=e2.metrics(y,raw,p,ww,.5,cc);zz=dict(z);zz.update(e2.classification(y,p,ww,thr))
        return {"fixed_0.5":z,"calibration_Youden":zz}
    b,n=both(base,w,cache[0]),both(new,w,cache[1])
    rows=[];delta=[]
    for label in THRESHOLDS:
        rs,ps,thr=new;threshold=.5 if label=="fixed_0.5" else thr
        ci,sl=e2.calibration_diag(y,ps);rci,rsl=e2.calibration_diag(y,rs)
        rows.append({**meta,"threshold_kind":label,"threshold":threshold,"test_rows":len(y),"test_positive":int(y.sum()),
                     **{k:e2.finite(v) for k,v in n[label].items()},"calibration_intercept":ci,"calibration_slope":sl,
                     "raw_calibration_intercept":rci,"raw_calibration_slope":rsl})
    samples={(th,k):[] for th in THRESHOLDS for k in e2.BOOT_METRICS}
    for counts in W:
        wb=counts[group].astype(float)
        if np.dot(wb,y)==0 or np.dot(wb,1-y)==0:
            for v in samples.values():v.append(np.nan)
            continue
        a,c=both(base,wb,cache[0]),both(new,wb,cache[1])
        for (th,k),v in samples.items():v.append(c[th][k]-a[th][k])
    for (th,k),v in samples.items():
        lo,hi,nvalid=e2.ci(v)
        delta.append({**meta,"threshold_kind":th,"metric":k,"with_sex":e2.finite(b[th][k]),"without_sex":e2.finite(n[th][k]),
                      "delta_without_minus_with":e2.finite(n[th][k]-b[th][k]),"lower_95":lo,"upper_95":hi,"valid_replicates":nvalid,"requested_replicates":BOOT})
    return rows,delta

def fairness_pair(e5,T,y,group,W,pair,meta):
    gs=e5.groups(meta["task"],T);G=W.shape[1];rows=[]
    def tall(v):return np.bincount(group,weights=np.asarray(v,float),minlength=G).astype(np.float32)
    for label in THRESHOLDS:
        pred=[p>=(.5 if label=="fixed_0.5" else t) for raw,p,t in pair]
        cols=[];keys={}
        for h in gs:
            m=h["mask"];vals=[m,m*y]
            for a in pred:vals.extend([m&~a,m&a&(y==1)])
            keys[(h["attribute"],h["code"])]=len(cols)
            cols.extend(tall(v) for v in vals)
        A=np.column_stack(cols);S=W@A;P=A.sum(axis=0,dtype=np.float64)
        def calc(z,k,r,metric,variant):
            n,p=k,k+1;rn,rp=r,r+1
            f,t=k+2+2*variant,k+3+2*variant;rf,rt=r+2+2*variant,r+3+2*variant
            if metric=="SPD":return e5.safe_div(z[...,f],z[...,n])-e5.safe_div(z[...,rf],z[...,rn])
            if metric=="DI":return e5.safe_div(e5.safe_div(z[...,f],z[...,n]),e5.safe_div(z[...,rf],z[...,rn]))
            return e5.safe_div(z[...,t],z[...,p])-e5.safe_div(z[...,rt],z[...,rp])
        for h in gs:
            if h["code"] in (h["reference_code"],"MISSING"):continue
            k=keys[(h["attribute"],h["code"])];r=keys[(h["attribute"],h["reference_code"])]
            n,p,rn,rp=P[k],P[k+1],P[r],P[r+1]
            deg=[n>0 and rn>0 and P[k+2+2*j]==n and P[r+2+2*j]==rn for j in (0,1)]
            for metric in ("SPD","DI","EOD"):
                low=min(n,rn)<20 or (metric=="EOD" and min(p,rp)<10) or (metric=="DI" and min(P[r+2],P[r+4])<10)
                b,c=calc(P,k,r,metric,0),calc(P,k,r,metric,1);null=1 if metric=="DI" else 0
                diff=c-b;gap=abs(c-null)-abs(b-null)
                l=h95=gl=gh=None;nv=ng=0
                status="LOW_SUPPORT" if low else "UNDEFINED" if not np.isfinite(diff) else "DESCRIPTIVE_INTERVAL"
                if status=="DESCRIPTIVE_INTERVAL":
                    bb,cc=calc(S,k,r,metric,0),calc(S,k,r,metric,1)
                    l,h95,nv=e5.interval(cc-bb);gl,gh,ng=e5.interval(abs(cc-null)-abs(bb-null))
                    if l is None or gl is None:status="INSUFFICIENT_VALID_REPLICATES"
                    elif any(deg):status="DEGENERATE_WITH_OR_WITHOUT_SEX"
                rows.append({**meta,"threshold_kind":label,"attribute":h["attribute"],"group_code":h["code"],"group_label":h["label"],
                             "reference_code":h["reference_code"],"group_rows":int(n),"reference_rows":int(rn),"group_positive":int(p),"reference_positive":int(rp),
                             "metric":metric,"with_sex":e5.finite(b),"without_sex":e5.finite(c),"signed_delta":e5.finite(diff),
                             "lower_95":l,"upper_95":h95,"valid_replicates":nv,"delta_absolute_distance_from_parity":e5.finite(gap),
                             "distance_lower_95":gl,"distance_upper_95":gh,"distance_valid_replicates":ng,
                             "requested_replicates":BOOT,"with_sex_degenerate":bool(deg[0]),"without_sex_degenerate":bool(deg[1]),"status":status})
    return rows

def score(e1,e2,e5,proto,files,data,reference,private,selected,share):
    frozen=verify(e2,private)
    point=[];deltas=[];subgroup=[];contrasts=[];fairdelta=[];preds=[]
    for task,splits in e1.TASK_SPLITS.items():
        cohort=data[task];panel,full,cols,cat=panels(proto,task)
        for split in splits:
            r=e1.read_roles(files[f"{task}__{split}.csv.gz"],cohort,["fit","cal","test"])
            T,F=cohort.loc[r.eq("test")],cohort.loc[r.eq("fit")];y=T.y.to_numpy(int)
            _,g=np.unique(T.group_id.to_numpy(),return_inverse=True);G=int(g.max()+1)
            rng=np.random.default_rng(SEED)
            W=np.stack([np.bincount(rng.integers(0,G,size=G),minlength=G) for _ in range(BOOT)]).astype(np.float32)
            models=[]
            for alg in ALGS:
                rec=next(q for q in selected if q["task"]==task and q["split"]==split and q["algorithm"]==alg)
                enc=e1.TrainingOnlyPreprocessor(cols,cat,F.index);enc.state=rec["preprocess_state"]
                req(enc.state_hash()==rec["preprocess_sha256"],"Reduced encoder freeze mismatch")
                X,names=enc.transform(T[cols],scaled=alg=="logistic")
                req(not any(x=="sex" or x.startswith("sex__") for x in names),"Sex entered test matrix")
                f=private/"models"/f"{task}__{split}__{alg}.joblib";req(e2.sha(f)==rec["model_sha256"],"Model bytes changed")
                raw=e2.prob(joblib.load(f),X);p=e2.calibrate(raw,rec["calibrator"]);thr=rec["youden_threshold"]
                ref=reference[(reference.task==task)&(reference.split==split)&(reference.algorithm==alg)]
                base=e5.align(ref,T);new=(raw,p,thr);meta={"task":task,"split":split,"algorithm":alg,"panel":panel,"strategy":"none","comparison_mode":"sex_excluded_retuned"}
                a,b=metrics_pair(e2,y,g,W,(base,new),meta);point.extend(a);deltas.extend(b)
                fairdelta.extend(fairness_pair(e5,T,y,g,W,(base,new),meta))
                models.append(({"algorithm":alg,"strategy":"none","comparison_mode":"sex_excluded_retuned"},raw,p,thr))
                preds.append(pd.DataFrame({"task":task,"split":split,"algorithm":alg,"row_id":T.index,"group_id":T.group_id.to_numpy(),
                                           "y":y,"raw_probability":raw,"calibrated_probability":p,"youden_threshold":thr}))
            _,b,c=e5.audit_split(task,split,T,models);subgroup.extend(b);contrasts.extend(c)
            print(f"[TEST] {task}/{split}",flush=True)
    req(len(point)==42 and len(deltas)==504 and len(subgroup)==234 and len(contrasts)==342 and len(fairdelta)==342,"Unexpected test output counts")
    req(verify(e2,private)==frozen,"Development changed during test")
    pred=pd.concat(preds,ignore_index=True);req(len(pred)==55566,"Prediction count mismatch")
    target=private/"E05B_Test_Predictions.csv.gz";tmp=private/"E05B_Test_Predictions.tmp"
    pred.to_csv(tmp,index=False,compression="gzip");os.replace(tmp,target)
    e2.write(private/"E05B_Prediction_Integrity.json",{"file":target.name,"sha256":e2.sha(target),"rows":len(pred),"development_sha256":frozen})
    for name,rows in [("04_Test_Performance.csv",point),("05_Paired_Performance_Deltas.csv",deltas),("06_Subgroup_Performance.csv",subgroup),
                      ("07_Fairness_Contrasts.csv",contrasts),("08_Paired_Fairness_Deltas.csv",fairdelta)]:e2.atomic_table(share/name,rows)
    return {"performance_rows":len(point),"performance_delta_rows":len(deltas),"subgroup_rows":len(subgroup),"fairness_rows":len(contrasts),"paired_fairness_rows":len(fairdelta),"private_prediction_rows":len(pred)}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--results",default=str(PROJECT/"Results"))
    for key in ("lock-run","e01-run","e02-run","e05a-run","resume"):ap.add_argument("--"+key)
    ap.add_argument("--jobs",type=int,default=-1);ap.add_argument("--develop-only",action="store_true")
    args=ap.parse_args();res=Path(args.results).resolve();req(res.is_dir(),"Missing results")
    from datetime import datetime, timezone
    out=Path(args.resume).resolve() if args.resume else res/("07E2_E05B_Sex_Excluded_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    share=out/"Share_Reports";private=out/"PRIVATE_DO_NOT_UPLOAD"
    if args.resume:req(share.is_dir() and private.is_dir(),"Invalid resume directory")
    else:share.mkdir(parents=True);private.mkdir()
    import json
    summary_path=share/"09_E05B_Summary.json";summary={"status":"E05B_BLOCKED","local":"WITHHELD"}
    try:
        e5=import_e05a();e4=e5.load_e04();e2=e4.load_e02();e1=e2.get_e01()
        if summary_path.exists():req(e2.read(summary_path).get("status")!="E05B_COMPLETED","Already completed")
        lock=e1.find_lock(res,args.lock_run,LOCK);files,proto,env,n=e1.verify_lock(lock,LOCK,[])
        req(n==71 and proto["seed"]==SEED and proto["statistics"]["bootstrap"]==BOOT,"Locked protocol mismatch")
        _,states=e2.find_e01(res,args.e01_run);base,reference=e4.baseline(res,args.e02_run,e2)
        req(e2.read(base/"E02_Prediction_Integrity.json")["sha256"]==e5.E02_PRED,"E02 prediction anchor mismatch")
        prior=find_e05a(e4,res,args.e05a_run)
        identity={"script_sha256":e2.sha(Path(__file__)),"lock_sha256":LOCK,"E02_freeze":e4.E02_FREEZE,"E02_prediction_sha256":e5.E02_PRED,
                  "E05A_summary_sha256":prior,"E05A_script_sha256":E05A_SHA,"environment":env,"jobs":args.jobs,"seed":SEED,
                  "policy":"remove sex only; no balancing; full ordered E02 grids, first ordered tie; untouched calibration sigmoid and Youden; all models frozen before test",
                  "contrast":"without sex minus with sex; paired conditional intervals. Distance from parity uses abs(metric-null), null DI=1, SPD/EOD=0. Degenerate and low support cases not evidence of improvement.",
                  "expected_inner_fits":378,"expected_final_models":21,"local":"WITHHELD"}
        f=private/"E05B_Run_Identity.json"
        if f.exists():req(e2.read(f)==identity,"Resume identity changed")
        else:e2.write(f,identity)
        e2.write(share/"00_E05B_Protocol.json",identity)
        if (private/"E05B_Development_Frozen.json").exists():verify(e2,private)
        data={t:e1.load_cohort(files[t+"_candidate.csv.gz"],t) for t in e1.TASK_SPLITS}
        trials,selected,audits=develop(e1,e2,proto,files,states,data,base,private,args.jobs)
        frozen=freeze(e2,private,audits)
        e2.atomic_table(share/"01_Preprocessing_Audit.csv",audits)
        e2.atomic_table(share/"02_Inner_Validation.csv",[{**x,"parameters":json.dumps(x["parameters"],sort_keys=True)} for x in trials])
        e2.atomic_table(share/"03_Selected_Configurations.csv",[{k:(json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v) for k,v in x.items() if k not in ("preprocess_state","model_sha256")} for x in selected])
        summary.update(status="E05B_DEVELOPMENT_FROZEN",locked_files_verified=n,inner_fits=len(trials),final_models=len(selected),preprocessing_contexts=len(audits),development_sha256=frozen,script_sha256=identity["script_sha256"],E02_freeze=e4.E02_FREEZE,test_scores_generated=False)
        e2.write(summary_path,summary)
        if not args.develop_only:
            summary.update(score(e1,e2,e5,proto,files,data,reference,private,selected,share))
            req(e2.verify_frozen(base)==e4.E02_FREEZE,"E02 freeze altered")
            summary.update(status="E05B_COMPLETED",test_scores_generated=True)
            e2.write(summary_path,summary)
    except Exception as exc:
        print("[BLOCKED]",type(exc).__name__,str(exc),flush=True)
        if not summary_path.exists() or json.loads(summary_path.read_text(encoding="utf-8-sig")).get("status")!="E05B_COMPLETED":
            summary.update(status="E05B_BLOCKED",error_type=type(exc).__name__,error=str(exc))
            summary_path.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
        else:summary=json.loads(summary_path.read_text(encoding="utf-8-sig"))
    print(f"[{summary['status']}] {out}\nUpload ONLY Share_Reports after review.",flush=True)
    return int(summary["status"]=="E05B_BLOCKED")
if __name__=="__main__":raise SystemExit(main())
