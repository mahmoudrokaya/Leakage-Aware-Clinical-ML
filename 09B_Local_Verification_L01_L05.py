#!/usr/bin/env python3
"""LOCAL-193 L01–L05: secondary, retrospective framework verification ONLY.
Requires exact 09A_Local_Verification_Protocol.json and original workbook.
No public-source cohort modification. No patient-level uploads.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, platform, sys, warnings
from collections import Counter
import numpy as np
import pandas as pd
import openpyxl
import scipy
from scipy.special import expit, logit
from scipy.optimize import minimize, brentq
import sklearn
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.exceptions import ConvergenceWarning

PROJECT = Path(r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template")
PROTOCOL_NAME = "09A_Local_Verification_Protocol.json"
PROTOCOL_SHA = "ef9ebf17fe4052332e0bdb324989ac095c75cea63886d4c00376bd7468328982"
SOURCE_SHA = "1019bcb1cee33495a86f6eff2565952cf24e3899388e776ba1925e27944924a7"
PRIMARY = "retrospective_clinical"
NOSEX = "clinical_without_gender"
DEMO = "age_gender"
ALGORITHMS = ("dummy","logistic","random_forest","gradient_boosting")
LEARNERS = ALGORITHMS[1:]
METRICS = ("raw_AUROC","raw_AP","raw_Brier","accuracy","balanced_accuracy",
           "sensitivity","specificity","precision","f1")
THRESHOLDS = ("fixed_0.5","calibration_Youden")

def require(ok,msg):
    if not bool(ok): raise ValueError(msg)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def write_json(p,x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False,ensure_ascii=False)+"\n",encoding="utf-8")
def write_csv(p,x):
    if not isinstance(x,pd.DataFrame): x=pd.DataFrame(x)
    x.to_csv(p,index=False,encoding="utf-8-sig")
def clean_float(v):
    return None if not np.isfinite(v) else float(v)
def disjoint(*parts):
    return sum(map(len,parts))==len(set(np.concatenate(parts).tolist()))

def load_protocol(path):
    require(path.is_file() and sha(path)==PROTOCOL_SHA,"Missing or modified locked 09A protocol; obtain the original JSON.")
    p=json.loads(path.read_text(encoding="utf-8"))
    require(p["protocol_id"]=="LOCAL-V1" and p["source"]["sha256"]==SOURCE_SHA,"Protocol identity mismatch")
    return p

def load_source(path,p):
    require(path.is_file() and sha(path)==SOURCE_SHA,"Original workbook missing or byte hash changed; do not substitute augmented or processed data")
    w=openpyxl.load_workbook(path,read_only=True,data_only=True)
    try:
        ws=w.worksheets[p["source"]["worksheet_index"]]
        rows=[r for r in ws.iter_rows(values_only=True) if any(v is not None for v in r)]
    finally: w.close()
    h=[str(v).strip() for v in rows[0]]; data=rows[1:]
    require(len(h)==55 and len(data)==193,"Source dimensions mismatch")
    require(h[0]=="patient_id" and h[1]=="Class" and h[2]=="Age" and h[3]=="Nationality" and h[4]=="Gender" and h[37]==h[45]=="SGOT (AST)","Source column positions mismatch")
    require([i for i,v in enumerate(h) if v=="SGOT (AST)"]==[37,45],"AST exclusions mismatch")
    ids=[r[0] for r in data]
    require(all(v is not None and str(v).strip() for v in ids) and len(set(str(v).strip() for v in ids))==193,"Recorded patient IDs missing or nonunique")
    labels=[str(r[1]).strip().lower() for r in data]
    require(Counter(labels)=={"recovered":100,"deceased":93},"Outcome distribution mismatch")
    y=np.array([p["source"]["outcome_map"][v] for v in labels],int)
    exclude={i-1 for i in p["feature_policy"]["primary"]["excluded_physical_1_indexed"]}
    chosen=[i for i in range(55) if i not in exclude]
    X=pd.DataFrame([[r[i] for i in chosen] for r in data],columns=[h[i] for i in chosen])
    require(X.shape==(193,50) and X.columns.is_unique,"Primary feature count mismatch")
    for c in X:
        if c=="Gender":
            X[c]=X[c].map(lambda v:str(v).strip() if v is not None else None)
        else:
            z=pd.to_numeric(X[c],errors="coerce")
            require(not (X[c].notna() & z.isna()).any() and not np.isinf(z).any(),"Non-numeric or infinite input in an eligible numeric column")
            X[c]=z.astype(float)
    protected={"Gender":np.array([str(r[4]).strip() if r[4] is not None else "" for r in data]),
               "Nationality":np.array([str(r[3]).strip() if r[3] is not None else "" for r in data])}
    # Unique row positions serve as local patient keys; original IDs never exported.
    # Verify exactly one independent recorded identifier per row; not a claim of true identity linkage.
    panels={PRIMARY:X,NOSEX:X.drop(columns="Gender"),DEMO:X[["Age","Gender"]].copy()}
    require([d.shape[1] for d in panels.values()]==[50,49,2],"Panel dimensions mismatch")
    return panels,y,protected

class FitOnlyEncoder:
    """Median, indicator, optional numerical scaling, and training-derived categorical levels."""
    def __init__(self,columns,scale,allowed):
        self.columns=tuple(columns);self.scale=bool(scale);self.allowed=tuple(map(int,allowed));self.ready=False
    def fit(self,X):
        require(not self.ready and tuple(X.columns)==self.columns and tuple(X.index)==self.allowed,"Preprocessing fit origin mismatch")
        self.numeric=[];self.categories={};self.dropped=[]
        for c in self.columns:
            if c=="Gender":
                self.categories[c]=sorted(str(v) for v in X[c].dropna().unique())
            else:
                s=X[c].astype(float)
                if s.isna().all():
                    self.dropped.append(c);continue
                med=float(s.median());v=s.fillna(med).to_numpy(float)
                mu=float(v.mean()) if self.scale else 0.
                sd=float(v.std()) if self.scale else 1.
                if sd==0:sd=1.
                self.numeric.append((c,med,mu,sd))
        self.state=digest({"numeric":self.numeric,"categories":self.categories,"scale":self.scale,"dropped":self.dropped})
        self.ready=True
        return self
    def transform(self,X):
        require(self.ready and tuple(X.columns)==self.columns,"Transform schema mismatch")
        a=[]
        for c,m,mu,sd in self.numeric:
            v=X[c].to_numpy(float);missing=np.isnan(v)
            a.extend([(np.where(missing,m,v)-mu)/sd,missing.astype(float)])
        for c,lev in self.categories.items():
            v=X[c];m=v.isna().to_numpy()
            for l in lev:a.append(v.eq(l).fillna(False).to_numpy(float))
            a.append(m.astype(float))
            a.append((~m & ~v.isin(lev).to_numpy()).astype(float))
        require(a,"No encoded predictors")
        arr=np.column_stack(a)
        require(np.isfinite(arr).all(),"Invalid transformed features")
        return arr

def make_splits(y,p):
    seed=p["split"]["seed"];allidx=np.arange(len(y))
    outer=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
    splits=[];hits=np.zeros(len(y),int)
    for k,(D,T) in enumerate(outer.split(allidx,y),1):
        fi,ci=next(StratifiedShuffleSplit(n_splits=1,test_size=.20,random_state=seed+100*k).split(D,y[D]))
        F,C=D[fi],D[ci];hits[T]+=1
        require(disjoint(F,C,T) and len(F)+len(C)+len(T)==len(y),"Outer partition overlap or loss")
        require(all(len(np.unique(y[r]))==2 for r in (F,C,T)),"Outer class support missing")
        inn=[]
        for f,v in StratifiedKFold(n_splits=3,shuffle=True,random_state=seed+100*k+1).split(F,y[F]):
            A,V=F[f],F[v]
            require(disjoint(A,V,C,T) and set(np.r_[A,V])==set(F),"Inner partition overlap or loss")
            require(len(np.unique(y[A]))==len(np.unique(y[V]))==2,"Inner class support missing")
            inn.append((A,V))
        splits.append((k,F,C,T,inn))
    require(np.all(hits==1),"Every patient must appear in exactly one test fold")
    require(sorted(len(T) for _,_,_,T,_ in splits)==[38,38,39,39,39],"Test sizes mismatch")
    return splits

def model(algorithm,cfg):
    cls={"dummy":DummyClassifier,"logistic":LogisticRegression,"random_forest":RandomForestClassifier,"gradient_boosting":GradientBoostingClassifier}[algorithm]
    return cls(**cfg)
def fit_model(algorithm,cfg,A,y):
    m=model(algorithm,cfg)
    # The pinned E02 solver grid is unchanged; log or fail convergence rather than adjust settings.
    with warnings.catch_warnings():
        warnings.filterwarnings("error",category=ConvergenceWarning)
        warnings.filterwarnings("ignore",category=FutureWarning)
        m.fit(A,y)
    require(list(m.classes_)==[0,1],"Model outcome classes mismatch")
    return m
def predict(m,A):
    p=m.predict_proba(A)[:,1]
    require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"Invalid model probabilities")
    return p
def choose_threshold(y,p):
    candidates=np.unique(np.r_[0.,p,1.])
    values=[]
    for t in candidates:
        q=p>=t
        values.append(q[y==1].mean()-q[y==0].mean())
    best=float(max(values))
    return float(candidates[np.flatnonzero(np.isclose(values,best,rtol=0,atol=1e-12))[-1]])
def ros_origins(F,y,seed):
    counts=np.bincount(y[F],minlength=2)
    extra=int(counts.max()-counts.min())
    low=int(np.argmin(counts))
    added=np.random.default_rng(seed).choice(F[y[F]==low],size=extra,replace=True)
    origin=np.r_[F,added]
    require(set(origin)==set(F) and np.unique(np.bincount(y[origin],minlength=2)).size==1,"ROS origin or balance mismatch")
    return origin

def div(a,b):
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float))
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)

def metric_arrays(y,p,q,W):
    """Weighted metrics for one observed sample or many paired bootstrap replicates.
    Ties aggregated exactly (noninterpolated AP, half-credit AUROC).
    """
    W=np.atleast_2d(W).astype(float,copy=False); y=np.asarray(y,int); p=np.asarray(p,float); q=np.asarray(q,bool)
    order=np.argsort(-p,kind="stable");ps=p[order]
    starts=np.r_[0,1+np.flatnonzero(ps[1:]!=ps[:-1])]
    w=W[:,order];ys=y[order]
    pos=np.add.reduceat(w*ys,starts,axis=1);neg=np.add.reduceat(w*(1-ys),starts,axis=1)
    P=pos.sum(axis=1);N=neg.sum(axis=1)
    cp=np.cumsum(pos,axis=1);cn=np.cumsum(neg,axis=1)
    prec=np.nan_to_num(div(cp,cp+cn),nan=0.)
    ap=div((pos*prec).sum(axis=1),P)
    ap[(P==0)|(N==0)]=np.nan
    auc=div((pos*(N[:,None]-cn+.5*neg)).sum(axis=1),P*N)
    tp=W@(y*q);fp=W@((1-y)*q);tn=N-fp;fn=P-tp
    sens=div(tp,P);spec=div(tn,N)
    return {"raw_AUROC":auc,"raw_AP":ap,"raw_Brier":div(W@((p-y)**2),W.sum(axis=1)),
            "accuracy":div(tp+tn,P+N),"balanced_accuracy":(sens+spec)/2.,
            "sensitivity":sens,"specificity":spec,"precision":div(tp,tp+fp),"f1":div(2*tp,2*tp+fp+fn)}

def calibration(y,p):
    z=logit(np.clip(p,1e-6,1-1e-6))
    if len(np.unique(y))<2:return None,None,"undefined_outcome_support"
    try:
        intercept=brentq(lambda a:float(expit(a+z).sum()-y.sum()),-50.,50.)
    except ValueError:intercept=None
    if np.ptp(z)<1e-9:return intercept,None,"constant_scores_slope_undefined"
    A=np.column_stack([np.ones(len(z)),z])
    def fun(b):
        v=A@b
        return float(np.sum(np.logaddexp(0,v)-y*v)), A.T@(expit(v)-y)
    o=minimize(fun,np.zeros(2),jac=True,method="BFGS",options={"gtol":1e-6,"maxiter":500})
    coef=o.x;fit=expit(A@coef);H=A.T@(A*(fit*(1-fit))[:,None])
    if not np.isfinite(coef).all() or np.max(np.abs(coef))>25 or np.linalg.eigvalsh(H).min()<1e-7 or np.linalg.norm(o.jac)>1e-4:
        return intercept,None,"slope_unstable_or_separated"
    return intercept,float(coef[1]),"descriptive"

def intervals(a,B):
    good=np.asarray(a)[np.isfinite(a)];n=len(good)
    if n<.9*B:return None,None,n
    lo,hi=np.percentile(good,[2.5,97.5])
    return float(lo),float(hi),n

def boot_weights(folds,B,seed):
    rng=np.random.default_rng(seed);n=len(folds);W=np.zeros((B,n),np.int16)
    for k in np.unique(folds):
        ix=np.flatnonzero(folds==k)
        W[:,ix]=rng.multinomial(len(ix),np.repeat(1./len(ix),len(ix)),size=B)
    require((W.sum(axis=1)==n).all(),"Bootstrap row count changed")
    return W

def subgroup_metrics(y,q,W,mask):
    m=mask.astype(float);pos=m*y;neg=m*(1-y)
    den=W@m;P=W@pos;N=W@neg
    tp=W@(pos*q);fp=W@(neg*q);pp=tp+fp
    return {"favorable_rate":div(den-pp,den),"sensitivity":div(tp,P),"specificity":div(N-fp,N),"adverse_count":pp}

def contrast_values(g,r):
    return {"SPD":g["favorable_rate"]-r["favorable_rate"],"DI":div(g["favorable_rate"],r["favorable_rate"]),
            "EOD":g["sensitivity"]-r["sensitivity"]}

def fairness_rows(key,y,q,protected,W,B,threshold,confirm_codes):
    alg,scheme,panel=key;rows=[]
    if alg=="dummy" or panel==DEMO:return rows
    one=np.ones((1,len(y)))
    for attribute,a in protected.items():
        vals=sorted(set(a)-{""})
        obs={}
        for g in vals:
            mask=a==g;n=int(mask.sum());P=int(y[mask].sum());N=n-P
            # Do not share small sensitive cross-tabs; keep only status.
            if min(n,P,N)<5:
                rows.append(dict(record_type="group",algorithm=alg,strategy=scheme,panel=panel,
                                 threshold_kind=threshold,attribute=attribute,group=g,status="SUPPRESSED_SMALL_CELL"))
                continue
            z=subgroup_metrics(y,q,one,mask);zB=subgroup_metrics(y,q,W,mask)
            support=n>=20 and min(P,N)>=10
            obs[g]=(n,P,N,z,zB,support)
            for name in ("favorable_rate","sensitivity","specificity"):
                val=clean_float(z[name][0]);lo,hi,nv=intervals(zB[name],B) if support else (None,None,0)
                rows.append(dict(record_type="group",algorithm=alg,strategy=scheme,panel=panel,threshold_kind=threshold,
                                 attribute=attribute,group=g,rows=n,positive=P,negative=N,metric=name,estimate=val,
                                 lower_95=lo,upper_95=hi,valid_replicates=nv,
                                 status="DESCRIPTIVE_INTERVAL" if support and nv>=.9*B else "LOW_SUPPORT_OR_UNDEFINED"))
        ref={"Gender":"M","Nationality":"S"}[attribute]
        if not confirm_codes or ref not in obs:
            rows.append(dict(record_type="contrast",algorithm=alg,strategy=scheme,panel=panel,threshold_kind=threshold,
                             attribute=attribute,status="REFERENCE_CODE_UNCONFIRMED_OR_SUPPRESSED"))
            continue
        for g,(n,P,N,z,zB,support) in obs.items():
            if g==ref:continue
            nr,Pr,Nr,r,rB,sr=obs[ref]
            both_no_adverse=(z["adverse_count"][0]==0 and r["adverse_count"][0]==0)
            values=contrast_values(z,r);bs=contrast_values(zB,rB)
            for name,val in values.items():
                st="DEGENERATE_NO_ADVERSE_PREDICTIONS" if both_no_adverse else "DESCRIPTIVE_INTERVAL"
                if not(support and sr):st="LOW_SUPPORT"
                lo,hi,nv=intervals(bs[name],B) if st=="DESCRIPTIVE_INTERVAL" else (None,None,0)
                if st=="DESCRIPTIVE_INTERVAL" and nv<.9*B:st="UNDEFINED_OR_TOO_FEW_VALID"
                rows.append(dict(record_type="contrast",algorithm=alg,strategy=scheme,panel=panel,threshold_kind=threshold,
                                 attribute=attribute,group=g,reference=ref,rows=n,positive=P,negative=N,
                                 reference_rows=nr,reference_positive=Pr,reference_negative=Nr,metric=name,
                                 estimate=clean_float(val[0]),lower_95=lo,upper_95=hi,valid_replicates=nv,
                                 both_groups_no_adverse_predictions=both_no_adverse,status=st))
    return rows

def fairness_sensitivity_rows(y,full,reduced,protected,W,B,threshold,confirm_codes):
    if not confirm_codes:return []
    rows=[];one=np.ones((1,len(y)))
    for attribute,a in protected.items():
        ref={"Gender":"M","Nationality":"S"}[attribute]
        for g in sorted(set(a)-{ref,""}):
            mg=a==g;mr=a==ref
            ns=[int(m.sum()) for m in (mg,mr)]
            ps=[int(y[m].sum()) for m in (mg,mr)]
            neg=[n-p for n,p in zip(ns,ps)]
            if min(ns+ps+neg)<5:continue
            support=min(ns)>=20 and min(ps+neg)>=10
            fG=subgroup_metrics(y,full,one,mg);fR=subgroup_metrics(y,full,one,mr)
            rG=subgroup_metrics(y,reduced,one,mg);rR=subgroup_metrics(y,reduced,one,mr)
            prev=contrast_values(fG,fR);new=contrast_values(rG,rR)
            pB=contrast_values(subgroup_metrics(y,full,W,mg),subgroup_metrics(y,full,W,mr))
            nB=contrast_values(subgroup_metrics(y,reduced,W,mg),subgroup_metrics(y,reduced,W,mr))
            degeneracy=(fG["adverse_count"][0]==fR["adverse_count"][0]==0 or rG["adverse_count"][0]==rR["adverse_count"][0]==0)
            for metric in ("SPD","EOD","DI"):
                center=1. if metric=="DI" else 0.
                delta=new[metric][0]-prev[metric][0]
                distance=abs(new[metric][0]-center)-abs(prev[metric][0]-center)
                stat="LOW_SUPPORT" if not support else ("DEGENERATE_WITH_OR_WITHOUT_GENDER" if degeneracy else "DESCRIPTIVE_INTERVAL")
                if stat=="DESCRIPTIVE_INTERVAL":
                    lo,hi,nv=intervals(nB[metric]-pB[metric],B)
                    dl,du,nd=intervals(np.abs(nB[metric]-center)-np.abs(pB[metric]-center),B)
                    if nv<.9*B:stat="UNDEFINED_OR_TOO_FEW_VALID"
                else:lo=hi=dl=du=None;nv=nd=0
                rows.append(dict(record_type="paired_gender_exclusion",algorithm="logistic",strategy="none",panel=NOSEX,
                                 threshold_kind=threshold,attribute=attribute,group=g,reference=ref,metric=metric,
                                 estimate=clean_float(delta),lower_95=lo,upper_95=hi,valid_replicates=nv,
                                 delta_absolute_distance_from_parity=clean_float(distance),distance_lower_95=dl,distance_upper_95=du,
                                 distance_valid_replicates=nd,status=stat))
    return rows

def execute(p,panels,y,protected,splits,share,private,source_info,confirm_codes,B=2000):
    seed=p["split"]["seed"];n=len(y); grids=p["model_grids"]
    audit=[];support=[];selected=[];inner_scores=[];per_fold=[];folds=np.zeros(n,int);oof={}
    private_roles=[];fit_count=0;inner_count=0
    main_variants=[(a,"none",PRIMARY) for a in ALGORITHMS]+[(a,"ROS",PRIMARY) for a in LEARNERS]+[("logistic","none",NOSEX),("logistic","none",DEMO)]
    for key in main_variants:oof[key]={"p":np.full(n,np.nan),"thr":np.full(n,np.nan)}
    def add_support(k,scope,role,idx):
        support.append(dict(fold=k,scope=scope,role=role,rows=len(idx),positive=int(y[idx].sum()),negative=int(len(idx)-y[idx].sum()),unique_recorded_patients=len(set(idx))))
        private_roles.extend({"fold":k,"scope":scope,"role":role,"row_position":int(j)} for j in idx)
    def encode(k,scope,panel,algorithm,A,others):
        X=panels[panel]
        require(disjoint(A,*others),"Preprocessing overlap")
        enc=FitOnlyEncoder(X.columns,algorithm=="logistic",A).fit(X.iloc[A])
        matrices=[enc.transform(X.iloc[i]) for i in [A,*others]]
        return enc,matrices
    for k,F,C,T,inn in splits:
        folds[T]=k
        for role,i in (("fit",F),("cal",C),("test",T)):add_support(k,"outer",role,i)
        for j,(A,V) in enumerate(inn,1):
            add_support(k,f"inner_{j}","inner_train",A);add_support(k,f"inner_{j}","inner_valid",V)
        chosen={}
        for alg in ALGORITHMS:
            configs=grids[alg];scores=np.zeros((len(configs),3))
            for j,(A,V) in enumerate(inn,1):
                enc,(XA,XV)=encode(k,f"inner_{j}",PRIMARY,alg,A,[V])
                for i,cfg in enumerate(configs):
                    m=fit_model(alg,cfg,XA,y[A]);inner_count+=1
                    score=float(average_precision_score(y[V],predict(m,XV)));scores[i,j-1]=score
                    inner_scores.append({"fold":k,"algorithm":alg,"config_index":i,"inner_fold":j,"validation_AP":score,"parameters":json.dumps(cfg,sort_keys=True)})
                audit.append(dict(fold=k,scope=f"inner_{j}",algorithm=alg,panel=PRIMARY,strategy="none",learning_rows=len(A),
                                  classifier_fit_rows=len(A),learn_negative=int((y[A]==0).sum()),learn_positive=int(y[A].sum()),
                                  added_rows=0,encoded_features=XA.shape[1],dropped_all_missing=len(enc.dropped),encoder_state_sha256=enc.state,
                                  heldout_resampled=0,origin_overlap=0,configuration_fits=len(configs),preprocess_fitted_on="inner_train_only"))
            means=scores.mean(axis=1);idx=int(np.argmax(means))
            chosen[alg]=(idx,float(means[idx]),configs[idx])
        for alg,scheme,panel in main_variants:
            key=(alg,scheme,panel);idx,ap,cfg=chosen[alg]
            enc,(XF,XC,XT)=encode(k,"outer_fit",panel,alg,F,[C,T])
            origin=F if scheme=="none" else ros_origins(F,y,seed+100*k+2)
            require(set(origin)==set(F) and disjoint(np.unique(origin),C,T),"Model origin overlaps holdout")
            loc={v:i for i,v in enumerate(F)}
            mapped=np.array([loc[v] for v in origin])
            m=fit_model(alg,cfg,XF[mapped],y[origin]);fit_count+=1
            pc=predict(m,XC);pt=predict(m,XT)
            # Exact locked fallback: C has <30 of at least one class.
            require(np.bincount(y[C],minlength=2).min()<30,"Unexpected eligibility for sigmoid calibration; do not alter protocol")
            th=choose_threshold(y[C],pc)
            oof[key]["p"][T]=pt;oof[key]["thr"][T]=th
            selected.append(dict(fold=k,algorithm=alg,strategy=scheme,panel=panel,selected_index=idx,
                                 natural_primary_mean_inner_AP=ap,parameter_source="natural_primary_inner_AP",
                                 parameters=json.dumps(cfg,sort_keys=True),calibration="NOT_CALIBRATED_SMALL_C",youden_threshold=th,
                                 fit_rows=len(F),cal_rows=len(C),test_rows=len(T)))
            audit.append(dict(fold=k,scope="outer_fit",algorithm=alg,panel=panel,strategy=scheme,learning_rows=len(F),
                              classifier_fit_rows=len(origin),learn_negative=int((y[origin]==0).sum()),learn_positive=int(y[origin].sum()),
                              added_rows=len(origin)-len(F),encoded_features=XF.shape[1],dropped_all_missing=len(enc.dropped),
                              encoder_state_sha256=enc.state,heldout_resampled=0,origin_overlap=0,configuration_fits=1,
                              preprocess_fitted_on="unresampled_outer_fit_only"))
            for threshold,t in zip(THRESHOLDS,(.5,th)):
                q=pt>=t;yt=y[T];z=metric_arrays(yt,pt,q,np.ones((1,len(T))))
                tp=int(((yt==1)&q).sum());fp=int(((yt==0)&q).sum());tn=int(((yt==0)&~q).sum());fn=int(((yt==1)&~q).sum())
                per_fold.append(dict(fold=k,algorithm=alg,strategy=scheme,panel=panel,threshold_kind=threshold,threshold=t,test_rows=len(T),positive=int(y[T].sum()),tp=tp,fp=fp,tn=tn,fn=fn,
                                     **{a:clean_float(b[0]) for a,b in z.items()}))
        print(f"[LOCAL] outer fold {k}/5 completed; no test-based model selection.",flush=True)
    require(inner_count==p["expected_fit_counts"]["inner_natural_fits"] and fit_count==p["expected_fit_counts"]["total_final_models"],"Fit counts mismatch")
    require((folds>0).all() and all(np.isfinite(v["p"]).all() and np.isfinite(v["thr"]).all() for v in oof.values()),"Missing cross-fitted predictions")
    W=boot_weights(folds,B,seed+9000);one=np.ones((1,n))
    est={};bs={};pooled=[];matched=[];fair=[]
    for key in main_variants:
        alg,scheme,panel=key;v=oof[key]
        cint,cslope,cstat=calibration(y,v["p"])
        for threshold,t in zip(THRESHOLDS,(.5,v["thr"])):
            q=v["p"]>=t
            point=metric_arrays(y,v["p"],q,one)
            boot=metric_arrays(y,v["p"],q,W)
            # Discrimination and Brier independent of threshold; retain both rows and explicitly tag.
            est[(key,threshold)]=point;bs[(key,threshold)]=boot
            for metric in METRICS:
                lo,hi,valid=intervals(boot[metric],B)
                pooled.append(dict(algorithm=alg,strategy=scheme,panel=panel,threshold_kind=threshold,metric=metric,
                                   estimate=clean_float(point[metric][0]),lower_95=lo,upper_95=hi,valid_replicates=valid,requested_replicates=B,
                                   test_rows=n,positive=int(y.sum()),scope="cross_fitted_conditional_descriptive"))
            for metric,val in (("calibration_intercept",cint),("calibration_slope",cslope)):
                pooled.append(dict(algorithm=alg,strategy=scheme,panel=panel,threshold_kind=threshold,metric=metric,estimate=val,
                                   lower_95=None,upper_95=None,valid_replicates=0,requested_replicates=0,test_rows=n,positive=int(y.sum()),
                                   scope=cstat))
            fair+=fairness_rows(key,y,q,protected,W,B,threshold,confirm_codes)
    full=oof[("logistic","none",PRIMARY)]; reduced=oof[("logistic","none",NOSEX)]
    for threshold in THRESHOLDS:
        t1=.5 if threshold=="fixed_0.5" else full["thr"]
        t2=.5 if threshold=="fixed_0.5" else reduced["thr"]
        fair+=fairness_sensitivity_rows(y,full["p"]>=t1,reduced["p"]>=t2,protected,W,B,threshold,confirm_codes)
    pairs=[("natural_vs_dummy",(a,"none",PRIMARY),("dummy","none",PRIMARY)) for a in LEARNERS]
    pairs += [("natural_vs_logistic",(a,"none",PRIMARY),("logistic","none",PRIMARY)) for a in ("random_forest","gradient_boosting")]
    pairs += [("ROS_vs_natural",(a,"ROS",PRIMARY),(a,"none",PRIMARY)) for a in LEARNERS]
    pairs += [("panel_sensitivity",("logistic","none",panel),("logistic","none",PRIMARY)) for panel in (NOSEX,DEMO)]
    for family,candidate,reference in pairs:
        for threshold in THRESHOLDS:
            for metric in METRICS:
                if family.startswith("natural_vs") and metric!="raw_AP":continue
                a=est[(candidate,threshold)][metric][0];b=est[(reference,threshold)][metric][0]
                diff=bs[(candidate,threshold)][metric]-bs[(reference,threshold)][metric]
                lo,hi,valid=intervals(diff,B)
                matched.append(dict(family=family,candidate="|".join(candidate),reference="|".join(reference),threshold_kind=threshold,metric=metric,
                                    candidate_value=clean_float(a),reference_value=clean_float(b),delta_candidate_minus_reference=clean_float(a-b),
                                    lower_95=lo,upper_95=hi,valid_replicates=valid,requested_replicates=B,scope="paired_within_fold_conditional"))
    write_json(share/"01_Local_Protocol_and_Source_Check.json",source_info)
    write_csv(share/"02_Local_Split_Support.csv",support)
    write_csv(share/"03_Local_Preprocessing_and_Resampling_Audit.csv",audit)
    write_csv(share/"04_Local_Selected_Configurations.csv",selected)
    write_csv(share/"05_Local_Performance_Per_Fold.csv",per_fold)
    write_csv(share/"06_Local_Cross_Fitted_Performance_and_Intervals.csv",pooled)
    write_csv(share/"07_Local_Matched_Contrasts.csv",matched)
    write_csv(share/"08_Local_Subgroup_Audit.csv",fair)
    write_csv(share/"10_Local_Inner_Selection.csv",inner_scores)
    write_csv(private/"fold_roles_row_position_ONLY.csv",private_roles)
    # No original patient IDs, raw clinical features or models are written.
    private_pred=[]
    for key in main_variants:
        for j in range(n):
            private_pred.append(dict(row_position=j,fold=int(folds[j]),algorithm=key[0],strategy=key[1],panel=key[2],
                                     outcome=int(y[j]),raw_probability=float(oof[key]["p"][j]),youden_threshold=float(oof[key]["thr"][j])))
    write_csv(private/"cross_fitted_predictions_PRIVATE.csv",private_pred)
    return {"status":"LOCAL_VERIFICATION_COMPLETED","verification_only":True,"source_role":"SECONDARY_RETROSPECTIVE_LOCAL_VERIFICATION",
            "rows":n,"outer_folds":len(splits),"inner_fits":inner_count,"final_models":fit_count,"OOF_model_records":len(private_pred),
            "preprocessing_audit_rows":len(audit),"heldout_resampled_rows":sum(q["heldout_resampled"] for q in audit),"origin_overlap_rows":sum(q["origin_overlap"] for q in audit),
            "bootstrap_replicates":B,"calibration":"NOT_CALIBRATED_SMALL_C","group_reference_codes_confirmed":bool(confirm_codes),
            "metric_rows":len(pooled),"matched_contrasts":len(matched),"subgroup_report_rows":len(fair),
            "public_release_authorized":False,"primary_experiments_modified":False,"notes":["Local verification only, not independent external model validation.",
              "Selected cohort; not a prospective prediction or mortality population estimate.","Source study documented IRB HAP-02-T-067 approval 536; investigator-confirmed secondary use; no independently verified consent waiver or public release.",
              "Bootstrap conditional on the existing fitted models, not training variability; no formal p-values.",
              "AST fields excluded; laboratory timing relative to endpoint not verified.","Do not upload PRIVATE_DO_NOT_UPLOAD."]}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project",default=str(PROJECT))
    ap.add_argument("--protocol",default=str(Path(__file__).resolve().parent/PROTOCOL_NAME))
    ap.add_argument("--source",help="Optional alternate path to the EXACT original workbook")
    ap.add_argument("--results",help="Optional existing output parent")
    ap.add_argument("--confirm-authorized",action="store_true",help="Investigator confirms permitted secondary research use. Does NOT authorise public release.")
    ap.add_argument("--confirm-group-codes",action="store_true",help="Confirm M/F are male/female and S/NS are Saudi/non-Saudi; M and S references. Without this, group rates only.")
    ap.add_argument("--preflight-only",action="store_true",help="Verify original source, protocol, and splits without training or scoring")
    args=ap.parse_args()
    project=Path(args.project);path=Path(args.protocol)
    results=Path(args.results) if args.results else project/"Results"
    require(results.is_dir(),"Results directory not found")
    out=results/("09_Local_Verification_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    share=out/"Share_Reports";private=out/"PRIVATE_DO_NOT_UPLOAD";share.mkdir(parents=True);private.mkdir()
    summary={"status":"LOCAL_BLOCKED","verification_only":True,"primary_experiments_modified":False}
    try:
        p=load_protocol(path)
        require(args.preflight_only or args.confirm_authorized,"Secondary use confirmation required; run only when investigator confirms")
        source=Path(args.source) if args.source else project/p["source"]["relative_path"]
        panels,y,protected=load_source(source,p);splits=make_splits(y,p)
        info={"protocol_id":p["protocol_id"],"protocol_sha256":sha(path),"source_sha256":sha(source),
              "script_sha256":sha(Path(__file__)),"rows":len(y),"columns":55,"positive":int(y.sum()),"negative":int(len(y)-y.sum()),
              "eligible_panel_counts":{k:v.shape[1] for k,v in panels.items()},
              "original_study_doi":"10.1166/mex.2022.2168","documented_IRB":"HAP-02-T-067","approval":"536",
              "secondary_use":"INVESTIGATOR_CONFIRMED" if args.confirm_authorized else "PREFLIGHT_ONLY",
              "public_release":"NOT_AUTHORIZED_BY_THIS_RUN","group_reference_codes_confirmed":args.confirm_group_codes,
              "source_role":"SECONDARY_RETROSPECTIVE_LOCAL_VERIFICATION","environment":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"scikit-learn":sklearn.__version__,"scipy":scipy.__version__,"openpyxl":openpyxl.__version__}}
        if args.preflight_only:
            write_json(share/"01_Local_Protocol_and_Source_Check.json",info)
            summary.update(status="LOCAL_PREFLIGHT_PASSED",rows=len(y),outer_folds=5,model_training=False)
        else:
            if args.confirm_group_codes:
                require(set(protected["Gender"])=={"M","F"} and set(protected["Nationality"])=={"S","NS"},"Confirmed group code values differ from workbook")
            summary=execute(p,panels,y,protected,splits,share,private,info,args.confirm_group_codes)
            require(sha(source)==SOURCE_SHA and sha(path)==PROTOCOL_SHA,"Source or protocol changed during execution")
            summary.update(source_and_protocol_reverified=True,protocol_sha256=PROTOCOL_SHA,script_sha256=info["script_sha256"])
    except Exception as exc:
        # Custom preflight messages are safe; sklearn/third-party exceptions might contain data.
        # Keep detailed error locally; share only type and failure status.
        (private/"error_LOCAL_ONLY.txt").write_text(f"{type(exc).__name__}: {exc}\n",encoding="utf-8")
        print("[BLOCKED]",type(exc).__name__,"See PRIVATE_DO_NOT_UPLOAD/error_LOCAL_ONLY.txt.",flush=True)
        summary.update(status="LOCAL_BLOCKED",error_type=type(exc).__name__)
    write_json(share/"09_Local_Summary.json",summary)
    print(f"[{summary['status']}] {out}\nUpload ONLY Share_Reports after reviewing it. No participant-level upload.",flush=True)
    return int(summary["status"] not in ("LOCAL_VERIFICATION_COMPLETED","LOCAL_PREFLIGHT_PASSED"))

if __name__=="__main__":raise SystemExit(main())
