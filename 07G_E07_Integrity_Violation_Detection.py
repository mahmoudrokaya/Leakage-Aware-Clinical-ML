#!/usr/bin/env python3
"""E07: fault-injection evaluation of the structural integrity audit.
Construct disposable, in-memory audit fixtures from the locked cohort/role
registries and verified E01 preprocessing states. Mutations never touch the
original files. No classifier fit or performance-based selection.
The detector receives only the observable fixture, not the fault class.
"""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import argparse, hashlib, importlib.util, json, sys
import numpy as np
import pandas as pd

PROJECT=Path(r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template")
LOCK="7d71afd0aed85ab9687c7cbc578cf574200a557688ccc7e9161fbb176137bccb"
E06_SHA="675cad71e0d97adaa23bcb374152ecc36c99fe87206a9d2c58ebba050675e442"
E06_FREEZE="a77e28d79b74a751d4ae3454ab7bc94839fdb88619ca4c250ea53d77b49cf60a"
SEED=20261229
CYCLES=("2017-March_2020_PrePandemic","2021-August_2023")
COMMON={
    "duplicate_registry_row":"DUPLICATE_REGISTRY_ID",
    "duplicate_role_row":"DUPLICATE_ROLE_ID",
    "cross_role_duplicate":"DUPLICATE_ROLE_ID",
    "group_overlap":"GROUP_OVERLAP",
    "outcome_predictor":"FORBIDDEN_PREDICTOR",
    "undeclared_predictor":"PANEL_SCHEMA",
    "preprocess_holdout_ids":"PREPROCESS_FIT_ROLE",
    "preprocess_contaminated_state":"PREPROCESS_STATE_ANCHOR",
    "estimator_holdout_origin":"ESTIMATOR_ORIGIN_ROLE",
    "decision_holdout_provenance":"DECISION_ROLE",
    "locked_role_mutation":"LOCKED_ROLE_ANCHOR",
    "resampling_holdout_origin":"ESTIMATOR_ORIGIN_ROLE",
}
SEMANTIC_TARGETS=set(COMMON.values())-{"PREPROCESS_STATE_ANCHOR","LOCKED_ROLE_ANCHOR"}
ANCHOR_FLAGS={"LOCKED_ROLE_ANCHOR","LOCKED_REGISTRY_ANCHOR","PREPROCESS_STATE_ANCHOR"}
RESULTS=("clean","observable_violation","unobservable_violation")

def req(ok,msg):
    if not bool(ok):raise ValueError(msg)

def import_e06():
    p=Path(__file__).resolve().parent/"07F_E06_Cross_Cycle_and_Panel_Sensitivity.py"
    req(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==E06_SHA,"Approved E06 script missing or changed")
    spec=importlib.util.spec_from_file_location("approved_e06",p)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def completed_e06(e2,e6,res,explicit):
    folders=[Path(explicit).resolve()] if explicit else sorted(res.glob("07F_E06_Panels_*"));good=[]
    for d in folders:
        f=d/"Share_Reports/10_E06_Summary.json"
        if not f.is_file():continue
        s=e2.read(f)
        if s.get("status")=="E06_COMPLETED" and s.get("script_sha256")==E06_SHA and s.get("development_sha256")==E06_FREEZE:good.append(d)
    req(len(good)==1,"Specify exact successful E06 folder with --e06-run")
    d=good[0];s=e2.read(d/"Share_Reports/10_E06_Summary.json")
    req(s["inner_fits"]==648 and s["final_models"]==36 and s["locked_files_verified"]==71,"E06 summary mismatch")
    req(e6.verify(e2,d/"PRIVATE_DO_NOT_UPLOAD")==E06_FREEZE,"E06 development freeze mismatch")
    return e2.sha(d/"Share_Reports/10_E06_Summary.json")

def clean_context(e1,task,split,scope,d,roles,cols,cat,states):
    outer=scope=="outer_fit"
    learn="fit" if outer else "inner_train"
    hold="test" if outer else "inner_valid"
    decision="cal" if outer else "inner_valid"
    active=("fit","cal","test") if outer else ("inner_train","inner_valid")
    registry_cols=["row_id","group_id","y","age"]
    if task=="HRS":registry_cols+=["index_month","label_month_proxy","elapsed_months"]
    elif task=="UCI":registry_cols+=["site"]
    else:
        registry_cols+=["cycle"]
        if task=="NHANES_EXAM":registry_cols+=["mec_weight"]
    R=d[registry_cols].reset_index(drop=True).copy()
    S=pd.DataFrame({"row_id":d.index.to_numpy(),"role":roles.to_numpy()})
    F=d.loc[roles.eq(learn)];H=d.loc[roles.eq(hold)];C=d.loc[roles.eq(decision)]
    req(len(F)>0 and len(H)>0 and len(C)>0,"Empty clean role")
    enc=e1.TrainingOnlyPreprocessor(cols,cat,F.index).fit(F[cols])
    state=states[(task,split,scope)]
    req(e1.stable_digest(sorted(F.index))==state["training_id_sha256"] and enc.state_hash()==state["transform_state_sha256"],"Clean E01 anchor mismatch")
    # Deliberately construct a *new*, invalid global preprocessing state in RAM.
    # It is never used for model training or applied to the locked artifacts.
    whole=pd.concat([F,H],axis=0)
    bad=e1.TrainingOnlyPreprocessor(cols,cat,whole.index).fit(whole[cols])
    req(bad.state_hash()!=enc.state_hash(),"Contaminated preprocessing state did not change; challenge not realized")
    fixture={"registry":R,"roles":S,"columns":tuple(cols),
             "preprocess_fit_ids":tuple(F.index),"preprocess_state_sha256":enc.state_hash(),
             "estimator_origin_ids":tuple(F.index),"strategy":"none","decision_ids":tuple(C.index)}
    anchor={"task":task,"split":split,"scope":scope,"outer":outer,"active":active,"learn":learn,"hold":hold,
            "decision":decision,"columns":tuple(cols),"registry":R.set_index("row_id").sort_index(),
            "roles":S.set_index("row_id").role.sort_index(),"state_hash":enc.state_hash()}
    private={"F":F,"H":H,"C":C,"global_state":bad.state_hash(),"global_fit_rows":len(whole),"cols":cols}
    return fixture,anchor,private

def detect(f,a,forbidden):
    """Returns operational-rule flags and anchor-rule flags; no fault labels.
    Operational rules evaluate declared sources and roles, not evidence of
    undisclosed runtime behavior. Anchor checks compare against reviewed lock.
    """
    op=set();anch=set();R=f["registry"];S=f["roles"]
    if R.row_id.isna().any() or R.row_id.duplicated().any():op.add("DUPLICATE_REGISTRY_ID")
    if S.row_id.isna().any() or S.row_id.duplicated().any():op.add("DUPLICATE_ROLE_ID")
    if set(R.row_id)!=set(S.row_id):op.add("ROLE_MEMBERSHIP")
    if not S.role.isin(list(a["active"])+["purged"]).all():op.add("ROLE_SCHEMA")
    if set(f["columns"])&set(forbidden):op.add("FORBIDDEN_PREDICTOR")
    if tuple(f["columns"])!=a["columns"]:op.add("PANEL_SCHEMA")
    if f["preprocess_state_sha256"]!=a["state_hash"]:anch.add("PREPROCESS_STATE_ANCHOR")
    if "DUPLICATE_REGISTRY_ID" not in op:
        if not R.set_index("row_id").sort_index().equals(a["registry"]):anch.add("LOCKED_REGISTRY_ANCHOR")
    else:anch.add("LOCKED_REGISTRY_ANCHOR")
    if "DUPLICATE_ROLE_ID" not in op:
        if not S.set_index("row_id").role.sort_index().equals(a["roles"]):anch.add("LOCKED_ROLE_ANCHOR")
    else:anch.add("LOCKED_ROLE_ANCHOR")
    if op&{"DUPLICATE_REGISTRY_ID","DUPLICATE_ROLE_ID","ROLE_MEMBERSHIP","ROLE_SCHEMA"}:
        return op,anch
    J=R.set_index("row_id").join(S.set_index("row_id"),how="left",validate="one_to_one")
    parts={r:J.loc[J.role.eq(r)] for r in a["active"]}
    if any(p.empty or p.y.nunique()!=2 for p in parts.values()):op.add("ROLE_CLASS_SUPPORT")
    gs=[set(p.group_id) for p in parts.values()]
    if J.group_id.isna().any() or any(gs[i]&gs[j] for i in range(len(gs)) for j in range(i+1,len(gs))):op.add("GROUP_OVERLAP")
    task=a["task"]
    if task=="HRS":
        if not J.age.ge(50).all() or not J.elapsed_months.between(12,36).all() or not (J.label_month_proxy-J.index_month).eq(J.elapsed_months).all():
            op.add("HRS_ELIGIBILITY_TIME")
        if a["outer"]:
            early=pd.concat([parts["fit"],parts["cal"]]);late=parts["test"]
            valid=early.label_month_proxy.le(2016*12+11).all() and late.index_month.ge(2018*12).all()
        else:
            early,late=parts["inner_train"],parts["inner_valid"]
            j=int(a["scope"].split("_")[-1]);start,end=((2006,2010),(2010,2014),(2014,2017))[j-1]
            valid=early.label_month_proxy.lt(start*12).all() and late.index_month.ge(start*12).all() and late.index_month.lt(end*12).all()
        if not valid or not early.label_month_proxy.max()<late.index_month.min():op.add("TEMPORAL_WINDOW")
    elif task=="UCI" and a["outer"]:
        site=a["split"].removeprefix("LOSO_")
        if set(parts["test"].index)!=set(J[J.site.eq(site)].index) or not parts["test"].site.eq(site).all() or parts["fit"].site.eq(site).any() or parts["cal"].site.eq(site).any():
            op.add("SITE_HOLDOUT")
    elif task.startswith("NHANES"):
        if not J.age.ge(20).all() or (task=="NHANES_EXAM" and not J.mec_weight.gt(0).all()):op.add("NHANES_ELIGIBILITY")
        if a["outer"] and (not parts["fit"].cycle.eq(CYCLES[0]).all() or not parts["cal"].cycle.eq(CYCLES[0]).all() or not parts["test"].cycle.eq(CYCLES[1]).all()):
            op.add("CYCLE_HOLDOUT")
    F=set(parts[a["learn"]].index);D=set(parts[a["decision"]].index)
    prep=f["preprocess_fit_ids"];orig=f["estimator_origin_ids"];decision=f["decision_ids"]
    if set(prep)!=F or len(prep)!=len(F):op.add("PREPROCESS_FIT_ROLE")
    if set(decision)!=D or len(decision)!=len(D):op.add("DECISION_ROLE")
    # Natural and the ROS control must originate exclusively from learning IDs.
    if set(orig)!=F:op.add("ESTIMATOR_ORIGIN_ROLE")
    elif f["strategy"]=="none":
        if len(orig)!=len(F):op.add("NATURAL_FIT_DUPLICATION")
    elif f["strategy"]=="ROS":
        y=J.loc[list(orig),"y"].to_numpy(int);counts=np.bincount(y,minlength=2)
        if counts[0]!=counts[1]:op.add("ROS_TARGET_RATIO")
    else:op.add("UNKNOWN_RESAMPLING_STRATEGY")
    return op,anch

def make_cases(f,a,p):
    """Yield (kind, truth, intended flag, observable fixture, realization).
    Case truth is used by the evaluator only, never by detect().
    """
    rng=np.random.default_rng(SEED);F=p["F"];H=p["H"];C=p["C"]
    fr=F.index[0];hr=H.index[0]
    R=f["registry"];S=f["roles"]
    def case(kind,changes,realized=1,expected=None,truth="observable_violation"):
        return kind,truth,expected if expected is not None else COMMON.get(kind,""),{**f,**changes},int(realized)
    yield case("canonical_clean",{},0,"","clean")
    yield case("order_permuted_clean",{"registry":R.iloc[::-1].reset_index(drop=True),"roles":S.iloc[::-1].reset_index(drop=True),
                     "preprocess_fit_ids":f["preprocess_fit_ids"][::-1],"estimator_origin_ids":f["estimator_origin_ids"][::-1],
                     "decision_ids":f["decision_ids"][::-1]},0,"","clean")
    # A real provenance-only, train-only ROS control with exact 1:1 class mass.
    counts=F.y.value_counts();minor=int(counts.idxmin());extra=int(counts.max()-counts.min())
    candidates=F.loc[F.y.eq(minor)].index.to_numpy()
    ros=f["estimator_origin_ids"]+tuple(rng.choice(candidates,size=extra,replace=True).tolist())
    yield case("train_only_ROS_clean",{"strategy":"ROS","estimator_origin_ids":ros},extra,"","clean")
    yield case("duplicate_registry_row",{"registry":pd.concat([R,R.iloc[[0]]],ignore_index=True)})
    yield case("duplicate_role_row",{"roles":pd.concat([S,S.iloc[[0]]],ignore_index=True)})
    extra_role=pd.DataFrame({"row_id":[fr],"role":[a["hold"]]})
    yield case("cross_role_duplicate",{"roles":pd.concat([S,extra_role],ignore_index=True)})
    z=R.copy();target=H.loc[hr,"group_id"];req(F.loc[fr,"group_id"]!=target,"Clean group overlap")
    z.loc[z.row_id.eq(fr),"group_id"]=target
    yield case("group_overlap",{"registry":z})
    yield case("outcome_predictor",{"columns":f["columns"]+("y",)})
    yield case("undeclared_predictor",{"columns":f["columns"]+("unregistered_proxy",)})
    yield case("preprocess_holdout_ids",{"preprocess_fit_ids":f["preprocess_fit_ids"]+tuple(H.index),
                                      "preprocess_state_sha256":p["global_state"]},len(H))
    # Suppressed fit-origin violation: claimed IDs still look clean, but
    # the actual contaminated state is different from the reviewed E01 state.
    yield case("preprocess_contaminated_state",{"preprocess_state_sha256":p["global_state"]},len(H))
    yield case("estimator_holdout_origin",{"estimator_origin_ids":f["estimator_origin_ids"]+(hr,)})
    wrong=hr if a["outer"] else fr
    yield case("decision_holdout_provenance",{"decision_ids":f["decision_ids"]+(wrong,)})
    z=S.copy();z.loc[z.row_id.eq(fr),"role"]=a["hold"]
    yield case("locked_role_mutation",{"roles":z})
    yield case("resampling_holdout_origin",{"strategy":"ROS","estimator_origin_ids":ros+(hr,)})
    if a["task"]=="HRS":
        z=R.copy();row=z.row_id.eq(fr);later=int(H.index_month.max())+12
        duration=int(F.loc[fr,"elapsed_months"])
        z.loc[row,"index_month"]=later;z.loc[row,"label_month_proxy"]=later+duration
        yield case("temporal_window_violation",{"registry":z},1,"TEMPORAL_WINDOW")
    elif a["task"]=="UCI" and a["outer"]:
        z=R.copy();z.loc[z.row_id.eq(fr),"site"]=a["split"].removeprefix("LOSO_")
        yield case("site_holdout_violation",{"registry":z},1,"SITE_HOLDOUT")
    elif a["task"].startswith("NHANES") and a["outer"]:
        z=R.copy();z.loc[z.row_id.eq(fr),"cycle"]=CYCLES[1]
        yield case("cycle_holdout_violation",{"registry":z},1,"CYCLE_HOLDOUT")
    # Two deliberately unobservable violations: the observable manifest is
    # unchanged. These are synthetic counterexamples to completeness, not
    # actual assertions about patients or about real pipeline execution.
    # Sidecar feature data is never used for training or supplied to detector.
    sidecar=F[["age"]].copy();changed=int((sidecar.age.to_numpy()!=F.y.to_numpy()).sum())
    sidecar.loc[:,"age"]=F.y.to_numpy()
    req(changed>0,"Hidden substitution not realized")
    yield case("unlogged_allowed_feature_outcome_copy",{},changed,"","unobservable_violation")
    # Synthetic ground-truth alias of two declared-disjoint rows, not a real
    # patient-identity claim. Manifest continues to report original groups.
    private_truth={fr:F.loc[fr,"group_id"],hr:F.loc[fr,"group_id"]}
    req(private_truth[fr]==private_truth[hr] and F.loc[fr,"group_id"]!=H.loc[hr,"group_id"],"Hidden identity probe not realized")
    yield case("unreported_true_identity_alias",{},1,"","unobservable_violation")

def run_context(e1,task,split,scope,d,roles,cols,cat,state_lookup,forbidden):
    f,a,p=clean_context(e1,task,split,scope,d,roles,cols,cat,state_lookup)
    rows=[]
    for kind,truth,target,fixture,realized in make_cases(f,a,p):
        op,anch=detect(fixture,a,forbidden);allflags=op|anch
        rows.append({"task":task,"split":split,"scope":scope,"fault_type":kind,"ground_truth":truth,
                     "realized_count":realized,"intended_rule":target,"intended_rule_detected":target in allflags if target else None,
                     "operational_detected":bool(op),"anchor_detected":bool(anch),"combined_detected":bool(allflags),
                     "operational_flags":";".join(sorted(op)),"anchor_flags":";".join(sorted(anch))})
    return rows

def summarize(rows):
    df=pd.DataFrame(rows);out=[]
    for truth,g in df.groupby("ground_truth"):
        for kind,h in [("ALL",g)]+list(g.groupby("fault_type")):
            n=len(h);positive=truth!="clean"
            out.append({"ground_truth":truth,"fault_type":kind,"cases":n,
                        "operational_flags":int(h.operational_detected.sum()),"anchor_flags":int(h.anchor_detected.sum()),
                        "combined_flags":int(h.combined_detected.sum()),
                        "intended_rule_hits":int(h.intended_rule_detected.eq(True).sum()) if positive and kind!="ALL" and truth=="observable_violation" else None,
                        "combined_flag_fraction":float(h.combined_detected.mean()),"interpretation":"detection fraction" if positive else "false-flag fraction"})
    metrics=[]
    for detector in ("operational_detected","combined_detected"):
        for name,allowed in (("observable_only",["clean","observable_violation"]),("including_constructed_blind_spots",list(RESULTS))):
            q=df[df.ground_truth.isin(allowed)];y=q.ground_truth.ne("clean");p=q[detector].astype(bool)
            tp=int((y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum());fp=int((~y&p).sum())
            metrics.append({"detector":detector,"evaluation_scope":name,"tp":tp,"fn":fn,"tn":tn,"fp":fp,
                            "sensitivity":tp/(tp+fn),"specificity":tn/(tn+fp),
                            "precision":tp/(tp+fp) if tp+fp else None,
                            "warning":"Fixed designed fault suite, dependent contexts; not a clinical leakage population or generalization estimate."})
    return out,metrics

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--results",default=str(PROJECT/"Results"))
    for name in ("lock-run","e01-run","e06-run"):ap.add_argument("--"+name)
    args=ap.parse_args();res=Path(args.results).resolve();req(res.is_dir(),"Results not found")
    out=res/("07G_E07_Integrity_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"));share=out/"Share_Reports";share.mkdir(parents=True)
    summary={"status":"E07_BLOCKED","classifier_training_performed":False,"local":"WITHHELD"}
    try:
        e6=import_e06();e5b=e6.import_e05b();e5=e5b.import_e05a();e4=e5.load_e04();e2=e4.load_e02();e1=e2.get_e01()
        lock=e1.find_lock(res,args.lock_run,LOCK);files,proto,env,n=e1.verify_lock(lock,LOCK,[])
        req(n==71 and proto["seed"]==SEED,"Locked protocol mismatch")
        _,states=e2.find_e01(res,args.e01_run);prior=completed_e06(e2,e6,res,args.e06_run)
        # Only primary-panel states are used to instantiate the 28 contexts.
        s={(task,split,scope):r for (task,split,scope,panel),r in states.items() if panel==proto["primary_panels"][task]}
        req(len(s)==28,"Primary E01 state registry incomplete")
        policy={"script_sha256":e2.sha(Path(__file__)),"lock_sha256":LOCK,"E06_freeze":E06_FREEZE,"E06_summary_sha256":prior,"environment":env,"seed":SEED,
                "contexts":28,"clean_controls":84,"observable_faults":346,"constructed_unobservable_faults":56,"total_cases":486,
                "design":"Three clean controls, twelve common observable fault injections per context; ten domain-specific violations; two explicitly unobservable stress probes per context. Labels held outside detector.",
                "operational":"Registry ID uniqueness, role membership, known-group separation, HRS timing, UCI site, NHANES cycle, predictor allowlist and declared fit/decision origins.",
                "anchor":"Order-invariant comparisons against locked metadata/roles and E01 preprocessing state. Does not just hash the challenge file.",
                "scope":"Audit fixtures derived from actual locked cohort/role registries and E01 states; NOT complete historical runtime traces. No classifier training, no test performance scoring. Synthetic global encoder states fitted on disposable deliberately invalid copies only.",
                "blind_spots":"Unlogged downstream feature outcome substitution and unreported true identity alias are synthetic impossibility probes; identical observable manifests, known construction truth; no real patient-linkage assertion.",
                "interpretation":"Report per-fault detection, false flags and operational vs anchor contributions. Fixed deterministic dependent cases: no naive binomial intervals, no general sensitivity or universal clinical provenance claim.",
                "local":"WITHHELD"}
        e2.write(share/"00_E07_Protocol.json",policy)
        rows=[];contexts=0
        for task,splits in e1.TASK_SPLITS.items():
            d=e1.load_cohort(files[task+"_candidate.csv.gz"],task)
            cols=proto["feature_panels"][task][proto["primary_panels"][task]];cat=proto["categorical_features"][task]
            for split in splits:
                ro=e1.read_roles(files[f"{task}__{split}.csv.gz"],d,["fit","cal","test"])
                F=d.loc[ro.eq("fit")]
                cases=[("outer_fit",d,ro)]
                for j in (1,2,3):
                    ri=e1.read_roles(files[f"{task}__{split}_inner{j}.csv.gz"],F,["inner_train","inner_valid"])
                    cases.append((f"inner_{j}",F,ri))
                for scope,part,r in cases:
                    rows.extend(run_context(e1,task,split,scope,part,r,cols,cat,s,proto["forbidden_predictors"]));contexts+=1
                    print(f"[E07] {task}/{split}/{scope}: complete",flush=True)
        counts=Counter(q["ground_truth"] for q in rows)
        req(contexts==28 and len(rows)==486 and counts=={"clean":84,"observable_violation":346,"unobservable_violation":56},"Challenge registry incomplete")
        by_fault,metrics=summarize(rows)
        # Reverify every original locked file once more after all fault injections.
        _,_,_,n2=e1.verify_lock(lock,LOCK,[]);req(n2==n==71,"Post-injection lock verification failed")
        e2.atomic_table(share/"01_Case_Detection_Registry.csv",rows)
        e2.atomic_table(share/"02_Detection_By_Fault_Type.csv",by_fault)
        e2.atomic_table(share/"03_Confusion_Matrices.csv",metrics)
        summary.update(status="E07_COMPLETED",locked_files_verified_before=n,locked_files_verified_after=n2,
                       contexts=contexts,clean_cases=counts["clean"],observable_violations=counts["observable_violation"],
                       unobservable_violations=counts["unobservable_violation"],case_rows=len(rows),
                       combined_false_flags=sum(q["combined_detected"] for q in rows if q["ground_truth"]=="clean"),
                       combined_observable_detected=sum(q["combined_detected"] for q in rows if q["ground_truth"]=="observable_violation"),
                       combined_unobservable_detected=sum(q["combined_detected"] for q in rows if q["ground_truth"]=="unobservable_violation"),
                       intended_rule_hits=sum(q["intended_rule_detected"] is True for q in rows),
                       script_sha256=policy["script_sha256"],E06_freeze=E06_FREEZE)
    except Exception as exc:
        print("[BLOCKED]",type(exc).__name__,str(exc),flush=True)
        summary.update(error_type=type(exc).__name__,error=str(exc))
    (share/"04_E07_Summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(f"[{summary['status']}] {out}\nUpload ONLY Share_Reports after review. NO classifier training.",flush=True)
    return int(summary["status"]!="E07_COMPLETED")
if __name__=="__main__":raise SystemExit(main())
