#!/usr/bin/env python3
"""Phase 08: read-only consolidation of the exact reviewed aggregate reports.
No model training, no raw participant records, no new hypothesis tests, no
test-driven model selection. SHA-256 pins identify the reviewed report bytes,
not proof of clinical provenance or an independent runtime audit.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, os
import pandas as pd

PROJECT=Path(r"D:\48\481\New Papers\Enhancing Fidelity_KSII_Transaction-Rejected\KSII_TIIS_Word_Template")
PINS = {
  "LOCK/01_Lock_Checks.csv": "a0ca03386b9322b6e737ffde2109d3587c935661ea8de0d543d14c86acbf1b1f",
  "LOCK/02_Experimental_Protocol.json": "c97650ad5fdbb792ed1ad674f774d939cf53d7bd6eade5b537662345f663b9c1",
  "LOCK/03_Split_Registry.csv": "ce4147fcec710905732b40593bd389b29e82d925092fd274dcd30a3b8db5ea76",
  "LOCK/04_Lock_Summary.json": "44b1726e266207520e295dfbb3210d8c1a81d5e263bc1cf5b41b8a4ef0f8adfc",
  "E01/01_Manifest_Verification.csv": "b1fd0970606eb41cf3c5e6ff6ca819c0f80712ea788f46809060e4ec7ecadca0",
  "E01/02_Structural_Audit.csv": "dde592cc176727de135a47c9998d1d61215b2371df7149f75c45cfa3f659dfd3",
  "E01/03_Preprocessing_Audit.csv": "1e01728935e9649132e5005f8ea0c781662b4f1dece22857d55523753aee387c",
  "E01/04_Control_Tests.csv": "7e26dc79089d270427e0bd5a62a10b7da142bedfa67196d0662fe0633ec3bfb4",
  "E01/05_E01_Summary.json": "c3a2bb1d674152f18de8607852e4bc3dad5720f674345ee40dbea9b10b5ff901",
  "E02/01_Inner_Validation.csv": "f9a6ab01391e5ff96b4f2bb5acb8dbe7bcf8d9c833b85bd2c5619702140c1f06",
  "E02/02_Selected_Configurations.csv": "f08082f210e9508f571d1aae229dab92069e9ab191eb7c79edb944de0378e4f8",
  "E02/03_Test_Performance.csv": "be9aa17cee8a242c91bd771890fbea178496f4628fe6baa3752c246f7f806c8c",
  "E02/04_Paired_Bootstrap_Intervals.csv": "157d3fa93b24ed3deb7fa5bd945599f10b0d9214b5e8b1aa285934f550c985eb",
  "E02/05_Paired_AP_Contrasts.csv": "c857ba01c1cd9b6f3a12b28257b9c3649751658b9f79ca3118410112dd69b47a",
  "E02/06_E02_Summary.json": "9f8709de46fd46846d3c046faba64e895393f85cac2f7649f84c7199af682ea8",
  "E03/01_E03_Challenge_Protocol.json": "e2ea9ff626530b24a2839fcf8a4b0794eba24bc6e599fe0624fea2707e321e63",
  "E03/02_Realized_Contamination.csv": "37fd95b67f01d72f13e75b2aa663a157b434da83ff93dfdcd3eaf5c70ea2ace0",
  "E03/03_Matched_Performance.csv": "6cb8fd42788342d52090b8f43cbb84cdd22f3971c1055e4b53552314f8b2d0be",
  "E03/04_Paired_Delta_Intervals.csv": "7f41665b0ced14d0bcb2403f144d68226eba4019377a6e2605bbd55b6d19449c",
  "E03/05_E03_Summary.json": "ecef88aba2bd5459d414c95d3c018ceae9066fcfe700734b3a5a57e16efc4639",
  "E04/00_E04_Protocol_and_Environment.json": "a427049c276bd35f1471ea643e9eacc1d35edb5e1b6c578cf8da5080cac99b65",
  "E04/01_Resampling_Audit.csv": "9855de3837fadc58444214a51bdd1efa95e164f81a5671961f8ee0fa8b76ebad",
  "E04/02_Inner_Validation.csv": "128fd975ebbe2a341b1e7e06bb0662463a329d578fc54e8b03072c7674e7fad7",
  "E04/03_Selected_Configurations.csv": "f52af92e1ee3739a7c3fca87f2f46b7d9ab2177a09f625ceeed50ca27531c3ae",
  "E04/04_Test_Performance.csv": "f1633c41a9d26f42699e83d9ba1e2620fc20f053d3fd3ab886352692734a5137",
  "E04/05_Paired_Delta_Intervals.csv": "933047a78212fb8d774c8d0fbc9b9b61b8bfdea38bf33ae353871c3ffc0ccde8",
  "E04/06_E04_Summary.json": "bb5c796565c7c831f37cd2d1dcee548b3e7be245150b7aed37974e1c06950a1a",
  "E05A/00_E05A_Protocol.json": "c0583e836bbba9ee88e99a184f1a417c2886f49c6902d4ec8575c77bb3411eb9",
  "E05A/01_Subgroup_Support.csv": "b3affe66aec9f5f7c36b8cf8765348a1b689db234b91a101d194c93454ec5e07",
  "E05A/02_Subgroup_Performance.csv": "748840df87ebcd8de9bfd387e057526d0bbfcd1cec8106d8e8c675565781eef5",
  "E05A/03_Fairness_Contrasts.csv": "fd7378fec0d475502f3c24038356aae5ed6526363406f0ece62a2fc07ef64dc3",
  "E05A/04_E05A_Summary.json": "d1a954485bc30abda57ea4449e2ea554c48676a218d2b0e7d6f7bfb9a0eae2fd",
  "E05B/00_E05B_Protocol.json": "327fc025cdfff530068268b87ab23a92483968fdda14b8ec9ddf0200472ccb32",
  "E05B/01_Preprocessing_Audit.csv": "1ba170a2bbcdfefc9464eacfb427683b670cfec5271c51f57c704051c32855b1",
  "E05B/02_Inner_Validation.csv": "5077667c249cea713de412c18949bf01d79eea2a8595c520bb54c7a55f9743f1",
  "E05B/03_Selected_Configurations.csv": "10eff071c9f9706d701f03f497e31398ae88b2578dbaf7705516b0e7977375e5",
  "E05B/04_Test_Performance.csv": "df3d0f1c7af085021ea3199125cef890c303bf119c14e93e1a6c3d343f777c85",
  "E05B/05_Paired_Performance_Deltas.csv": "dd55bc7d997a61c61da2d1e6f00a70c1a36ad146f8b96a618f7d752a0ab74bb7",
  "E05B/06_Subgroup_Performance.csv": "f196423edb370e751bab4a8fe66d4839fe161850c8ba930e6a0b509cb5ab7970",
  "E05B/07_Fairness_Contrasts.csv": "3e49fcaf7d63c4236efd1c04f32f9602d1a70e2f5dfbdda01533c771c3875118",
  "E05B/08_Paired_Fairness_Deltas.csv": "58e84f640e4024c1fa8b3fde15d602ecbdf882ffee096a903fa7917bd387acf7",
  "E05B/09_E05B_Summary.json": "514cc8973faa24ac5e9255223b6c5c584375c6d7239a198fb5bb7e0fe89c8bee",
  "E06/00_E06_Protocol.json": "4d293ec1f1c37d5d1fd12c7b4fff36eadf6677c2039abcdf90708a4f22211054",
  "E06/01_Preprocessing_Audit.csv": "75c23a459ac4e2938d52dfb952bc45a67c468e7d6554dc416f88c290b42ace80",
  "E06/02_Inner_Validation.csv": "5dd15d953dbb391d7f7ad454b64519eb13a21c8df25a2af99a92d1518fbc56ed",
  "E06/03_Selected_Configurations.csv": "7186a82b757e90f2d986a0c6a74333525ae6593495b5962afdf78a20896cf295",
  "E06/04_All_Primary_References.csv": "5672e4f4514300e631300752558fa35101911b2afc78c90ab49c736014b11945",
  "E06/05_Secondary_Panel_Performance.csv": "45af4c080ba10584cff3e5222a698f292160d9a701d2bd9551715694cdb768ed",
  "E06/06_Paired_Panel_Deltas.csv": "62af37cd56680712688745caad19867c641da4516790ebe0dfa04b3b60f20d4e",
  "E06/07_NHANES_Cross_Cycle_Benchmark.csv": "9a874f724608eb2ef4c8b72e09a408a1a0bb5f51abb4277e73922362fc9d24d4",
  "E06/08_Feature_Coverage_by_Role.csv": "4489999ec423ab8d90748249d8218a692ba5c77c97726fee3cd4207377c216e2",
  "E06/09_NHANES_Cohort_Overlap.csv": "3a1816ca2ccc76d3380968a78751fea2f0d4eb87dbc13a06ae351be646c8a349",
  "E06/10_E06_Summary.json": "679b81620fdf62a25ed7566b939ce99fc4324f60c5a37ba888f4414427414dfe",
  "E07/00_E07_Protocol.json": "461cc96d7aab8a22d05b3efd615ea0551f82bf5b44858c519014bf80ccca8259",
  "E07/01_Case_Detection_Registry.csv": "817fe269320b4ea6a7a09a23af617532a4ce8f5541ce1bda179befdfbac9c92c",
  "E07/02_Detection_By_Fault_Type.csv": "f451e09ca50f380247a2b0d89cddd54785d0b4d2f21a5735b7ccb04e845597e7",
  "E07/03_Confusion_Matrices.csv": "47b59bc15ce48f6e92cb5c9ae619d60ed6d065a4970cb9db21b4d0d8efd26a55",
  "E07/04_E07_Summary.json": "669799b77de37bba49f18016e682da0818d62a9326b54e8bd2f08e13bb8b2c60"
}
STAGES={
'LOCK':('04_Lock_Summary.json','LOCKED'),
'E01':('05_E01_Summary.json','E01_PASSED'),
'E02':('06_E02_Summary.json','E02_COMPLETED'),
'E03':('05_E03_Summary.json','E03_COMPLETED'),
'E04':('06_E04_Summary.json','E04_COMPLETED'),
'E05A':('04_E05A_Summary.json','E05A_COMPLETED'),
'E05B':('09_E05B_Summary.json','E05B_COMPLETED'),
'E06':('10_E06_Summary.json','E06_COMPLETED'),
'E07':('04_E07_Summary.json','E07_COMPLETED')}
ROLES={'HRS':'PRIMARY_LONGITUDINAL','UCI':'PRIMARY_CROSS_SITE_DIAGNOSTIC',
       'NHANES_INTERVIEW':'BENCHMARK_CROSS_CYCLE','NHANES_EXAM':'BENCHMARK_CROSS_CYCLE'}
THRESHOLD='fixed_0.5'

def require(ok,msg):
    if not bool(ok): raise ValueError(msg)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def json_file(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def write_csv(path,d):
    if not isinstance(d,pd.DataFrame): d=pd.DataFrame(d)
    d.to_csv(path,index=False,encoding='utf-8-sig')

def resolve(results):
    # Only Share_Reports; prune private directories. Match exact content, not newest run.
    wanted={k.split('/',1)[1] for k in PINS}
    found={}
    for root,dirs,files in os.walk(results):
        dirs[:]=[d for d in dirs if d not in ('PRIVATE_DO_NOT_UPLOAD','Data','Code','__pycache__')]
        root=Path(root)
        if root.name!='Share_Reports': continue
        dirs[:]=[]
        for n in files:
            if n not in wanted: continue
            p=root/n
            found.setdefault((n,sha(p)),[]).append(p)
    resolved={};rows=[]
    for k,h in PINS.items():
        st,n=k.split('/',1)
        candidates=sorted(found.get((n,h),[]))
        require(candidates,f'Missing exact reviewed report: {k} (SHA-256 {h}). Do not substitute a different run.')
        resolved[k]=candidates[0]
        rows.append({'stage':st,'report':n,'sha256':h,'identical_copies':len(candidates),'bytes':candidates[0].stat().st_size})
    return resolved,rows

def summarize_deltas(d, groups, delta):
    # Count direction of descriptive paired intervals, never infer independence
    # or use these aggregates to select models/thresholds.
    rows=[]
    for keys,g in d.groupby(groups,dropna=False,sort=True):
        if not isinstance(keys,tuple): keys=(keys,)
        usable=g.lower_95.notna()&g.upper_95.notna()
        rows.append(dict(zip(groups,keys)) | {
            'comparisons':len(g),'finite_intervals':int(usable.sum()),
            'mean_delta_descriptive':g[delta].mean(),'min_delta':g[delta].min(),'max_delta':g[delta].max(),
            'interval_above_zero':int((usable & g.lower_95.gt(0)).sum()),
            'interval_below_zero':int((usable & g.upper_95.lt(0)).sum()),
            'interval_includes_zero':int((usable & g.lower_95.le(0)&g.upper_95.ge(0)).sum()),
            'interpretation':'Descriptive, dependent comparisons; not a pooled estimate or multiplicity-adjusted test.'})
    return pd.DataFrame(rows)

# Reviewer concern identifiers are assigned by topic/order in the original
# TIIS decision letter (Reviewer 1 ten major comments, Reviewer 2 eight).
def reviewer_matrix():
    rows=[
    ('R1-01','Dataset size/generalizability','LOCK; E02; E06','EXPERIMENTAL_EVIDENCE_AVAILABLE','HRS longitudinal, UCI leave-site-out; NHANES cross-cycle benchmark; distinct outcomes','Document cohort derivation, eligibility, effective group counts and limited generalizability. Local data withheld.'),
    ('R1-02','Classifier and settings','E02; E04; E05B; E06','EVIDENCE_AVAILABLE_MANUSCRIPT_PENDING','Selected configurations, inner AP, preprocessing, thresholds and calibration','Write reproducibility table; list search grids, seed, software and parameter settings.'),
    ('R1-03','Near-perfect original performance','E02; E03; E07','PARTIAL_ORIGINAL_CAUSE_UNRESOLVED','Valid baselines and invalid outcome-proxy/exposure challenges; isolated audit detection','Do not attribute original AUC to a particular leakage mechanism without authorized original-cohort audit; remove unsupported claim.'),
    ('R1-04','Validation proportions and external stability','LOCK; E01; E02; E06','EXPERIMENTAL_EVIDENCE_AVAILABLE','Group/temporal/LOSO/cycle holdouts; locked calibration and inner roles','Report exact role sizes and seeds; no common-endpoint external model validation claim.'),
    ('R1-05','Predictor timing/leakage','E01; E03; E06; E07','PARTIAL_CLINICAL_TIMING_UNRESOLVED','Whitelists, observed chronology, matched panel sensitivity, audit violations','Add predictor-wise source/measurement/availability table; HRS interview time is proxy; UCI and NHANES retrospective.'),
    ('R1-06','Class imbalance','E04','EXPERIMENTAL_EVIDENCE_AVAILABLE','Natural reference, class weights, ROS and SMOTENC; fixed and retuned configurations','Report precise balancing ratios and fit-only steps; discuss AP and minority sensitivity together.'),
    ('R1-07','Fairness support and uncertainty','E05A; E05B','EXPERIMENTAL_EVIDENCE_AVAILABLE','Subgroup counts; conditional group bootstrap; low support and no-adverse-prediction flags','Define favorable outcome, SPD/EOD/DI; conditional intervals, not fairness certification.'),
    ('R1-08','Classifier comparisons and distinction','E02; E07','EVIDENCE_AVAILABLE_MANUSCRIPT_PENDING','Dummy, logistic, RF, GB; anchored audit vs rule-only','Compare related methods and cite literature; no new classifier claim.'),
    ('R1-09','Statistics and dependence','E02; E03; E04; E05; E06; E07','EVIDENCE_AVAILABLE_MANUSCRIPT_PENDING','Paired group-bootstrap estimates with fixed models, descriptive contrasts','Report assumptions, valid replicate counts, nonindependence and multiplicity; no naive pooling or equivalence claims.'),
    ('R1-10','Ethics and data documentation','LOCK','OPEN_BLOCKING','Original local cohort withheld; public-source documentation not institutional clearance','Verify exact ethics/consent/permissions and permitted data reuse; no invented IRB details.'),
    ('R2-01','Novelty and positioning','E01; E03; E07','EVIDENCE_AVAILABLE_MANUSCRIPT_PENDING','Audit output, locked reference anchors, controlled observable/unobservable violations','Position as reusable clinical integrity audit protocol; verify and cite prior literature; distinguish adaptation from novelty.'),
    ('R2-02','Original 193 vs cited 6000 records','LOCK','OPEN_BLOCKING_LOCAL','Original data excluded from locked experiments','Correct DOI/derive cohort with exclusions and variable mapping; no source inference from matching counts.'),
    ('R2-03','Public reproducibility claims','E01-E07; Phase 08','OPEN_BLOCKING','Local aggregate results and verified report hashes; code exists locally','Publish verified permitted code/configuration/aggregate reports and versioned DOI; verify public archive contents; no raw restricted data.'),
    ('R2-04','Methodological specification','LOCK; E01; E02; E04','EVIDENCE_AVAILABLE_MANUSCRIPT_PENDING','Locked protocol, settings, hashes, resampling audits','Reproducibility table and complete experimental methodology.'),
    ('R2-05','Ethics and administrative consistency','LOCK','OPEN_BLOCKING','Local withheld; prior decision identifies contradictory placeholders','Confirm approval/waiver, funding, author affiliations and dates; remove old template.'),
    ('R2-06','Equations and definitions','E01; E04; E05; E07','MANUSCRIPT_PENDING','Empirical audits support formal definitions','Retain/refine math; define all operators, sets, metrics and reference-anchor checks, include notation table.'),
    ('R2-07','Figures and tables','Phase 08','MANUSCRIPT_PENDING','Consolidated tables ready to support figure regeneration','Rebuild figures without overlays; remove duplicate old table; audit all references/captions.'),
    ('R2-08','Baselines, balancing, calibration and fairness','E02-E07','EXPERIMENTAL_EVIDENCE_AVAILABLE','Standard baselines, multiple balancing strategies, calibration, conditional intervals, support checks and integrity tests','Present calibration results and invalidate deliberately contaminated arms; explicitly discuss chronology and limits.'),
    ('R1-Minor','Template, figures, funding, language and internal vs prospective claims','Phase 08','MANUSCRIPT_PENDING','Interpretation guardrails and evidence inventory','Complete IMU formatting, figures, acknowledgements, consistency review and language edit.'),
    ('R2-Minor','Abstract, motivation, transitions, redundant text, references and language','Phase 08','MANUSCRIPT_PENDING','Evidence anchors available','Rewrite section by section; verify references and avoid unsupported medical deployment claims.')
    ]
    return pd.DataFrame(rows,columns=['reviewer_id','concern','evidence','status','what_has_been_addressed','remaining_action'])

def build(results,out):
    r,manifest=resolve(results)
    read=lambda st,n:json_file(r[f'{st}/{n}'])
    tab=lambda st,n:pd.read_csv(r[f'{st}/{n}'])
    s={st:read(st,fn) for st,(fn,status) in STAGES.items()}
    for st,(_,status) in STAGES.items(): require(s[st]['status']==status,f'{st} status mismatch')
    require(all(v.get('local')=='WITHHELD' for v in s.values()),'Local clearance inconsistent')
    lock=s['LOCK']['manifest_sha256']
    for stage,key in [('E01','locked_manifest_sha256'),('E02','lock_sha256'),('E03','lock_sha256'),('E04','lock_sha256')]:
        require(s[stage][key]==lock,f'{stage} lock mismatch')
    e2freeze=s['E02']['development_manifest_sha256']
    for st in ('E03','E04','E05A','E05B'):require(s[st]['E02_freeze']==e2freeze,f'{st} E02 linkage mismatch')
    require(s['E05A']['E04_freeze']==s['E04']['development_sha256'],'E05A E04 mismatch')
    p7=read('E07','00_E07_Protocol.json')
    require(p7['E06_summary_sha256']==sha(r['E06/10_E06_Summary.json']),'E06 summary mismatch')
    require(p7['lock_sha256']==lock and s['E07']['E06_freeze']==s['E06']['development_sha256'],'E07 linkage mismatch')
    require(s['E07']['locked_files_verified_before']==s['E07']['locked_files_verified_after']==71,'E07 lock counts mismatch')
    # All inputs are exact reviewed bytes. No private manifests or model states accessed.
    out.mkdir(parents=True,exist_ok=False);share=out/'Share_Reports';share.mkdir()
    write_csv(share/'01_Reviewed_Report_Manifest.csv',manifest)
    write_json(share/'02_Stage_Status_and_Linkage.json',{'status':'SYNTHESIS_COMPLETED','locked_manifest_sha256':lock,
          'source_report_count':len(manifest),'stages':s,'local':'WITHHELD','new_training':False,
          'warning':'Report-byte verification only. No fresh audit of private locks or actual historical execution.'})
    splits=tab('LOCK','03_Split_Registry.csv')
    splits['task']=splits['split'].str.split('/').str[0];splits['scientific_role']=splits.task.map(ROLES)
    write_csv(share/'03_Cohort_and_Split_Support.csv',splits)
    primary=tab('E02','03_Test_Performance.csv')
    require(len(primary)==56 and not primary.duplicated(['task','split','algorithm','threshold_kind']).any(),'E02 rows invalid')
    primary['scientific_role']=primary.task.map(ROLES)
    primary['test_prevalence']=primary.test_positive/primary.test_rows
    e02_ci=tab('E02','04_Paired_Bootstrap_Intervals.csv')
    require(len(e02_ci)==672,'E02 intervals missing')
    keys=['task','split','algorithm','threshold_kind','metric']
    metrics=['raw_AUROC','raw_AP','calibrated_AUROC','calibrated_AP','raw_Brier','calibrated_Brier','accuracy','balanced_accuracy','sensitivity','specificity','precision','f1']
    long=primary.melt(id_vars=['task','split','algorithm','threshold_kind','scientific_role','test_rows','test_positive','test_prevalence','panel','threshold'],value_vars=metrics,var_name='metric',value_name='estimate')
    long=long.merge(e02_ci,on=keys,how='left',validate='one_to_one',indicator=True)
    require(long._merge.eq('both').all(),'Missing E02 matched interval')
    write_csv(share/'04_Primary_Performance_With_Intervals.csv',long.drop(columns='_merge'))
    write_csv(share/'05_Primary_Performance_and_Calibration.csv',primary)
    write_csv(share/'06_Primary_AP_Contrasts.csv',tab('E02','05_Paired_AP_Contrasts.csv'))
    cfg=tab('E02','02_Selected_Configurations.csv')
    write_csv(share/'07_Primary_Model_Configurations.csv',cfg)
    e3=tab('E03','04_Paired_Delta_Intervals.csv')
    require(len(e3)==180 and tab('E03','03_Matched_Performance.csv').classification.eq('INVALID_CHALLENGE_ONLY').all(),'E03 challenge status mismatch')
    e3['scientific_status']='INVALID_CHALLENGE_ONLY'
    write_csv(share/'08_Leakage_Challenge_Contrasts.csv',e3)
    write_csv(share/'09_Leakage_Challenge_Summary.csv',summarize_deltas(e3,['task','arm','metric'],'delta_vs_clean'))
    e4=tab('E04','05_Paired_Delta_Intervals.csv')
    require(len(e4)==2016 and tab('E04','01_Resampling_Audit.csv').resampled_holdout_rows.eq(0).all(),'E04 invalid')
    write_csv(share/'10_Balancing_Contrasts.csv',e4)
    write_csv(share/'11_Balancing_Summary.csv',summarize_deltas(e4,['task','strategy','comparison_mode','threshold_kind','metric'],'delta_vs_natural'))
    fa=tab('E05A','03_Fairness_Contrasts.csv')
    require(len(fa)==2394,'E05A missing contrasts')
    write_csv(share/'12_Subgroup_Support.csv',tab('E05A','01_Subgroup_Support.csv'))
    fstats=fa.groupby(['task','attribute','threshold_kind'],dropna=False).agg(contrasts=('metric','size'),low_support=('low_support','sum'),both_groups_no_adverse_predictions=('both_groups_no_adverse_predictions','sum')).reset_index()
    # Flag counts overlap; not mutually exclusive.
    write_csv(share/'13_Fairness_Support_and_Degeneracy.csv',fstats)
    write_csv(share/'14_Fairness_Contrasts_With_Flags.csv',fa)
    fb=tab('E05B','08_Paired_Fairness_Deltas.csv')
    require(len(fb)==342,'E05B missing fairness contrasts')
    write_csv(share/'15_Sex_Excluded_Fairness_Sensitivity.csv',fb)
    fp=tab('E05B','05_Paired_Performance_Deltas.csv')
    write_csv(share/'16_Sex_Excluded_Performance_Summary.csv',summarize_deltas(fp,['task','threshold_kind','metric'],'delta_without_minus_with'))
    e6=tab('E06','06_Paired_Panel_Deltas.csv')
    require(len(e6)==864,'E06 missing panel contrasts')
    write_csv(share/'17_Panel_Sensitivity_Contrasts.csv',e6)
    write_csv(share/'18_Panel_Sensitivity_Summary.csv',summarize_deltas(e6,['task','panel','reference_panel','threshold_kind','metric'],'delta_candidate_minus_reference'))
    write_csv(share/'19_NHANES_Benchmark.csv',tab('E06','07_NHANES_Cross_Cycle_Benchmark.csv'))
    write_csv(share/'20_NHANES_Overlap.csv',tab('E06','09_NHANES_Cohort_Overlap.csv'))
    e7=tab('E07','01_Case_Detection_Registry.csv')
    require(len(e7)==486 and not e7.duplicated(['task','split','scope','fault_type']).any(),'E07 registry mismatch')
    require(e7.ground_truth.value_counts().to_dict()=={'observable_violation':346,'clean':84,'unobservable_violation':56},'E07 challenge counts mismatch')
    check=e7.groupby('ground_truth').agg(cases=('fault_type','size'),op_detected=('operational_detected','sum'),anchor_detected=('anchor_detected','sum'),combined_detected=('combined_detected','sum'))
    require(check.loc['clean','combined_detected']==0 and check.loc['observable_violation','combined_detected']==346 and check.loc['unobservable_violation','combined_detected']==0,'E07 result mismatch')
    write_csv(share/'21_Audit_Detection_By_Fault.csv',tab('E07','02_Detection_By_Fault_Type.csv'))
    write_csv(share/'22_Audit_Confusion_Matrices.csv',tab('E07','03_Confusion_Matrices.csv'))
    write_csv(share/'23_Audit_Detection_By_Dataset.csv',e7.groupby(['task','ground_truth']).agg(cases=('fault_type','size'),operational_flags=('operational_detected','sum'),anchor_flags=('anchor_detected','sum'),combined_flags=('combined_detected','sum')).reset_index())
    write_csv(share/'24_Reviewer_Concern_Closure_Matrix.csv',reviewer_matrix())
    lines=[
    '# Phase 08 — Consolidated experimental evidence',
    '',
    f'Verified {len(manifest)} exact reviewed aggregate reports across {len(STAGES)} stages (LOCK and E01–E07, E05 split into A/B).',
    'No new model fitting, participant-level record access, threshold selection or hypothesis test. The source hashes certify reviewed report-byte identity only.',
    '',
    '## Primary and benchmark roles',
    '- HRS: longitudinal outcome prediction using observed interview-month chronology and participant groups; no clinical-event time verification.',
    '- UCI: cross-institutional retrospective diagnostic evaluation; raw-predictor group keys are not verified patient identities.',
    '- NHANES: cross-cycle retrospective prior-CHD benchmark; unweighted sample estimand, not population inference. Exam and interview cohorts overlap.',
    '- Original 193-record dataset: WITHHELD pending exact source derivation, endpoint, measurement semantics and ethics/permission.',
    '',
    '## Valid baseline performance',
    'Fixed 0.5 rows are used to show threshold-independent raw AUROC/AP and Brier once. Both threshold regimes and per-context intervals are retained in CSVs.',
    '',
    '| Task | Split | Classifier | Test n | Positives | Raw AUROC | Raw AP | Calibrated Brier |',
    '|---|---|---|---:|---:|---:|---:|---:|']
    for q in primary.query("threshold_kind == @THRESHOLD").itertuples():
        lines.append(f'| {q.task} | {q.split} | {q.algorithm} | {q.test_rows} | {q.test_positive} | {q.raw_AUROC:.4f} | {q.raw_AP:.4f} | {q.calibrated_Brier:.4f} |')
    lines+=['','## Integrity and statistical evidence',
        '- E01: 104 preprocessing/control contexts; structural integrity checks are not proof of full clinical provenance.',
        '- E03: all 90 deliberately contaminated models are invalid challenge-only outcomes. Do not present leakage-inflated scores as valid baselines.',
        '- E04: class weighting, ROS and SMOTENC compared with natural-distribution training, with fixed and retuned configurations kept separate.',
        '- E05: subgroup support, threshold dependence and no-adverse-prediction degeneracy; low-support and degenerate cases cannot certify parity.',
        '- E06: matched-panel changes, longitudinal strict-code sensitivity, and cross-cycle NHANES benchmarking; no pooled outcome analysis.',
        '- E07: 346/346 observable violations detected by combined audit versus 318/346 by operational rules alone; 84 clean controls, zero false flags; all 56 explicitly unobservable probes missed.',
        '',
        '## Interpretation and submission gates',
        '- Conditional paired group-bootstrap intervals with fixed fitted models; repeated comparisons and shared cohorts are dependent. No hypothesis-test or equivalence claim; no unadjusted multiplicity-based superiority claim.',
        '- Do not rank or select configurations using test performance. Do not pool incompatible outcome definitions, AUROCs or AP across HRS/UCI/NHANES as one clinical estimand.',
        '- Manuscript-ready evidence does not close source authorization, original cohort derivation, clinical timing, nomenclature, ethics or public artifact verification.',
        '- Publish a versioned, independently verified reproducibility package only after confirming licenses, permissions and removal of private records/models as required.',
        '- Reviewer matrix is an internal work plan, not a declaration that all comments have been resolved.',
        '',
        'See 24_Reviewer_Concern_Closure_Matrix.csv for the eight Reviewer 2 and ten Reviewer 1 major concerns, plus grouped minor concerns.',
        'Source: reviewed report manifest (01_Reviewed_Report_Manifest.csv); original TIIS decision letter for manuscript TIIS-AB-2026-Oct-2015.']
    (share/'25_Read_First_Consolidated_Evidence.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(share/'26_Phase08_Summary.json',{'status':'PHASE08_SYNTHESIS_COMPLETED','report_bytes_verified':len(manifest),
      'completed_stages':list(STAGES),'E02_primary_models':28,'E03_invalid_challenge_models':90,'E04_logical_models':126,
      'E05A_fairness_contrasts':2394,'E06_panel_delta_rows':864,'E07_challenges':486,'local':'WITHHELD',
      'submission_ready':False,'new_training':False,
      'remaining_gates':['Local dataset source and authorization','Public-source ethics and reuse documentation',
                          'Clinical predictor chronology limitations','Public reproducibility archive verification','Manuscript reconstruction and formatting']})
    print(f'[PHASE08_SYNTHESIS_COMPLETED] {out}\nUpload ONLY Share_Reports after review. No new training.')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--results',default=str(PROJECT/'Results'))
    ap.add_argument('--output',help='Optional new output folder; will not overwrite an existing folder.')
    args=ap.parse_args()
    results=Path(args.results).resolve()
    require(results.is_dir(),'Results folder not found')
    out=Path(args.output).resolve() if args.output else results/('08_Consolidated_Evidence_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    build(results,out)

if __name__=='__main__':
    main()
