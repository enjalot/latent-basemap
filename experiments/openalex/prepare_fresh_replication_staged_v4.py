"""Measure the missing search stage; admit replication separately from measured progress."""
from datetime import datetime,timezone
from pathlib import Path
import ast,hashlib,json,math,os,time
R=Path(__file__).parent
C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
P=C/'fresh-query-replication-v3';PC=C/'fresh-query-replication-code-v3'
S=C/'fresh-query-replication-v4';CODE=C/'fresh-query-replication-code-v4';SRC=R/'fresh_query_replication_v4'
I=C/'fresh-query-replication-intent-v4/intent.json'
Q=C/'fresh-query-replication-v2'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def new(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
assert not (P/'production-launch.json').exists() and not (P/'production-admission.json').exists()
assert read(Q/'qualification-terminal.json')['status']=='complete'
plan=read(P/'contract.json');ex=read(P/'execution.json')
assert sha(P/'contract.json')==ex['contract_sha256'] and sha(PC/'manifest.json')==ex['manifest_sha256']
for n,h in read(PC/'manifest.json').items():assert sha(PC/n)==h
refusal={'status':'not_admitted','utc':datetime.now(timezone.utc).isoformat(),
    'action':'Fresh-query replication v3 whole production','reason':'900-second conservative remaining fit forecast no longer fit before00:04:27UTC.',
    'workers_started':False,'quality_computed':False,'deadline_extended':False,
    'contract_sha256':sha(P/'contract.json'),'launcher_sha256':sha(R/'launch_fresh_query_replication_v3.py')}
new(P/'admission-refusal.json',refusal)
truth=read(C/'density-2m-v1/source-truth/complete.json')['seconds_total']
placement=read(Q/'placement-qualification.json')['seconds']
remaining_raw=2*truth+2*placement+120
remaining=math.ceil(remaining_raw/60)*60
assert remaining==360
assert time.time()+600<1792281867
S.mkdir();CODE.mkdir();SRC.mkdir();I.parent.mkdir()
intent=read(C/'fresh-query-replication-intent-v3/intent.json')
intent.update(status='registered_staged_source_search_measurement_before_any_new_quality',utc=datetime.now(timezone.utc).isoformat(),
    staged_admission={'source_stage':'Fixed4M index rebuild, existing512 accuracy calibration, and5000 query source-neighbor lookup only; no coordinate fitting or map quality.',
        'purpose':'Measure the previously unknown full-corpus source-search component, with optional reuse by the already fixed replication only after new admission.',
        'source_preflight_seconds':600,
        'source_forecast_basis':'Previous583-second phase calculation already covers index/calibration/search plus truth/placement overhead;600 seconds reserved for source stage alone.',
        'whole_replication_admitted_by_this_stage':False,
        'remaining_fit_forecast_seconds':remaining,'remaining_raw_forecast_seconds':remaining_raw,
        'remaining_formula':'2*measured prior5K truth +2*measured exact two-dimensional placement qualification +120s overhead; round upward to minutes.',
        'remaining_scoring_forecast_seconds':480,
        'reuse_conditions':'Source calibration passes, source hashes bind, all source processes exit; then remaining fit and whole forecasts must fit unchanged00:04:27 and00:20:27 cutoffs.',
        'failed_whole_admission_preserved':str(P/'admission-refusal.json'),
        'no_quality_tuning_or_threshold_change':True,'same_queries_models_anchors':True,
        'shared_all_attempts_storage_gib':2,'no_deadline_extension':True})
new(I,intent)
for name in ['data-preparation.json','query_store_rows.u32.npy','query_source_rows.u32.npy','query-metadata.json',
             'query-vectors.f32.npy','reference-witness-vectors.f32.npy','calibration-vectors.f32.npy',
             'native-2d.f32.npy','native-3d.f32.npy','witness-native-2d.f32.npy','witness-native-3d.f32.npy',
             'native-complete.json','placement-qualification.json']:
    os.link(P/name,S/name)
for p in PC.glob('*.py'):
    original=p.read_text();s=original.replace('fresh-query-replication-v3','fresh-query-replication-v4').replace('fresh-query-replication-code-v3','fresh-query-replication-code-v4').replace('fresh-query-replication-intent-v3','fresh-query-replication-intent-v4')
    if p.name=='watch.py':
        a=s.index('    stages=');b=s.index('    for interpreter,filename,args,gpu in stages:',a)
        s=s[:a]+"    stages=([('/data/latent-basemap/cuml-env/bin/python','gpu_neighbors.py',[],True)] if mode=='source' else\n            [(py,'gpu_truth.py',[],True),(tsne,'placement.py',['fresh'],False),(tsne,'score_family.py',[],False)])\n"+s[b:]
        s=s.replace("mode in ['qualification','production']","mode in ['source','production']")
    ast.parse(s);(SRC/p.name).write_text(s);(CODE/p.name).write_text(s)
    if p.name not in ['replication_common.py','watch.py']:assert original==s
new(CODE/'manifest.json',{p.name:sha(p) for p in sorted(CODE.glob('*.py'))})
plan.update(status='source_measurement_registered_replication_not_yet_admitted',utc=datetime.now(timezone.utc).isoformat(),
    intent=intent,intent_sha256=sha(I),previous_whole_fit_forecast_seconds=900,
    source_preflight_seconds=600,conservative_fit_seconds=remaining,conservative_whole_seconds=remaining+480)
plan['dependencies'][str(PC)]=sha(PC/'manifest.json')
for p in [I,P/'admission-refusal.json',Q/'placement-qualification.json',C/'density-2m-v1/source-truth/complete.json']:
    plan['input_sha256'][str(p)]=sha(p)
new(S/'contract.json',plan);new(S/'execution.json',{'contract_sha256':sha(S/'contract.json'),'manifest_sha256':sha(CODE/'manifest.json')})
launcher=(R/'launch_fresh_query_replication_v3.py').read_text().replace('fresh-query-replication-v3','fresh-query-replication-v4').replace('fresh-query-replication-code-v3','fresh-query-replication-code-v4')
launcher=launcher.replace("assert mode=='production', 'Qualification inherited explicitly from v2'","assert mode in ['source','production'], 'Qualification inherited explicitly from v2'")
launcher=launcher.replace("current=time.time();reserve=120 if mode=='qualification' else 0", "current=time.time();reserve=0\n    if mode=='source':\n        plan=dict(plan,conservative_fit_seconds=plan['source_preflight_seconds'],conservative_whole_seconds=plan['source_preflight_seconds'])")
launcher=launcher.replace("    if mode=='production':\n        Q=", "    if mode in ['source','production']:\n        Q=")
launcher=launcher.replace("    now=datetime.now(timezone.utc)", "    if mode=='production':\n        terminal=read(S/'source-terminal.json');assert terminal['status']=='complete' and terminal['all_workers_reaped']\n        assert exited(read(S/'source-launch.json'))\n        for row in terminal['workers']:assert row['returncode']==0 and exited(row)\n        neighbors=read(S/'neighbors-complete.json');assert neighbors['status']=='passed'\n        for n,h in neighbors['files'].items():assert sha(S/n)==h\n    now=datetime.now(timezone.utc)")
launcher=launcher.replace("new(S/'qualification-review.json'", "new(S/f'{mode}-qualification-review.json'")
launcher=launcher.replace("choices=['qualification','production']","choices=['source','production']")
ast.parse(launcher);(R/'launch_fresh_query_replication_v4.py').write_text(launcher)
new(S/'staged-preparation-review.json',{'status':'passed','utc':datetime.now(timezone.utc).isoformat(),
    'scientific_source_unchanged_except_root_rebinding':True,'no_new_quality_seen':True,
    'source_only_forecast_seconds':600,'remaining_fit_forecast_seconds':remaining,
    'remaining_replication_requires_separate_admission':True,'source_sha256':sha(Path(__file__)),
    'final_test_queries_used':False})
print(json.dumps({'root':str(S),'source_forecast_seconds':600,'remaining_fit_forecast_seconds':remaining,'remaining_raw_seconds':remaining_raw}))
