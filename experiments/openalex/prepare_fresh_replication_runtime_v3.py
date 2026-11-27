"""Correct only the neighbor worker interpreter; retain completed numerical qualification."""
from datetime import datetime,timezone
from pathlib import Path
import ast,hashlib,json,os,shutil,subprocess,time
R=Path(__file__).parent
C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
P=C/'fresh-query-replication-v2';S=C/'fresh-query-replication-v3'
PC=C/'fresh-query-replication-code-v2';CODE=C/'fresh-query-replication-code-v3'
SRC=R/'fresh_query_replication_v3';INTENT=C/'fresh-query-replication-intent-v3/intent.json'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def new(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def exited(j):
    p=Path(f'/proc/{j["pid"]}/stat')
    if not p.exists():return True
    v=p.read_text().rsplit(')',1)[1].split();return v[0]=='Z' or v[19]!=str(j['start_ticks'])
assert read(P/'qualification-terminal.json')['status']=='complete'
assert read(P/'production-terminal.json')['status']=='incomplete'
for p in P.glob('*-launch.json'):assert exited(read(p)),p
assert not (P/'neighbors-complete.json').exists() and not (P/'summary.json').exists()
plan=read(P/'contract.json');ex=read(P/'execution.json')
assert sha(P/'contract.json')==ex['contract_sha256'] and sha(PC/'manifest.json')==ex['manifest_sha256']
for n,h in read(PC/'manifest.json').items():assert sha(PC/n)==h
runtime='/data/latent-basemap/cuml-env/bin/python'
smoke=subprocess.run([runtime,'-c','import cupy,rmm,numpy; from cuvs.neighbors import cagra,brute_force; print(cupy.__version__,rmm.__version__,numpy.__version__)'],
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,timeout=30)
assert smoke.returncode==0,smoke.stderr
S.mkdir();CODE.mkdir();SRC.mkdir();INTENT.parent.mkdir()
intent=read(C/'fresh-query-replication-intent-v2/intent.json')
intent.update(status='registered_interpreter_correction_before_fresh_quality',utc=datetime.now(timezone.utc).isoformat(),
    runtime_correction={'failed_attempt':str(P),'terminal_sha256':sha(P/'production-terminal.json'),
        'reason':'Neighbor worker used PyTorch environment without cupy. Use existing cuVS environment; no algorithm change.',
        'neighbor_interpreter':runtime,'import_versions':smoke.stdout.strip(),
        'parent_qualification':str(P/'qualification-terminal.json'),
        'parent_qualification_sha256':sha(P/'qualification-terminal.json'),
        'GPU_native_and_TSNE_interpreters_unchanged':True,'same_data_same_methods':True,
        'new_quality_seen':False,'storage_allowance_shared_gib':2,'no_deadline_extension':True})
new(INTENT,intent)
for name in ['data-preparation.json','query_store_rows.u32.npy','query_source_rows.u32.npy','query-metadata.json',
             'query-vectors.f32.npy','reference-witness-vectors.f32.npy','calibration-vectors.f32.npy',
             'native-2d.f32.npy','native-3d.f32.npy','witness-native-2d.f32.npy','witness-native-3d.f32.npy',
             'native-complete.json','placement-qualification.json']:
    os.link(P/name,S/name)
for p in PC.glob('*.py'):
    original=p.read_text()
    s=original.replace('fresh-query-replication-v2','fresh-query-replication-v3').replace('fresh-query-replication-code-v2','fresh-query-replication-code-v3').replace('fresh-query-replication-intent-v2','fresh-query-replication-intent-v3')
    if p.name=='watch.py':s=s.replace("(py,'gpu_neighbors.py',[],True)",f"('{runtime}','gpu_neighbors.py',[],True)")
    ast.parse(s);(SRC/p.name).write_text(s);(CODE/p.name).write_text(s)
    if p.name not in ['replication_common.py','watch.py']:
        assert s==original,'Unexpected scientific source change'
new(CODE/'manifest.json',{p.name:sha(p) for p in sorted(CODE.glob('*.py'))})
plan.update(status='registered_runtime_correction_reusing_exact_parent_qualification',utc=datetime.now(timezone.utc).isoformat(),
    intent=intent,intent_sha256=sha(INTENT))
for p in [INTENT,P/'contract.json',P/'qualification-terminal.json',P/'native-complete.json',P/'placement-qualification.json']:
    plan['input_sha256'][str(p)]=sha(p)
plan['dependencies'][str(PC)]=sha(PC/'manifest.json')
new(S/'contract.json',plan);new(S/'execution.json',{'contract_sha256':sha(S/'contract.json'),'manifest_sha256':sha(CODE/'manifest.json')})
launcher=(R/'launch_fresh_query_replication_v2.py').read_text().replace('fresh-query-replication-v2','fresh-query-replication-v3').replace('fresh-query-replication-code-v2','fresh-query-replication-code-v3')
launcher=launcher.replace("    if mode=='production':\n        terminal=read(S/'qualification-terminal.json')",f"    if mode=='production':\n        Q=Path({str(P)!r})\n        terminal=read(Q/'qualification-terminal.json')")
launcher=launcher.replace("exited(read(S/'qualification-launch.json'))","exited(read(Q/'qualification-launch.json'))")
launcher=launcher.replace("'no_fresh_query_quality_read':True",f"'no_fresh_query_quality_read':True,'inherited_qualification_root':{str(P)!r},'only_neighbor_interpreter_changed':True")
launcher=launcher.replace("    assert not (S/f'{mode}-launch.json').exists()","    assert mode=='production', 'Qualification inherited explicitly from v2'\n    assert not (S/f'{mode}-launch.json').exists()")
ast.parse(launcher);(R/'launch_fresh_query_replication_v3.py').write_text(launcher)
new(S/'runtime-correction-review.json',{'status':'passed','utc':datetime.now(timezone.utc).isoformat(),
    'scientific_source_unchanged_except_root_rebinding':True,'neighbor_interpreter_only_execution_change':True,
    'parent_qualification_and_failure_processes_actually_exited':True,'import_smoke':smoke.stdout.strip(),
    'same_prepared_arrays_hardlinked':True,'source_sha256':sha(Path(__file__)),'final_test_queries_used':False})
print(json.dumps({'root':str(S),'unchanged_fit_forecast_seconds':plan['conservative_fit_seconds'],'seconds_until_fit_deadline':1792281867-time.time()}))
