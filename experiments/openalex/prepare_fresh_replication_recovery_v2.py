"""Preserve failed CPU replay and register a GPU-engine correction before scoring."""
from datetime import datetime, timezone
from pathlib import Path
import ast, hashlib, json, math, os, shutil

R=Path(__file__).parent
C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
OLD=C/'fresh-query-replication-v1'
S=C/'fresh-query-replication-v2'
SOURCE=R/'fresh_query_replication_v2'
INTENT=C/'fresh-query-replication-intent-v2/intent.json'
def read(p): return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def new(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')

assert not S.exists() and not SOURCE.exists() and not INTENT.exists()
assert read(OLD/'qualification-terminal.json')['status']=='incomplete'
for p in OLD.glob('*-launch.json'):
    j=read(p);stat=Path(f'/proc/{j["pid"]}/stat')
    if stat.exists():
        v=stat.read_text().rsplit(')',1)[1].split()
        assert v[0]=='Z' or v[19]!=str(j['start_ticks'])
assert not (OLD/'native-complete.json').exists() and not (OLD/'summary.json').exists()
launch=read(C/'support4m-graph-v1/launch.json')
index_finished=datetime.fromisoformat('2026-10-17T16:53:50.232+00:00')
assert '[2026-10-17 16:53:50.232] [RAFT] [info] Graph optimized, creating index' in (C/'support4m-graph-v1/worker.log').read_text()
index_upper=(index_finished-datetime.fromisoformat(launch['started_utc'])).total_seconds()
truth_seconds=read(C/'density-2m-v1/source-truth/complete.json')['seconds_total']
graph_seconds=read(C/'support4m-graph-v1/preparation-complete.json')['seconds_total']
# The old forecast charged the entire4M k300 graph and2M query search again.
# This run only rebuilds the same index and searches5512 rows. Allow three
# full5K/2M truth-stage equivalents for calibration/truth/CPU witnesses, 2x
# all measured terms,180s setup/placement, then round UP to at least15min.
raw=2*(index_upper+3*truth_seconds+graph_seconds*5512/2005000)+180
fit=max(900,math.ceil(raw/60)*60)
basis={'index_launch_to_graph_optimized_upper_seconds':index_upper,
       'prior_full_graph_program_seconds':graph_seconds,
       'prior_full5K_source_truth_seconds':truth_seconds,
       'new_search_rows':5512,'prior_placement_search_rows':2005000,
       'formula':'2*(index_upper + 3*prior_source_truth + prior_full_graph*5512/2005000)+180; round upward to >=900 seconds',
       'calculated_seconds':raw,'fit_forecast_seconds':fit,
       'qualification_reserve_seconds':120,'scoring_reserve_seconds':480,
       'limit':'Forecast, not a hard runtime guarantee; unchanged controllers enforce original deadlines.',
       'sources':{str(p):sha(p) for p in [C/'support4m-graph-v1/launch.json',C/'support4m-graph-v1/worker.log',C/'support4m-graph-v1/preparation-complete.json',C/'density-2m-v1/source-truth/complete.json']}}
S.mkdir();INTENT.parent.mkdir();SOURCE.mkdir()
oldintent=C/'fresh-query-replication-intent-v1/intent.json'
intent=read(oldintent)
intent.update(status='registered_engine_correction_before_any_fresh_query_quality',utc=datetime.now(timezone.utc).isoformat(),
    projection='Original GPU FP32 native300K inference, TF32 disabled, original16384 batch shape and normalized FP16 roundtrip; unchanged affine/partial recipe.',
    correction={'failed_attempt':str(OLD),'failed_terminal_sha256':sha(OLD/'qualification-terminal.json'),
        'previous_intent_sha256':sha(oldintent),'reason':'CPU inference differed from original GPU evaluation by floating-point rounding. Match the actual frozen evaluator; do not relax exact witness parity.',
        'same_query_identities':True,'same_models_anchors_scoring_and_screens':True,
        'new_quality_seen':False,'storage_allowance_shared_gib':2,'no_deadline_extension':True},
    revised_cost_basis=basis,
    admission='GPU native and placement replay must remain bit-identical. Revised stage-based prior-cost forecast must fit both original deadlines; runtime and resource guards remain unchanged.')
new(INTENT,intent)
for name in ['data-preparation.json','query_store_rows.u32.npy','query_source_rows.u32.npy','query-metadata.json',
             'query-vectors.f32.npy','reference-witness-vectors.f32.npy','calibration-vectors.f32.npy']:
    os.link(OLD/name,S/name)
for p in (R/'fresh_query_replication_v1').glob('*.py'):
    s=p.read_text().replace('fresh-query-replication-v1','fresh-query-replication-v2').replace('fresh-query-replication-code-v1','fresh-query-replication-code-v2').replace('fresh-query-replication-intent-v1','fresh-query-replication-intent-v2')
    (SOURCE/p.name).write_text(s)
p=SOURCE/'prepare_code.py';s=p.read_text()
s=s.replace("intent=read(INTENT);assert sha(INTENT)==preparation['intent_sha256']", "intent=read(INTENT);assert intent['correction']['previous_intent_sha256']==preparation['intent_sha256']")
s=s.replace("inputs=dict(preparation['input_sha256']);", "inputs=dict(preparation['input_sha256']);inputs.update(intent['revised_cost_basis']['sources']);inputs[str(INTENT)]=sha(INTENT);inputs[str(C/'code-v1/campaign_dose.py')]=sha(C/'code-v1/campaign_dose.py');")
begin=s.index('    fit=1.5*');end=s.index('    whole=fit+480',begin)
s=s[:begin]+"    fit=intent['revised_cost_basis']['fit_forecast_seconds']\n"+s[end:]
s=s.replace("'forecast_basis':'1.5times the measured entire prior4M graph preparation plus fresh5K source-truth cost, then180s projection/setup and480s scoring/wrap. The prior graph cost includes the much larger4M graph and2M placement searches.'", "'forecast_basis':intent['revised_cost_basis']")
p.write_text(s)
p=SOURCE/'watch.py';s=p.read_text().replace("(py,'project_native.py',[],False)","(py,'project_native.py',[],True)");p.write_text(s)
p=SOURCE/'placement.py';s=p.read_text().replace("        records[str(d)]=record", "        if mode=='fresh':record['files']={f'{kind}-{d}d.f32.npy':sha(S/f'{kind}-{d}d.f32.npy') for kind in ['affine','selected']}\n        records[str(d)]=record");p.write_text(s)
p=SOURCE/'score_family.py';s=p.read_text().replace("    metadata=read(S/'query-metadata.json')", "    for d in [2,3]:\n        assert sha(S/f'native-{d}d.f32.npy')==read(S/'native-complete.json')['dimensions'][str(d)]['coordinate_sha256']\n        for n,h in read(S/'placement-complete.json')['dimensions'][str(d)]['files'].items():assert sha(S/n)==h\n    metadata=read(S/'query-metadata.json')");p.write_text(s)
launcher=(R/'launch_fresh_query_replication_v1.py').read_text().replace('fresh-query-replication-v1','fresh-query-replication-v2').replace('fresh-query-replication-code-v1','fresh-query-replication-code-v2').replace("reserve=60 if mode=='qualification' else 0","reserve=120 if mode=='qualification' else 0")
(R/'launch_fresh_query_replication_v2.py').write_text(launcher)
new(S/'recovery-preparation.json',{'utc':datetime.now(timezone.utc).isoformat(),'status':'registered',
    'source_sha256':sha(Path(__file__)),'intent_sha256':sha(INTENT),'cost_basis':basis,
    'same_prepared_data_hardlinked':True,'failed_v1_preserved':True,'final_test_queries_used':False})
print(json.dumps({'root':str(S),'intent_sha256':sha(INTENT),'fit_forecast_seconds':fit,'phase_calculation_seconds':raw}))
