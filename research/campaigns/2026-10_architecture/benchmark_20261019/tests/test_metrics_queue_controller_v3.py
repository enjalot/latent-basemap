import json
from experiments.benchmark_20261019.metrics_queue_controller_v2 import SCHEMA, check_candidate, execute
import pytest

def fixture(tmp_path, *, active=(), candidate_threads=1, candidate_mem=2, owned=None, outputs_exist=False, guard_status='passed'):
    cid='candidate-score-v1'; spec={'id':cid,'threads':candidate_threads,'memory_gib':candidate_mem,'expected_outputs':[str(tmp_path/'result.json')],'gpu':False}
    sp=tmp_path/'candidate.job.json';sp.write_text(json.dumps(spec));owned=owned or [cid]+[x['id'] for x in active]
    r={'schema':SCHEMA,'candidate_id':cid,'campaign_root':str(tmp_path),'metrics_owned_job_ids':owned,'metrics_active_job_ids':[x['id'] for x in active if x['id'] in owned],'expected_live_scheduler_ids':[x['id'] for x in active],'metrics_caps':{'threads':6,'memory_gib':12},'global_caps':{'threads':24,'memory_gib':88},'required_guard_reports':[]}
    if guard_status:
        g=tmp_path/'guard.json';g.write_text(json.dumps({'status':guard_status,'failures':[]}));r['required_guard_reports']=[str(g)]
    if outputs_exist:(tmp_path/'result.json').write_text('occupied')
    return sp,r

def test_admits_under_both_pools(tmp_path):
    active=[{'id':'metrics-score-a','threads':4,'memory_gib':8,'spec_path':'a'}];sp,r=fixture(tmp_path,active=active);d=check_candidate(sp,r,[dict(active[0],pid=10)])
    assert d['metrics_after_launch_reserved']=={'threads':5,'memory_gib':10} and d['global_after_launch_reserved']=={'threads':5,'memory_gib':10}

def test_rejects_metrics_pool_overrun(tmp_path):
    a=[{'id':f'metrics-{i}','threads':2,'memory_gib':4,'spec_path':str(i)} for i in range(3)];sp,r=fixture(tmp_path,active=a)
    with pytest.raises(ValueError,match='metrics pool reservation'):check_candidate(sp,r,[dict(x,pid=i+1) for i,x in enumerate(a)])

def test_rejects_global_overrun(tmp_path):
    a=[{'id':f'other-{i}','threads':4,'memory_gib':20,'spec_path':str(i)} for i in range(5)];sp,r=fixture(tmp_path,active=a,owned=['candidate-score-v1'])
    with pytest.raises(ValueError,match='global reservation'):check_candidate(sp,r,[dict(x,pid=i+1) for i,x in enumerate(a)])

def test_rejects_live_snapshot_change(tmp_path):
    sp,r=fixture(tmp_path)
    with pytest.raises(ValueError,match='live scheduler IDs changed'):check_candidate(sp,r,[{'id':'unexpected','threads':1,'memory_gib':1,'pid':9}])

def test_rejects_candidate_absent_from_owned_registry(tmp_path):
    sp,r=fixture(tmp_path,owned=['different']);
    with pytest.raises(ValueError,match='not uniquely listed'):check_candidate(sp,r,[])

def test_rejects_failed_dependency_guard(tmp_path):
    sp,r=fixture(tmp_path,guard_status='failed')
    with pytest.raises(ValueError,match='did not pass'):check_candidate(sp,r,[])

def test_rejects_existing_output(tmp_path):
    sp,r=fixture(tmp_path,outputs_exist=True)
    with pytest.raises(ValueError,match='outputs already exist'):check_candidate(sp,r,[])

def test_execute_does_not_launch_after_rejection(tmp_path):
    sp,r=fixture(tmp_path,outputs_exist=True);rp=tmp_path/'registry.json';rp.write_text(json.dumps(r));calls=[]
    with pytest.raises(ValueError,match='outputs already exist'):execute(sp,rp,tmp_path/'decision.json',discover=lambda:[],launch=lambda a:calls.append(a) or 0)
    assert calls==[]

def test_execute_records_decision_before_one_launch(tmp_path):
    sp,r=fixture(tmp_path);rp=tmp_path/'registry.json';rp.write_text(json.dumps(r));dp=tmp_path/'decision.json';calls=[]
    result=execute(sp,rp,dp,discover=lambda:[],launch=lambda a:calls.append((a,dp.exists())) or 0)
    assert result['scheduler_returncode']==0 and len(calls)==1 and calls[0][1]
    assert json.loads(dp.read_text())['decision']=='admitted'


def test_rejects_registry_raising_hard_pool_caps(tmp_path):
    sp,r=fixture(tmp_path);r['metrics_caps']={'threads':99,'memory_gib':100}
    with pytest.raises(ValueError,match='hard cap'):check_candidate(sp,r,[])

def test_rejects_gpu_candidate(tmp_path):
    sp,r=fixture(tmp_path);d=json.loads(sp.read_text());d['gpu']=True;sp.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='gpu=false'):check_candidate(sp,r,[])

@pytest.mark.parametrize('field,value',[('threads',0),('threads',-1),('memory_gib',0),('memory_gib',float('nan'))])
def test_rejects_nonpositive_or_nonfinite_candidate_resources(tmp_path,field,value):
    sp,r=fixture(tmp_path);d=json.loads(sp.read_text());d[field]=value;sp.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='positive finite'):check_candidate(sp,r,[])

def test_rejects_invalid_live_job_resources(tmp_path):
    sp,r=fixture(tmp_path);r['metrics_owned_job_ids']=['candidate-score-v1','metrics-score-a'];r['metrics_active_job_ids']=['metrics-score-a'];r['expected_live_scheduler_ids']=['metrics-score-a']
    live=[{'id':'metrics-score-a','threads':0,'memory_gib':1,'spec_path':'a','pid':1}]
    with pytest.raises(ValueError,match='positive finite'):check_candidate(sp,r,live)
