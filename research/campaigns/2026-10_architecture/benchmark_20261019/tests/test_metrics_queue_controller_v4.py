import json
from experiments.benchmark_20261019.metrics_queue_controller_v3 import SCHEMA, check_candidate, execute
import pytest

def fixture(tmp_path, *, active=(), candidate_threads=1, candidate_mem=2, owned=None,
            outputs_exist=False, guard_status='passed', metrics_caps=None, global_caps=None):
    cid='candidate-score-v1'
    spec={'id':cid,'threads':candidate_threads,'memory_gib':candidate_mem,
          'expected_outputs':[str(tmp_path/'result.json')],'gpu':False}
    sp=tmp_path/'candidate.job.json';sp.write_text(json.dumps(spec))
    owned=owned or [cid]+[x['id'] for x in active]
    r={'schema':SCHEMA,'candidate_id':cid,'campaign_root':str(tmp_path),
       'metrics_owned_job_ids':owned,
       'metrics_active_job_ids':[x['id'] for x in active if x['id'] in owned],
       'expected_live_scheduler_ids':[x['id'] for x in active],
       'metrics_caps':metrics_caps or {'threads':10,'memory_gib':20},
       'global_caps':global_caps or {'threads':24,'memory_gib':88},
       'required_guard_reports':[]}
    if guard_status:
        g=tmp_path/'guard.json';g.write_text(json.dumps({'status':guard_status,'failures':[]}));r['required_guard_reports']=[str(g)]
    if outputs_exist:(tmp_path/'result.json').write_text('occupied')
    return sp,r

def test_admits_within_expanded_pool(tmp_path):
    active=[{'id':f'metrics-{i}','threads':2,'memory_gib':4,'spec_path':str(i)} for i in range(4)]
    sp,r=fixture(tmp_path,active=active)
    d=check_candidate(sp,r,[dict(x,pid=i+1) for i,x in enumerate(active)])
    assert d['metrics_after_launch_reserved']=={'threads':9,'memory_gib':18}

def test_admits_exact_hard_metrics_caps(tmp_path):
    sp,r=fixture(tmp_path,candidate_threads=10,candidate_mem=20)
    d=check_candidate(sp,r,[])
    assert d['metrics_after_launch_reserved']=={'threads':10,'memory_gib':20}

@pytest.mark.parametrize('field,value',[('threads',11),('memory_gib',21)])
def test_rejects_metrics_reservation_above_expanded_hard_cap(tmp_path,field,value):
    sp,r=fixture(tmp_path,candidate_threads=value if field=='threads' else 1,
                 candidate_mem=value if field=='memory_gib' else 2)
    with pytest.raises(ValueError,match='metrics pool reservation'):
        check_candidate(sp,r,[])

@pytest.mark.parametrize('caps',[{'threads':25,'memory_gib':88},{'threads':24,'memory_gib':88.1}])
def test_global_hard_caps_remain_unchanged(tmp_path,caps):
    sp,r=fixture(tmp_path,global_caps=caps)
    with pytest.raises(ValueError,match='global_caps may not exceed hard cap'):
        check_candidate(sp,r,[])

def test_rejects_registry_raising_metrics_caps(tmp_path):
    sp,r=fixture(tmp_path,metrics_caps={'threads':11,'memory_gib':20})
    with pytest.raises(ValueError,match='metrics_caps may not exceed hard cap'):
        check_candidate(sp,r,[])

def test_rejects_wrong_versioned_registry(tmp_path):
    sp,r=fixture(tmp_path);r['schema']='metrics-queue-registry-v2'
    with pytest.raises(ValueError,match='wrong queue registry schema'):
        check_candidate(sp,r,[])

def test_execute_does_not_launch_after_overrun(tmp_path):
    active=[{'id':f'metrics-{i}','threads':2,'memory_gib':4,'spec_path':str(i)} for i in range(5)]
    sp,r=fixture(tmp_path,active=active);rp=tmp_path/'registry.json';rp.write_text(json.dumps(r));calls=[]
    with pytest.raises(ValueError,match='metrics pool reservation'):
        execute(sp,rp,tmp_path/'decision.json',discover=lambda:[dict(x,pid=i+1) for i,x in enumerate(active)],launch=lambda a:calls.append(a) or 0)
    assert calls==[]
