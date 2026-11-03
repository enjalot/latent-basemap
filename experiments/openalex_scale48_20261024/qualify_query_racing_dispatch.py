"""Write-free full-roster dispatch and independent request orchestration checks."""
from .common import *
from . import query_racing as experiment
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
import numpy as np


def run():
    assert read(experiment.qualification.QUAL)['core']==bind(experiment.core.__file__)
    stored={};jobs=[]
    def fake_bind(path):
        key=str(path)
        if key in stored:return dict(path=key,sha256=hashlib.sha256(json.dumps(stored[key],sort_keys=True).encode()).hexdigest())
        if Path(path).exists():return bind(path)
        return dict(path=key,sha256='fixture-'+hashlib.sha256(key.encode()).hexdigest())
    def fake_read(path):
        key=str(path)
        if key==str(experiment.BASE/'transfer-admitted.json'):
            return dict(transfer_admitted=True,registration=fake_bind(experiment.MASTER))
        if key in stored:return stored[key]
        return read(path)
    def save(path,value):
        key=str(path);assert key not in stored;stored[key]=value
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=kwargs.get('gpu',False),is_fit=kwargs.get('fit',False),
            seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],
            expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(dict(id=identifier,argv=argv,**kwargs))
    shared=dict(validate=lambda:None,read=fake_read,bind=fake_bind,immutable=save,job=capture)
    compare=injected(experiment.comparison_job,**shared)
    stage=injected(experiment.stage,**shared,comparison_job=compare)
    for support,count in experiment.CASES:stage(support,count)
    assert len(jobs)==57
    ids=[j['id'] for j in jobs];assert len(ids)==len(set(ids))
    outputs=[str(p) for j in jobs for p in j['outputs']];assert len(outputs)==len(set(outputs))
    witnesses=[]
    for support,count in experiment.CASES:
        c=experiment.case(support,count);group=[j for j in jobs if j['id'].startswith('r30-'+c['key']+'-')]
        assert len(group)==14
        assert sum(j['id'].endswith('-score') for j in group)==3
        assert sum(j['id'].endswith('-tile') for j in group)==3
        spec=stored[str(c['registration'])]
        assert spec['reference_count']==count and spec['source_support_rows']==support*1000000
        assert spec['baseline']==experiment.BASELINE and spec['initial']==experiment.INITIAL
        scores=[j for j in group if j['id'].endswith('-score')]
        assert all(j['memory']==(8 if count==1000000 else 16) for j in scores)
        gates=[j for j in group if j['id'].endswith('-readout')];assert len(gates)==1
        assert experiment.inherited.tile_path(c,experiment.BASELINE) in gates[0]['dependencies']
        witnesses.append(dict(support_rows=support*1000000,reference_rows=count,jobs=len(group),
            all_three_arms_and_pairwise_controls=True,matched_four_start_global_and_tile_control=True,
            parent_fit=fake_bind(c['fit'])))
    # Full orchestration replays every numerical output, excluding measured time.
    rng=np.random.default_rng(30027);points=rng.uniform(.05,.95,(64,2));rows=np.array([0,1,2])
    positives=np.asarray([points[rng.choice(64,15,replace=False)] for _ in rows]);initial=positives[:,0]
    args=(rows,points,positives,initial,np.full(3,.04),np.zeros((3,2)),np.ones((3,2)))
    first=dict(experiment.task(args));reverse=dict(experiment.task((rows[::-1],points,*[v[::-1] for v in args[2:]])))
    for i,row in enumerate(rows):
        single=dict(experiment.task((rows[i:i+1],points,*[v[i:i+1] for v in args[2:]])))
        for arm in experiment.ARMS:
            for key,value in first[int(row)][arm].items():
                if key in ['wall_seconds','cpu_seconds']:continue
                np.testing.assert_array_equal(value,reverse[int(row)][arm][key])
                np.testing.assert_array_equal(value,single[int(row)][arm][key])
    immutable(experiment.QUAL,dict(status='passed',source=bind(Path(__file__)),producer=bind(experiment.__file__),
        core_qualification=bind(experiment.qualification.QUAL),cases=witnesses,job_count=len(jobs),
        unique_ids_and_outputs=True,scheduler_spec_validation_passed=True,
        rotated_arm_order_independent_single_and_reversed_request_replays=True,
        all_three_candidates_retained=True,no_real_queue_jobs_or_placements_written=True,
        no_new_production_query_outcomes_opened=True,completed_utc=now()))
    print('R30 dispatch qualified: 57 virtual jobs and independent per-request orchestration.',flush=True)


if __name__=='__main__':run()
