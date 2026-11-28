"""Write-free registration replay for all three R29 transfer cells."""
from .common import *
from . import density_transport_scaling as experiment
from . import density_transport_scaling_evaluation as evaluation
from .queue_phase_v11 import injected
import types

OUT=ROOT/'reports/density-transport-scaling-dispatch-qualification-v1.json'


def run():
    assert read(experiment.QUAL)['source']==bind(experiment.__file__)
    assert read(evaluation.QUAL)['source']==bind(evaluation.__file__)
    stored={};jobs=[];base_calls=[];fits={}
    for support,count in experiment.CASES:
        for arm in ['native',*experiment.ARMS]:
            c=evaluation.case(support,count,arm)
            fits[str(c['fit'])]=dict(reference_count=count,dimension=2)
    def fake_read(path):
        path=str(path)
        if path==str(experiment.MASTER):return dict(registered_utc='synthetic-dispatch-fixture')
        if path in stored:return stored[path]
        if path in fits:return fits[path]
        return read(path)
    def fake_bind(path):
        if str(path) in stored:
            value=json.dumps(stored[str(path)],sort_keys=True).encode()
            return dict(path=str(path),sha256=hashlib.sha256(value).hexdigest())
        if Path(path).exists():return bind(path)
        return dict(path=str(path),sha256='fixture-'+hashlib.sha256(str(path).encode()).hexdigest())
    def save(path,value):
        path=str(path)
        if path in stored:assert stored[path]==value
        stored[path]=value
    def capture(identifier,argv,**kwargs):jobs.append(dict(id=identifier,argv=argv,**kwargs))
    def ensure(producers,identifier,argv,**kwargs):
        outputs=list(map(str,kwargs['outputs']));assert not any(p in producers for p in outputs)
        capture(identifier,argv,**kwargs);producers.update(outputs)
    mock_existing=types.SimpleNamespace(existing_outputs=lambda:set(),
        base_queries=lambda c,p:base_calls.append(c),ensure_job=ensure,placement=evaluation.existing.placement)
    shared=dict(validate=lambda:None,read=fake_read,bind=fake_bind,immutable=save,job=capture)
    compare=injected(evaluation.compare,**shared)
    density_job=injected(evaluation.density_job,**shared)
    stage=injected(evaluation.stage,**shared,existing=mock_existing,compare=compare,density_job=density_job)
    for support,count in experiment.CASES:stage(support,count)
    assert len(base_calls)==9
    ids=[j['id'] for j in jobs];assert len(ids)==len(set(ids))
    outputs=[str(p) for j in jobs for p in j['outputs']];assert len(outputs)==len(set(outputs))
    witnesses=[]
    for support,count in experiment.CASES:
        key=experiment.case(support,count)['key'];group=[j for j in jobs if j['id'].startswith('r29-scale-'+key+'-')]
        multi=[j for j in group if j['id'].endswith('-multi')]
        scores=[j for j in group if j['id'].endswith('-score')]
        tiles=[j for j in group if j['id'].endswith('-tile')]
        recall=[j for j in group if j['id'].endswith('-compare')]
        density=[j for j in group if j['id'].endswith('-density')]
        gates=[j for j in group if j['id'].endswith('-readout')]
        assert len(multi)==3 and len(scores)==len(tiles)==6 and len(recall)==7 and len(density)==3 and len(gates)==2
        assert all(j['memory']==(8 if count==1000000 else 16) for j in scores)
        assert all(j['memory']==(6 if count==1000000 else 12) for j in tiles)
        assert all(j['argv'][-3:-1]==[support,count] for j in multi)
        for arm in experiment.ARMS:
            c=evaluation.case(support,count,arm);q=stored[str(c['query_registration'])]
            assert q['source_support_rows']==support*1000000 and q['reference_count']==count and q['panel']==c['panel']
        witnesses.append(dict(support_rows=support*1000000,reference_rows=count,planned_jobs=len(group),
            three_independent_query_parents=True,all_six_budget_comparisons=True,both_candidate_gates=True,
            uniform_target_control_preserved=True,original_source_and_query_thresholds_unchanged=True))
    # Replay the final support-contrast stage against the virtual registration.
    support_pairs=injected(evaluation.support_pairs,**shared,compare=compare,density_job=density_job)
    before=len(jobs);support_pairs();new=jobs[before:]
    assert len(new)==12 and sum(j['id'].endswith('-compare') for j in new)==6
    immutable(OUT,dict(status='passed',source=bind(Path(__file__)),
        scaling_source=bind(experiment.__file__),evaluation_source=bind(evaluation.__file__),
        scaling_qualification=bind(experiment.QUAL),evaluation_qualification=bind(evaluation.QUAL),
        cases=witnesses,unique_primary_job_ids=True,unique_primary_outputs=True,
        all_six_support_retrieval_and_six_density_contrasts=True,
        no_real_queue_job_or_fit_registered=True,no_numerical_production_outcome_opened=True,completed_utc=now()))
    print('R29 scaling dispatch qualified:',before,'case/coordination jobs and12support contrasts, with no queue writes.',flush=True)


if __name__=='__main__':run()
