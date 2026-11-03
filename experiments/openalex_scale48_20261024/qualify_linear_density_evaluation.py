"""Native/heat control identities, exact gate boundaries and write-free query dispatch."""
from .common import *
from . import linear_density_flow_evaluation as evaluation
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
import types
import copy


def run():
    evaluation.experiment.validate();evaluation.original.validate()
    full=read(evaluation.experiment.OUT);assembled=read(evaluation.experiment.ASSEMBLED)
    assert full['full_owner_replication_admitted'] and assembled['independent_query_evaluation_admitted']
    gates=read(evaluation.probe.INTENT)['prospective_full_query_gate']
    record=dict(differences=[-.001]+[0.]*5,ci95=[[-.002,.01] for _ in range(6)])
    tile=[[-.002,.01] for _ in range(6)]
    native=dict(estimates=[.4,.41,.01],interval95=[[.3,.5],[.3,.5],[1e-9,.02]])
    heat=dict(estimates=[.4,.399,-.001],interval95=[[.3,.5],[.3,.5],[-.002,.01]])
    assert all(evaluation.checks(record,tile,native,heat,.75,gates).values())
    for j in range(6):
        changed=copy.deepcopy(record);changed['ci95'][j][0]=-.0020001
        assert not all(evaluation.checks(changed,tile,native,heat,.75,gates).values())
    for pair,key,index,bad in [(native,'estimates',2,.009999),(native,'estimates',2,None),
            (heat,'estimates',2,-.001001),(heat,'estimates',2,None)]:
        changed=copy.deepcopy(pair);changed[key][index]=bad
        a,b=(changed,heat) if pair is native else (native,changed)
        assert not all(evaluation.checks(record,tile,a,b,.75,gates).values())
    for pair,bad in [(native,0.),(heat,-.0020001)]:
        changed=copy.deepcopy(pair);changed['interval95'][2][0]=bad
        a,b=(changed,heat) if pair is native else (native,changed)
        assert not all(evaluation.checks(record,tile,a,b,.75,gates).values())
    assert not all(evaluation.checks(record,tile,native,heat,.750001,gates).values())
    changed=copy.deepcopy(record);changed['differences'][0]=-.001001
    assert not all(evaluation.checks(changed,tile,native,heat,.75,gates).values())
    changed=copy.deepcopy(tile);changed[0][0]=-.0020001
    assert not all(evaluation.checks(record,changed,native,heat,.75,gates).values())
    parent=read(evaluation.case('native')['fit']);bindings=[]
    for arm in ['native','heat_radius','heat_uniform',*evaluation.ARMS]:
        c=evaluation.case(arm);f=read(c['fit']);assert f['reference_count']==f['fitted_rows']==1000000 and f['dimension']==2
        for key in ['partition','query_source15']:assert f[key]==parent[key]
        assert not f['query_interactions'] and f['query_rows_in_affinities']==f['query_rows_in_repulsion']==0
        if arm in evaluation.ARMS:
            assert f['native_reference_fit']==bind(evaluation.case('native')['fit'])
            assert assembled['fits'][arm]==bind(c['fit'])
            assert not evaluation.original.inherited.density_path(c).exists()
            assert all(not evaluation.original.inherited.score_path(c,m).exists() for m in evaluation.original.starts.METHODS)
        else:
            for p in [evaluation.original.inherited.score_path(c,evaluation.PRIMARY),
                    evaluation.original.inherited.tile_path(c,evaluation.PRIMARY),evaluation.original.inherited.density_path(c)]:
                assert p.exists();bindings.append(bind(p))
        bindings.append(bind(c['fit']))
    stored={};jobs=[];base_calls=[]
    def fake_read(path):
        if Path(path)==evaluation.QUAL:return dict(status='passed')
        return stored[str(path)] if str(path) in stored else read(path)
    def fake_bind(path):
        if str(path) in stored:return dict(path=str(path),sha256=hashlib.sha256(json.dumps(stored[str(path)],sort_keys=True).encode()).hexdigest())
        return bind(path) if Path(path).exists() else dict(path=str(path),sha256='fixture')
    def publish(path,value):
        path=str(path);assert path not in stored;stored[path]=json.loads(json.dumps(value,sort_keys=True,allow_nan=False))
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=kwargs.get('gpu',False),is_fit=kwargs.get('fit',False),
            seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],
            expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(dict(spec=spec,dependencies=list(map(str,kwargs['dependencies']))))
    existing=types.SimpleNamespace(**dict(evaluation.original.existing.__dict__,
        existing_outputs=lambda:set(),base_queries=lambda c,p:base_calls.append(c)))
    original=types.SimpleNamespace(**dict(evaluation.original.__dict__,existing=existing))
    shared=dict(validate=lambda:None,read=fake_read,bind=fake_bind,immutable=publish,job=capture,original=original)
    comparison=injected(evaluation.comparison,**shared);density_job=injected(evaluation.density_job,**shared)
    injected(evaluation.stage,**shared,comparison=comparison,density_job=density_job)()
    assert len(base_calls)==2 and {c['arm'] for c in base_calls}==set(evaluation.ARMS)
    assert len(jobs)==31
    ids=[r['spec']['id'] for r in jobs];outputs=[p for r in jobs for p in r['spec']['expected_outputs']]
    assert len(ids)==len(set(ids)) and len(outputs)==len(set(outputs))
    assert sum(r['spec']['gpu'] for r in jobs)==4
    for arm in evaluation.ARMS:
        c=evaluation.case(arm);r=stored[str(c['query_registration'])]
        assert r['reference_count']==1000000 and r['source_support_rows']==2000000
        gate=next(r for r in jobs if r['spec']['id']=='r32-'+arm+'-readout')
        assert str(evaluation.original.inherited.tile_path(evaluation.case(arm.replace('linear','heat')),evaluation.PRIMARY)) in gate['dependencies']
        assert len([p for p in gate['dependencies'] if 'density-comparison' in p])==2
    for fn in [evaluation.original.place,evaluation.original.score,evaluation.original.density]:assert injected(fn).__code__ is fn.__code__
    modules=[evaluation.experiment,evaluation.probe,evaluation.original,evaluation.original.starts,
        evaluation.original.repaired,evaluation.original.scorer,evaluation.original.existing,
        evaluation.original.inherited,evaluation.original.tile_pair]
    immutable(evaluation.QUAL,dict(status='passed',producer=bind(evaluation.__file__),
        source=bind(evaluation.__file__),qualification_source=bind(Path(__file__)),
        full_source_result=bind(evaluation.experiment.OUT),assembled=bind(evaluation.experiment.ASSEMBLED),
        bound_sources=[bind(m.__file__) for m in modules],parent_and_control_bindings=bindings,
        both_new_maps_share_native_partition_and_source_anchors=True,
        native_and_matching_heat_density_controls_required=True,all_six_query_guards_and_tile_guard_checked=True,
        undefined_density_and_nonpositive_native_lower_rejected=True,CPU_guard_boundary_checked=True,
        inherited_placement_score_and_density_code_objects_preserved=True,
        write_free_primary_jobs=len(jobs),inherited_base_query_admission_calls=len(base_calls),
        unique_outputs_and_valid_resources=True,persisted_JSON_metadata_replay=True,
        no_actual_new_query_or_exact_density_result_opened=True,no_real_jobs_written=True,completed_utc=now()))
    print('R32 query evaluation qualified:31virtual jobs plus two existing base-query admission calls.',flush=True)


if __name__=='__main__':run()
