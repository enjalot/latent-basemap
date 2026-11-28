"""Persisted-JSON replay of the complete conditional R32 transfer dispatch."""
from .common import *
from . import linear_density_flow_scaling_evaluation as evaluation
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
import copy
import types


def run():
    experiment=evaluation.experiment;experiment.validate();evaluation.initial.validate();evaluation.inherited.validate()
    source_qualification=read(experiment.QUAL);assert source_qualification['source']==bind(experiment.__file__)
    stored={};jobs=[];base_calls=[];control_bindings=[];fit_records={}
    for support,count in experiment.CASES:
        native=evaluation.case(support,count,'native');parent=read(native['fit']);p=read(parent['partition']['path'])
        assert parent['reference_count']==count and p['source_support_rows']==support*1000000
        for arm in ['native','heat_radius','heat_uniform']:
            c=evaluation.case(support,count,arm);fit=read(c['fit'])
            assert fit['partition']==parent['partition'] and fit['query_source15']==parent['query_source15']
            assert fit['reference_count']==fit['fitted_rows']==count and fit['reference_role']==native['role']
            control_bindings.append(bind(c['fit']))
        for arm in evaluation.ARMS:
            c=evaluation.case(support,count,arm);assert not c['fit'].exists()
            fit_records[str(c['fit'])]=dict(parent,name=c['name'],arm=arm,
                registration=dict(path=str(c['registration']),sha256='fixture'),query_methods=experiment.full.heat_full.METHODS)
    admission_allowed=[False]
    def fake_read(path):
        key=str(path)
        if key==str(experiment.ADMISSION):return dict(transfer_admitted=admission_allowed[0],registration=bind(evaluation.initial.REG))
        if key==str(evaluation.QUAL):return dict(status='passed',source=bind(evaluation.__file__))
        if key in stored:return copy.deepcopy(stored[key])
        if key in fit_records:return copy.deepcopy(fit_records[key])
        return read(path)
    def fake_bind(path):
        key=str(path)
        if key in stored:
            return dict(path=key,sha256=hashlib.sha256(json.dumps(stored[key],sort_keys=True).encode()).hexdigest())
        if key in fit_records:return dict(path=key,sha256='fixture-'+hashlib.sha256(key.encode()).hexdigest())
        return bind(path) if Path(path).exists() else dict(path=key,sha256='fixture-'+hashlib.sha256(key.encode()).hexdigest())
    def save(path,value):
        key=str(path);normalized=json.loads(json.dumps(value,sort_keys=True,allow_nan=False))
        if key in stored:assert stored[key]==normalized,(key,'persisted JSON changed')
        stored[key]=normalized
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=kwargs.get('gpu',False),is_fit=kwargs.get('fit',False),
            seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],
            expected_outputs=list(map(str,kwargs['outputs'])),env=kwargs.get('env',{}))
        validate_job(spec,read(ROOT/'campaign.json'));save(ROOT/'specs'/(identifier+'.job.json'),spec)
        jobs.append(dict(spec=spec,dependencies=list(map(str,kwargs['dependencies']))))
    shared=dict(validate=lambda *args:None,read=fake_read,bind=fake_bind,immutable=save,job=capture)
    source_stage=injected(experiment.stage,**shared)
    try:source_stage()
    except AssertionError:pass
    else:raise AssertionError('False initial gate admitted scale jobs')
    assert not stored and not jobs
    admission_allowed[0]=True;source_stage();source_jobs=len(jobs);assert source_jobs==12
    for fp,fit in fit_records.items():
        c=next(evaluation.case(s,n,a) for s,n in experiment.CASES for a in evaluation.ARMS
            if str(evaluation.case(s,n,a)['fit'])==fp)
        fit['registration']=fake_bind(c['registration']);r=fake_read(c['registration'])
        assert r['query_methods']==fit['query_methods']==experiment.full.heat_full.METHODS
    admission=evaluation.existing.admission.adapted()[0]
    def base(c,producers):
        base_calls.append(c)
        injected(admission,**shared)(c['name'])
    existing=types.SimpleNamespace(**dict(evaluation.existing.__dict__,existing_outputs=lambda:set(),base_queries=base))
    compare=injected(evaluation.compare,**shared);density_job=injected(evaluation.density_job,**shared)
    stage=injected(evaluation.stage,**shared,existing=existing,compare=compare,density_job=density_job)
    cases=[]
    for support,count in experiment.CASES:
        before=len(jobs);stage(support,count);new=jobs[before:];c=experiment.case(support,count)
        assert len([v for v in new if v['spec']['id'].endswith('-readout')])==2
        for arm in evaluation.ARMS:
            target=evaluation.case(support,count,arm);qr=fake_read(target['query_registration'])
            assert qr['source_support_rows']==support*1000000 and qr['reference_count']==count
            assert qr['query_methods']==evaluation.starts.METHODS and qr['panel']==c['panel']
            gate=next(v for v in new if v['spec']['id']=='r32-scale-'+target['key']+'-readout')
            heat=evaluation.case(support,count,arm.replace('linear','heat'))
            assert str(evaluation.paths.tile_path(heat,evaluation.PRIMARY)) in gate['dependencies']
            assert len([p for p in gate['dependencies'] if 'density-comparison' in p])==2
        for v in new:
            s=v['spec']
            if s['argv'][2]==MODULE+'.linear_density_flow_scaling_evaluation' and s['argv'][3]=='score':
                assert s['memory_gib']==(8 if count==1000000 else 16)
            if s['argv'][2]==MODULE+'.linear_density_flow_scaling_evaluation' and s['argv'][3]=='density':
                assert s['argv'][7] in ['native','heat_radius','heat_uniform','linear_radius','linear_uniform']
        cases.append(dict(support_rows=support*1000000,reference_rows=count,virtual_evaluation_jobs=len(new),
            both_source_targets_and_all_controls=True,base_method_registration_present=True))
    before=len(jobs)
    injected(evaluation.support_pairs,**shared,compare=compare,density_job=density_job)()
    assert len(jobs)-before==8 and len(base_calls)==6
    identifiers=[v['spec']['id'] for v in jobs]
    outputs=[p for v in jobs for p in v['spec']['expected_outputs']]
    assert len(identifiers)==len(set(identifiers)) and len(outputs)==len(set(outputs))
    for function in [evaluation.inherited.place,evaluation.inherited.score,evaluation.inherited.density,evaluation.initial.readout]:
        assert injected(function).__code__ is function.__code__
    # The primary all-budget gate remains exactly the qualified initial one.
    assert read(evaluation.initial.QUAL)['all_six_query_guards_and_tile_guard_checked']
    assert fake_read(evaluation.REG)['gates']==read(evaluation.initial.REG)['gates']
    immutable(evaluation.QUAL,dict(status='passed',source=bind(evaluation.__file__),qualification_source=bind(Path(__file__)),
        bindings=[bind(m.__file__) for m in [experiment,evaluation.initial,evaluation.inherited,evaluation.existing,
            evaluation.starts,evaluation.inherited.repaired,evaluation.inherited.scorer,evaluation.paths]],
        source_qualification=bind(experiment.QUAL),initial_gate_qualification=bind(evaluation.initial.QUAL),
        control_fit_bindings=control_bindings,cases=cases,write_free_source_jobs=source_jobs,
        write_free_total_jobs=len(jobs),inherited_base_admission_calls=len(base_calls),support_contrast_jobs=8,
        shared_registration_replayed_after_JSON_roundtrip=True,false_initial_gate_rejected_before_any_jobs=True,
        base_and_multistart_method_registration_contracts_checked=True,
        unchanged_place_score_density_and_readout_code_objects=True,
        native_and_matched_heat_density_and_all_six_query_guards=True,
        no_new_production_transfer_outcome_opened=True,no_real_queue_job_registered=True,completed_utc=now()))
    print('R32 complete conditional dispatch qualified:',len(jobs),'virtual jobs including six full base-query admissions.',flush=True)


if __name__=='__main__':run()
