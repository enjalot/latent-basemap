"""All real source-probe bindings and write-free resource/gate replay for R32."""
from .common import *
from . import linear_density_flow_probe as experiment
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
import numpy as np


def run():
    experiment.prior.validate();q=read(experiment.qualification.QUAL)
    assert q['status']=='passed' and q['core']==bind(experiment.core.__file__)
    intent=read(experiment.INTENT);prior=read(experiment.prior.MASTER)
    assert intent['initial_scope']['parent_fit']==prior['parent_fit']
    owners=[];seen=[]
    for owner in intent['initial_scope']['owner_ids']:
        folder=experiment.prior.BASE/'owners'/f'{owner:04d}';ip=folder/'input.json';fp=folder/'fit.json'
        i,f=read(ip),read(fp);assert i['registration']==f['registration']==bind(experiment.prior.MASTER)
        assert f['input']==bind(ip) and i['owner']==f['owner']==owner and f['ownership_violations']==0
        for b in [i['arrays'],f['arrays']]:assert bind(b['path'])==b
        with np.load(i['arrays']['path']) as a:
            n=i['population'];assert a['world'].shape==(n,2) and a['positives'].shape==(n,15)
            assert (a['rows']<1000000).all() and ((a['world']>=a['lower'])&(a['world']<a['upper'])).all()
            assert np.isfinite(a['source_radius']).all() and np.isfinite(a['map_radius']).all()
            seen.extend(a['rows'].tolist())
        with np.load(f['arrays']['path']) as a:
            assert a['diffusion_radius'].shape==a['diffusion_uniform'].shape==(n,2)
        owners.append(dict(owner=owner,population=n,input=bind(ip),original_fit=bind(fp)))
    assert len(owners)==16 and len(seen)==len(set(seen)) and [v['owner'] for v in owners]==prior['owners']
    assert all(experiment.checks(-.001,-.001,.005,.75,.75).values())
    for index,bad in enumerate([-.001001,-.001001,.004999,.750001,.750001]):
        values=[-.001,-.001,.005,.75,.75];values[index]=bad
        assert not all(experiment.checks(*values).values())
    n=16;axis=(np.arange(n)+.5)/n;field=1+.2*np.cos(np.pi*axis[:,None])*np.cos(np.pi*axis[None,:])
    unit=np.array([[0,0],[0,1],[1,0],[1,1],[.13,.78],[.4,.6]],np.float64);lower=np.array([-2.,4.]);upper=np.array([6.,8.])
    world=lower+unit*(upper-lower);replays=[]
    for kind,module in [('heat',experiment.heat),('linear',experiment.core)]:
        value,receipt=experiment.world_flow(world,lower,upper,field,kind)
        expected,record=module.transport((world-lower)/(upper-lower),field)
        expected=np.minimum(np.maximum(lower+expected*(upper-lower),lower),np.nextafter(upper,lower))
        np.testing.assert_array_equal(value,expected);assert receipt==record
        reverse,_=experiment.world_flow(world[::-1],lower,upper,field,kind);np.testing.assert_array_equal(value,reverse[::-1])
        assert ((value>=lower)&(value<upper)).all();replays.append(kind)
    stored={};jobs=[]
    qualified=dict(status='passed',owners=owners,bound_sources=[])
    def fake_bind(path):return bind(path) if Path(path).exists() else dict(path=str(path),sha256='fixture')
    def fake_read(path):return qualified if Path(path)==experiment.QUAL else read(path)
    def publish(path,value):stored[str(path)]=json.loads(json.dumps(value,sort_keys=True,allow_nan=False))
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=kwargs.get('gpu',False),is_fit=kwargs.get('fit',False),
            seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],
            expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(dict(spec=spec,dependencies=list(map(str,kwargs['dependencies']))))
    injected(experiment.stage,validate=lambda:None,read=fake_read,bind=fake_bind,immutable=publish,job=capture)()
    assert len(jobs)==2 and all(not v['spec']['gpu'] for v in jobs)
    assert jobs[0]['spec']['is_fit'] and str(experiment.BASE/'fits.json') in jobs[1]['dependencies']
    registered=stored[str(experiment.MASTER)]
    assert registered['source_screen_gate']==intent['source_screen_gate'] and registered['owners']==owners
    assert registered['prospective_full_query_gate']==intent['prospective_full_query_gate']
    sources=[experiment.core,experiment.heat,experiment.prior,experiment.qualification]
    immutable(experiment.QUAL,dict(status='passed',source=bind(Path(__file__)),producer=bind(experiment.__file__),
        intent=bind(experiment.INTENT),core_qualification=bind(experiment.qualification.QUAL),owners=owners,
        bound_sources=[bind(m.__file__) for m in sources]+[bind(Path(experiment.__file__).with_name('adaptive_reference_core.py'))],
        all_sixteen_original_source_inputs_and_heat_outputs_bound=True,distinct_reference_rows=len(seen),
        unchanged_targets_and_halfopen_world_conversion_replayed=replays,source_gate_boundary_checks=True,
        write_free_dispatch_jobs=len(jobs),no_actual_new_flow_output_or_query_truth_opened=True,
        no_query_or_scale_job_installed=True,completed_utc=now()))
    print('R32 dispatch qualified:',len(seen),'reference-only rows,16owners,2virtual jobs.',flush=True)


if __name__=='__main__':run()
