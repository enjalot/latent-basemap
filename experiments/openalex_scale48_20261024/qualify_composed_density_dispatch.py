"""Six frozen controls, synthetic ten-arm R35 workers and bounded dispatch."""
from .common import *
from . import composed_density_transport_probe as experiment
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import numpy as np
import tempfile


def run():
    experiment.previous.validate();q=read(experiment.qualification.QUAL)
    assert q['status']=='passed' and q['core']==bind(experiment.core.__file__)
    intent=read(experiment.INTENT);original=read(experiment.linear.MASTER);fits=read(experiment.previous.BASE/'fits.json')
    assert fits['registration']==bind(experiment.previous.MASTER) and intent['arms']==experiment.ARMS
    original_inputs={v['owner']:v for v in original['owners']};owners=[];control_replays=0;reference_rows=0
    for b in fits['owners']:
        assert bind(b['path'])==b;control=read(b['path']);owner=control['owner'];row=original_inputs[owner];i=read(row['input']['path'])
        assert control['registration']==bind(experiment.previous.MASTER) and control['input']==row['input']
        for bound in [row['input'],i['arrays'],control['arrays']]:assert bind(bound['path'])==bound
        with np.load(i['arrays']['path']) as a:
            world=a['world'];h=a['source_radius'];l=a['map_radius'];lo=a['lower'];hi=a['upper'];rows=a['rows']
        assert len(rows)==control['population']==i['population'] and len(np.unique(rows))==len(rows)
        assert ((rows>=0)&(rows<1000000)).all() and ((world>=lo)&(world<hi)).all()
        with np.load(control['arrays']['path']) as a:
            for arm in experiment.previous.ARMS:
                field,details=experiment.fields.density_field((world-lo)/(hi-lo),h,l,target=experiment.TARGETS[arm],strength=.25,size=48,sigma=1.5)
                assert details==control['field_details'][experiment.TARGETS[arm]]
                value,_=experiment.world_transform(world,lo,hi,field,arm)
                np.testing.assert_array_equal(value,a[arm]);control_replays+=1
        owners.append(dict(owner=owner,population=i['population'],input=row['input'],linear_fit=control['original_linear_fit'],triangular_fit=b));reference_rows+=len(rows)
    assert len(owners)==len(original_inputs)==16 and reference_rows==31403
    gate=intent['source_screen_gate'];boundary=[gate['minimum_source_B15_difference_from_linear'],gate['minimum_radius_proxy_difference_from_linear'],
        gate['minimum_radius_proxy_advantage_over_same_order_uniform'],gate['maximum_total_transport_CPU_ratio_to_linear'],gate['maximum_median_owner_transport_CPU_ratio_to_linear'],gate['maximum_owner_residual_relative_mass_error']]
    assert all(experiment.checks(*boundary).values())
    for j in range(6):
        bad=boundary.copy();bad[j]+=(-1e-8 if j<3 else 1e-8);assert not all(experiment.checks(*bad).values())
    rng=np.random.default_rng(35125);synthetic_records=[]
    with tempfile.TemporaryDirectory(prefix='r35-worker-qualification-',dir=ROOT/'data') as tmp:
        folder=Path(tmp);master=folder/'registration.json';base=folder/'outputs';out=folder/'summary.json';fixture_owners=[];input_data={}
        for owner in [0,7]:
            n=64;lo=np.array([.03+owner/10,.17]);hi=lo+[.07,.31];unit=rng.uniform(.01,.99,(n,2));unit[0]=[0.,0.]
            world=lo+unit*(hi-lo);source=rng.normal(size=(n,5));positive=cKDTree(source).query(source,k=16)[1][:,1:]
            h=cKDTree(source).query(source,k=16)[0][:,1:].mean(1);l=experiment.fields.map_radius(world);rows=np.arange(n)+owner*100
            p=folder/f'input-{owner}.npz';np.savez(p,world=world,source_radius=h,map_radius=l,lower=lo,upper=hi,positives=positive,rows=rows)
            ip=folder/f'input-{owner}.json';immutable(ip,dict(status='complete',owner=owner,population=n,arrays=bind(p),native_source_recall_sum=float(experiment.recall(world,positive).sum())))
            expected={};details={}
            for arm in experiment.previous.ARMS:
                field,d=experiment.fields.density_field(unit,h,l,target=experiment.TARGETS[arm],strength=.25,size=48,sigma=1.5)
                # Actual world normalization can round by an ulp; the production control uses that same normalization.
                field,d=experiment.fields.density_field((world-lo)/(hi-lo),h,l,target=experiment.TARGETS[arm],strength=.25,size=48,sigma=1.5)
                expected[arm]=experiment.previous.world_transform(world,lo,hi,field,arm)[0];details[experiment.TARGETS[arm]]=d
            cp=folder/f'control-{owner}.npz';np.savez(cp,**expected);cr=folder/f'control-{owner}.json'
            immutable(cr,dict(status='complete',owner=owner,population=n,input=bind(ip),arrays=bind(cp),field_details=details))
            fixture_owners.append(dict(owner=owner,population=n,input=bind(ip),linear_fit=bind(cr),triangular_fit=bind(cr)));input_data[owner]=(h,lo,hi)
        immutable(master,dict(owners=fixture_owners))
        worker=injected(experiment.worker,MASTER=master,BASE=base)
        records=[worker(v['owner']) for v in fixture_owners]
        immutable(base/'fits.json',dict(status='complete',registration=bind(master),owners=records))
        summary=injected(experiment.summarize,validate=lambda:None,MASTER=master,BASE=base,OUT=out);summary()
        value=read(out);assert value['reference_rows']==128 and len(value['candidates'])==2 and len(value['owners'])==2
        hs=[];radii={a:[] for a in experiment.ARMS}
        for b in records:
            v=read(b['path']);h,lo,hi=input_data[v['owner']];hs.append(h)
            assert np.asarray(v['transport_cpu_seconds']).shape==(10,3) and v['all_six_prior_coordinates_replayed_bitwise']
            assert v['ownership_violations']==v['query_rows_read_or_fitted']==0
            with np.load(v['arrays']['path']) as a:
                for arm in experiment.ARMS:
                    assert ((a[arm]>=lo)&(a[arm]<hi)).all();radii[arm].append(a[arm+'_map_radius'])
            synthetic_records.append(dict(owner=v['owner'],arms=len(v['metrics']),repetitions=v['timing_repetitions']))
        for arm in experiment.ARMS:
            np.testing.assert_allclose(value['owner_graph_radius_spearman'][arm],spearmanr(np.concatenate(hs),np.concatenate(radii[arm])).statistic,rtol=0,atol=2e-15)
    qualification=dict(owners=owners,parent_fit=original['parent_fit'],bound_sources=[])
    stored={};jobs=[]
    def fake_read(path):
        if Path(path)==experiment.QUAL:return qualification
        return read(path)
    def fake_bind(path):
        if str(path) in stored:return dict(path=str(path),sha256='fixture')
        return bind(path) if Path(path).exists() else dict(path=str(path),sha256='fixture')
    def publish(path,value):
        key=str(path);assert key not in stored;stored[key]=json.loads(json.dumps(value,allow_nan=False))
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=kwargs.get('fit',False),seconds=kwargs['seconds'],
            threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(dict(spec=spec,dependencies=list(map(str,kwargs['dependencies']))))
    stage=injected(experiment.stage,validate=lambda:None,read=fake_read,bind=fake_bind,immutable=publish,job=capture);stage()
    assert len(jobs)==2 and str(experiment.BASE/'fits.json') in jobs[1]['dependencies']
    assert stored[str(experiment.MASTER)]['owners']==owners
    bound=[Path(m.__file__) for m in [experiment.core,experiment.linear,experiment.fields,experiment.qualification,experiment.previous,experiment.core.triangular]]+[
        Path(experiment.__file__).with_name(n+'.py') for n in ['linear_density_flow_core','density_transport_probe','adaptive_reference_core']]
    immutable(experiment.QUAL,dict(status='passed',source=bind(Path(__file__)),producer=bind(experiment.__file__),
        intent=bind(experiment.INTENT),core_qualification=bind(experiment.qualification.QUAL),bound_sources=[bind(p) for p in bound],
        owners=owners,parent_fit=original['parent_fit'],reference_rows=reference_rows,
        actual_six_prior_control_bitwise_replays=control_replays,all_original_sixteen_source_inputs_and_field_details_verified=True,
        synthetic_worker_owner_cases=synthetic_records,complete_ten_arm_three_repetition_worker_replay=True,
        complete_source_summary_and_independent_spearman_replay=True,all_six_source_gate_boundaries_verified=True,
        persisted_registration_and_two_valid_virtual_jobs=True,no_real_queue_written=True,
        no_actual_composed_coordinate_or_query_truth_opened=True,completed_utc=now()))
    print('R35 dispatch qualified:96 actual prior-control replays, synthetic ten-arm workers/summary,2 bounded virtual jobs.',flush=True)


if __name__=='__main__':run()
