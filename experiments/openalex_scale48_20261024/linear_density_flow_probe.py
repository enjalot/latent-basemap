"""R32 paired fixed-target transport screen on the original sixteen R29 owners."""
from .common import *
from . import linear_density_flow_core as core
from . import qualify_linear_density_flow as qualification
from . import density_transport_probe as prior
from . import density_transport_core as heat
from .stage_benchmarks import job
from .adaptive_reference_core import recall
import multiprocessing as mp
import numpy as np
import time
import sys

INTENT=ROOT/'registrations/round32-linear-density-flow-intent-v1.json'
MASTER=ROOT/'registrations/round32-linear-density-flow-probe-v1.json'
QUAL=ROOT/'reports/linear-density-flow-dispatch-qualification-v1.json'
BASE=ROOT/'data/linear-density-flow-probe'
OUT=ROOT/'reports/round32-linear-density-flow-probe-v1.json'
ARMS=['heat_radius','heat_uniform','linear_radius','linear_uniform']
TARGETS={'heat_radius':'source','heat_uniform':'uniform','linear_radius':'source','linear_uniform':'uniform'}


def validate():
    prior.validate();q=read(qualification.QUAL)
    assert q['status']=='passed' and q['core']==bind(core.__file__) and q['inherited']==bind(heat.__file__)
    q=read(QUAL);assert q['status']=='passed' and q['producer']==bind(Path(__file__))
    assert q['core_qualification']==bind(qualification.QUAL) and q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    if MASTER.exists():
        r=read(MASTER);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
        assert r['intent']==bind(INTENT) and r['source_screen_gate']==read(INTENT)['source_screen_gate']


def world_flow(world,lower,upper,field,kind):
    unit=(np.asarray(world,np.float64)-lower)/(upper-lower)
    result,receipt=(heat.transport if kind=='heat' else core.transport)(unit,field)
    result=lower+result*(upper-lower)
    result=np.minimum(np.maximum(result,lower),np.nextafter(upper,lower))
    assert np.isfinite(result).all() and np.all((result>=lower)&(result<upper))
    return result,receipt


def worker(owner):
    from threadpoolctl import threadpool_limits
    t=time.monotonic();total_cpu=time.process_time();reg=read(MASTER)
    row=next(r for r in reg['owners'] if r['owner']==owner)
    i=read(row['input']['path']);f=read(row['original_fit']['path'])
    for b in [row['input'],row['original_fit'],i['arrays'],f['arrays']]:assert bind(b['path'])==b
    assert f['input']==row['input'] and i['population']==f['population'] and i['owner']==f['owner']==owner
    with np.load(i['arrays']['path']) as a:
        world=a['world'];h=a['source_radius'];l=a['map_radius'];lo=a['lower'];hi=a['upper'];positive=a['positives'];rows=a['rows']
    with np.load(f['arrays']['path']) as a:
        expected={'heat_radius':a['diffusion_radius'],'heat_uniform':a['diffusion_uniform']}
    assert len(world)==len(h)==len(l)==len(rows)==i['population']
    fields={};field_details={};field_cpu={};outputs={};details={};cpu=np.empty((len(ARMS),3));wall=np.empty_like(cpu)
    with threadpool_limits(1):
        for target in ['source','uniform']:
            begin=time.process_time();fields[target],field_details[target]=heat.density_field((world-lo)/(hi-lo),h,l,
                target=target,strength=.25,size=48,sigma=1.5);field_cpu[target]=time.process_time()-begin
        for repetition in range(3):
            order=np.roll(np.arange(len(ARMS)),-((int(owner)+repetition)%len(ARMS)))
            for index in order:
                arm=ARMS[index];begin=time.monotonic();bcpu=time.process_time()
                value,receipt=world_flow(world,lo,hi,fields[TARGETS[arm]],'heat' if arm.startswith('heat') else 'linear')
                cpu[index,repetition]=time.process_time()-bcpu;wall[index,repetition]=time.monotonic()-begin
                if repetition==0:outputs[arm]=value;details[arm]=receipt
                else:np.testing.assert_array_equal(value,outputs[arm]);assert receipt==details[arm]
                if arm in expected:np.testing.assert_array_equal(value,expected[arm])
        metrics={};radii={};readout_cpu=time.process_time()
        for arm,value in outputs.items():
            radii[arm]=heat.map_radius(value)
            metrics[arm]=dict(source_recall_sum=float(recall(value,positive).sum()),
                movement_over_native_map15_radius_quantiles=np.quantile(np.linalg.norm(value-world,axis=1)/np.maximum(l,1e-12),[0,.5,.95,1]).tolist())
        readout_cpu=time.process_time()-readout_cpu
    folder=BASE/'owners'/f'{owner:04d}';folder.mkdir(parents=True)
    path=folder/'outputs.npz';assert not path.exists();np.savez(path,rows=rows,**outputs,**{k+'_map_radius':v for k,v in radii.items()})
    rp=folder/'receipt.json';immutable(rp,dict(status='complete',owner=owner,population=len(world),
        registration=bind(MASTER),input=row['input'],original_heat_fit=row['original_fit'],arrays=bind(path),
        field_details=field_details,field_cpu_seconds=field_cpu,flow_cpu_seconds=cpu.tolist(),flow_wall_seconds=wall.tolist(),
        timing_arm_order=ARMS,timing_repetitions=3,details=details,metrics=metrics,
        heat_coordinates_replayed_bitwise=True,repeated_flow_outputs_bitwise_equal=True,
        source_readout_cpu_seconds=readout_cpu,total_worker_cpu_seconds=time.process_time()-total_cpu,
        ownership_violations=0,query_rows_read_or_fitted=0,source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    return bind(rp)


def fit():
    validate();r=read(MASTER);start=time.monotonic()
    with mp.get_context('spawn').Pool(4) as pool:records=pool.map(worker,[row['owner'] for row in r['owners']],chunksize=1)
    immutable(BASE/'fits.json',dict(status='complete',registration=bind(MASTER),owners=records,
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R32 fixed-target source fits complete',len(records),'owners.',flush=True)


def checks(source_delta,radius_delta,uniform_advantage,total_ratio,median_ratio):
    gate=read(INTENT)['source_screen_gate']
    return dict(source_B15=source_delta>=gate['minimum_source_B15_difference_from_heat'],
        radius_proxy=radius_delta>=gate['minimum_radius_proxy_difference_from_heat'],
        advantage_over_uniform=uniform_advantage>=gate['minimum_radius_proxy_advantage_over_linear_uniform'],
        total_flow_CPU=total_ratio<=gate['maximum_total_flow_CPU_ratio_to_heat'],
        median_owner_flow_CPU=median_ratio<=gate['maximum_median_owner_flow_CPU_ratio_to_heat'])


def summarize():
    validate();r=read(MASTER);fitted=read(BASE/'fits.json');assert fitted['registration']==bind(MASTER)
    h=[];radii={a:[] for a in ['native',*ARMS]};sums={a:0. for a in radii};costs=[];owner_rows=[];n=0
    for binding in fitted['owners']:
        assert bind(binding['path'])==binding;v=read(binding['path']);i=read(v['input']['path'])
        assert v['registration']==bind(MASTER) and v['ownership_violations']==v['query_rows_read_or_fitted']==0
        for b in [v['arrays'],i['arrays']]:assert bind(b['path'])==b
        with np.load(i['arrays']['path']) as a:h.append(a['source_radius']);radii['native'].append(a['map_radius'])
        with np.load(v['arrays']['path']) as a:
            for arm in ARMS:radii[arm].append(a[arm+'_map_radius'])
        for arm in ARMS:sums[arm]+=v['metrics'][arm]['source_recall_sum']
        sums['native']+=i['native_source_recall_sum'];n+=i['population'];costs.append(np.asarray(v['flow_cpu_seconds']).mean(1))
        owner_rows.append(dict(owner=v['owner'],population=v['population'],receipt=binding,
            source_recalls={a:v['metrics'][a]['source_recall_sum']/v['population'] for a in ARMS},
            CPU_means=np.asarray(v['flow_cpu_seconds']).mean(1).tolist(),wall_means=np.asarray(v['flow_wall_seconds']).mean(1).tolist(),
            steps={a:v['details'][a]['steps'] for a in ARMS}))
    h=np.concatenate(h);costs=np.asarray(costs);rho={a:prior.correlation(h,np.concatenate(v)) for a,v in radii.items()}
    assert len(h)==n and all(v is not None for v in rho.values())
    source={a:value/n for a,value in sums.items()}
    total_ratio=float(costs[:,2].sum()/costs[:,0].sum());ratios=costs[:,2]/costs[:,0];median_ratio=float(np.median(ratios))
    gate=checks(source['linear_radius']-source['heat_radius'],rho['linear_radius']-rho['heat_radius'],
        rho['linear_radius']-rho['linear_uniform'],total_ratio,median_ratio)
    immutable(OUT,dict(status='complete',registration=bind(MASTER),fits=bind(BASE/'fits.json'),
        reference_rows=n,source_eligible_radius_rows=int((h>.001).sum()),source_recall=source,owner_graph_radius_spearman=rho,
        flow_CPU_mean_repetition_totals=dict(zip(ARMS,costs.sum(0).tolist())),
        source_target_total_flow_CPU_ratio=total_ratio,source_target_median_owner_flow_CPU_ratio=median_ratio,
        source_target_owner_flow_CPU_ratio_quantiles=np.quantile(ratios,[0,.05,.5,.95,1]).tolist(),
        source_gate_components=gate,full_owner_replication_admitted=all(gate.values()),owners=owner_rows,
        source_proxies_not_query_or_exact_global_density=True,source=bind(Path(__file__)),
        evaluation_truth_opened=False,protected_roles_opened=False,completed_utc=now()))
    print('R32 source gate',gate,'CPU ratio',total_ratio,'density proxy',rho,flush=True)


def stage():
    validate();q=read(QUAL);intent=read(INTENT)
    immutable(MASTER,dict(status='registered',round=32,source=bind(Path(__file__)),qualification=bind(QUAL),
        intent=bind(INTENT),core_qualification=bind(qualification.QUAL),owners=q['owners'],arms=ARMS,
        parent_fit=intent['initial_scope']['parent_fit'],source_screen_gate=intent['source_screen_gate'],
        prospective_full_query_gate=intent['prospective_full_query_gate'],prospective_scale_policy=intent['prospective_scale_policy'],
        bound_sources=q['bound_sources'],protected_roles_opened=False,registered_utc=now()))
    job('r32-linear-density-source-fit',[PYTHON,'-m',MODULE+'.linear_density_flow_probe','fit'],
        fit=True,seconds=600,threads=4,memory=6,disk=.1,outputs=[BASE/'fits.json'],dependencies=[MASTER,QUAL,qualification.QUAL],priority=38)
    job('r32-linear-density-source-summary',[PYTHON,'-m',MODULE+'.linear_density_flow_probe','summarize'],
        seconds=120,threads=2,memory=4,disk=.01,outputs=[OUT],dependencies=[BASE/'fits.json'],priority=35)
    print('R32 source-only paired screen admitted; no query or4M job yet.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
