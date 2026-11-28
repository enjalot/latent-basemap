"""R35 ten-arm source screen with all six prior control maps replayed."""
from .common import *
from . import composed_density_transport_core as core
from . import triangular_density_transport_probe as previous
from . import qualify_composed_density_transport as qualification
from . import linear_density_flow_probe as linear
from . import density_transport_core as fields
from .stage_benchmarks import job
from .adaptive_reference_core import recall
import multiprocessing as mp
import numpy as np
import time
import sys

INTENT=ROOT/'registrations/round35-composed-density-transport-intent-v1.json'
MASTER=ROOT/'registrations/round35-composed-density-transport-probe-v1.json'
QUAL=ROOT/'reports/composed-density-transport-dispatch-qualification-v1.json'
BASE=ROOT/'data/composed-density-transport-probe'
OUT=ROOT/'reports/round35-composed-density-transport-probe-v1.json'
ARMS=[*previous.ARMS,'composed_xyyx_radius','composed_yxxy_radius','composed_xyyx_uniform','composed_yxxy_uniform']
CANDIDATES=['composed_xyyx_radius','composed_yxxy_radius']
TARGETS={a:'source' if a.endswith('_radius') else 'uniform' for a in ARMS}


def validate():
    previous.validate();q=read(qualification.QUAL)
    assert q['status']=='passed' and q['core']==bind(core.__file__)
    q=read(QUAL);assert q['status']=='passed' and q['producer']==bind(Path(__file__))
    assert q['core_qualification']==bind(qualification.QUAL) and q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    if MASTER.exists():
        r=read(MASTER);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
        assert r['intent']==bind(INTENT) and r['source_screen_gate']==read(INTENT)['source_screen_gate']


def world_transform(world,lower,upper,field,arm):
    assert arm in ARMS
    if arm in previous.ARMS:return previous.world_transform(world,lower,upper,field,arm)
    unit=(np.asarray(world,np.float64)-lower)/(upper-lower)
    result,receipt=core.transport(unit,field,'xy' if '_xyyx_' in arm else 'yx')
    result=lower+result*(upper-lower);result=np.minimum(np.maximum(result,lower),np.nextafter(upper,lower))
    assert np.isfinite(result).all() and ((result>=lower)&(result<upper)).all()
    return result,receipt


def worker(owner):
    from threadpoolctl import threadpool_limits
    start=time.monotonic();cpu_start=time.process_time();reg=read(MASTER)
    row=next(v for v in reg['owners'] if v['owner']==owner);i=read(row['input']['path']);control=read(row['linear_fit']['path']);prior=read(row['triangular_fit']['path'])
    for b in [row['input'],row['linear_fit'],row['triangular_fit'],i['arrays'],control['arrays'],prior['arrays']]:assert bind(b['path'])==b
    assert control['input']==row['input'] and i['population']==control['population'] and i['owner']==control['owner']==owner
    with np.load(i['arrays']['path']) as a:
        world=a['world'];h=a['source_radius'];l=a['map_radius'];lo=a['lower'];hi=a['upper'];positive=a['positives'];rows=a['rows']
    assert prior['input']==row['input'] and prior['owner']==owner and prior['field_details']==control['field_details']
    with np.load(prior['arrays']['path']) as a:expected={arm:a[arm] for arm in previous.ARMS}
    with np.load(control['arrays']['path']) as a:
        for arm in ARMS[:2]:np.testing.assert_array_equal(expected[arm],a[arm])
    density={};field_details={};field_cpu={};outputs={};details={};cpu=np.empty((len(ARMS),3));wall=np.empty_like(cpu)
    with threadpool_limits(1):
        for target in ['source','uniform']:
            begin=time.process_time();density[target],field_details[target]=fields.density_field((world-lo)/(hi-lo),h,l,
                target=target,strength=.25,size=48,sigma=1.5);field_cpu[target]=time.process_time()-begin
        assert field_details==control['field_details']
        for repetition in range(3):
            order=np.roll(np.arange(len(ARMS)),-((int(owner)+repetition)%len(ARMS)))
            for index in order:
                arm=ARMS[index];begin=time.monotonic();bcpu=time.process_time()
                value,receipt=world_transform(world,lo,hi,density[TARGETS[arm]],arm)
                cpu[index,repetition]=time.process_time()-bcpu;wall[index,repetition]=time.monotonic()-begin
                if repetition==0:outputs[arm]=value;details[arm]=receipt
                else:np.testing.assert_array_equal(value,outputs[arm]);assert receipt==details[arm]
                if arm in expected:np.testing.assert_array_equal(value,expected[arm])
        metrics={};radii={};readout_cpu=time.process_time()
        for arm,value in outputs.items():
            radii[arm]=fields.map_radius(value);metrics[arm]=dict(source_recall_sum=float(recall(value,positive).sum()),
                movement_over_native_map15_radius_quantiles=np.quantile(np.linalg.norm(value-world,axis=1)/np.maximum(l,1e-12),[0,.5,.95,1]).tolist())
        readout_cpu=time.process_time()-readout_cpu
    folder=BASE/'owners'/f'{owner:04d}';folder.mkdir(parents=True)
    path=folder/'outputs.npz';assert not path.exists();np.savez(path,rows=rows,**outputs,**{k+'_map_radius':v for k,v in radii.items()})
    rp=folder/'receipt.json';immutable(rp,dict(status='complete',owner=owner,population=len(world),registration=bind(MASTER),
        input=row['input'],original_linear_fit=row['linear_fit'],original_triangular_fit=row['triangular_fit'],arrays=bind(path),
        field_details=field_details,field_cpu_seconds=field_cpu,transport_cpu_seconds=cpu.tolist(),transport_wall_seconds=wall.tolist(),
        timing_arm_order=ARMS,timing_repetitions=3,details=details,metrics=metrics,
        linear_coordinates_replayed_bitwise=True,all_six_prior_coordinates_replayed_bitwise=True,repeated_transport_outputs_bitwise_equal=True,
        source_readout_cpu_seconds=readout_cpu,total_worker_cpu_seconds=time.process_time()-cpu_start,
        ownership_violations=0,query_rows_read_or_fitted=0,source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    return bind(rp)


def fit():
    validate();r=read(MASTER);start=time.monotonic()
    with mp.get_context('spawn').Pool(4) as pool:records=pool.map(worker,[v['owner'] for v in r['owners']],chunksize=1)
    immutable(BASE/'fits.json',dict(status='complete',registration=bind(MASTER),owners=records,
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R35 source fits complete',len(records),'owners.',flush=True)


def checks(source_delta,radius_delta,uniform_advantage,total_ratio,median_ratio,mass_error):
    g=read(INTENT)['source_screen_gate']
    return dict(source_B15=source_delta>=g['minimum_source_B15_difference_from_linear'],
        radius_proxy=radius_delta>=g['minimum_radius_proxy_difference_from_linear'],
        advantage_over_uniform=uniform_advantage>=g['minimum_radius_proxy_advantage_over_same_order_uniform'],
        total_transport_CPU=total_ratio<=g['maximum_total_transport_CPU_ratio_to_linear'],
        median_owner_transport_CPU=median_ratio<=g['maximum_median_owner_transport_CPU_ratio_to_linear'],
        residual_mass=mass_error<=g['maximum_owner_residual_relative_mass_error'])


def summarize():
    validate();reg=read(MASTER);fitted=read(BASE/'fits.json');assert fitted['registration']==bind(MASTER)
    h=[];radii={a:[] for a in ['native',*ARMS]};sums={a:0. for a in radii};costs=[];owner_rows=[];n=0
    for b in fitted['owners']:
        assert bind(b['path'])==b;v=read(b['path']);i=read(v['input']['path'])
        assert v['registration']==bind(MASTER) and v['ownership_violations']==v['query_rows_read_or_fitted']==0
        for a in [v['arrays'],i['arrays']]:assert bind(a['path'])==a
        with np.load(i['arrays']['path']) as a:h.append(a['source_radius']);radii['native'].append(a['map_radius'])
        with np.load(v['arrays']['path']) as a:
            for arm in ARMS:radii[arm].append(a[arm+'_map_radius'])
        for arm in ARMS:sums[arm]+=v['metrics'][arm]['source_recall_sum']
        sums['native']+=i['native_source_recall_sum'];n+=i['population'];costs.append(np.asarray(v['transport_cpu_seconds']).mean(1))
        owner_rows.append(dict(owner=v['owner'],population=v['population'],receipt=b,
            source_recalls={a:v['metrics'][a]['source_recall_sum']/v['population'] for a in ARMS},
            CPU_means=np.asarray(v['transport_cpu_seconds']).mean(1).tolist(),wall_means=np.asarray(v['transport_wall_seconds']).mean(1).tolist(),
            jacobian_lower_bounds={a:v['details'][a]['minimum_jacobian_bound'] for a in ARMS if a.startswith(('triangular','composed'))},
            residual_relative_mass_errors={a:v['details'][a]['residual_relative_mass_error'] for a in ARMS if a.startswith('composed')}))
    h=np.concatenate(h);costs=np.asarray(costs);rho={a:linear.prior.correlation(h,np.concatenate(v)) for a,v in radii.items()}
    assert len(h)==n and all(v is not None for v in rho.values());source={a:value/n for a,value in sums.items()};candidates=[]
    for arm in CANDIDATES:
        j=ARMS.index(arm);uniform=arm.replace('_radius','_uniform');total=float(costs[:,j].sum()/costs[:,0].sum())
        ratios=costs[:,j]/costs[:,0];median=float(np.median(ratios));mass_error=max(v['residual_relative_mass_errors'][arm] for v in owner_rows)
        gate=checks(source[arm]-source['linear_radius'],rho[arm]-rho['linear_radius'],rho[arm]-rho[uniform],total,median,mass_error)
        candidates.append(dict(arm=arm,source_B15_difference_from_linear=source[arm]-source['linear_radius'],
            radius_proxy_difference_from_linear=rho[arm]-rho['linear_radius'],radius_proxy_advantage_over_uniform=rho[arm]-rho[uniform],
            total_transport_CPU_ratio=total,median_owner_transport_CPU_ratio=median,maximum_owner_residual_relative_mass_error=mass_error,
            owner_transport_CPU_ratio_quantiles=np.quantile(ratios,[0,.05,.5,.95,1]).tolist(),
            source_gate_components=gate,source_gate_passed=all(gate.values())))
    immutable(OUT,dict(status='complete',registration=bind(MASTER),fits=bind(BASE/'fits.json'),reference_rows=n,
        source_eligible_radius_rows=int((h>.001).sum()),source_recall=source,owner_graph_radius_spearman=rho,
        transport_CPU_mean_repetition_totals=dict(zip(ARMS,costs.sum(0).tolist())),candidates=candidates,
        full_owner_replication_admitted=any(v['source_gate_passed'] for v in candidates),owners=owner_rows,
        source_proxies_not_query_or_exact_global_density=True,source=bind(Path(__file__)),
        evaluation_truth_opened=False,protected_roles_opened=False,completed_utc=now()))
    print('R35 source gates',{v['arm']:v['source_gate_passed'] for v in candidates},flush=True)


def stage():
    validate();q=read(QUAL);intent=read(INTENT)
    immutable(MASTER,dict(status='registered',round=35,source=bind(Path(__file__)),qualification=bind(QUAL),intent=bind(INTENT),
        core_qualification=bind(qualification.QUAL),owners=q['owners'],arms=ARMS,parent_fit=q['parent_fit'],
        source_screen_gate=intent['source_screen_gate'],prospective_query_gate=intent['query_gate'],
        prospective_scale_policy=intent['scale_policy'],bound_sources=q['bound_sources'],protected_roles_opened=False,registered_utc=now()))
    job('r35-composed-density-source-fit',[PYTHON,'-m',MODULE+'.composed_density_transport_probe','fit'],
        fit=True,seconds=600,threads=4,memory=6,disk=.04,outputs=[BASE/'fits.json'],dependencies=[MASTER,QUAL,qualification.QUAL],priority=38)
    job('r35-composed-density-source-summary',[PYTHON,'-m',MODULE+'.composed_density_transport_probe','summarize'],
        seconds=120,threads=2,memory=4,disk=.01,outputs=[OUT],dependencies=[BASE/'fits.json'],priority=35)
    print('R35 initial16-owner source screen admitted; no query or4M job yet.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
