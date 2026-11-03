"""Analytical objective/bound diagnostics on existing pairs and fitted models."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS
import numpy as np
import sys,time
REG=ROOT/'registrations/objective-audit-v1.json'


def register():
    from . import propagation_targets
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-objective-audit-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),kl_source=bind(propagation_targets.__file__),question='Complete the movement-bound feasibility interpretation and quantify the matched native control target distribution, without adding any fit or parameter sweep.',protocol='For every fixed training pair, bounded per-coordinate residuals imply pair-distance lower norm(max(abs(base_i-base_j)-2bound,0)) and upper norm(abs(base_i-base_j)+2bound). Hold each fitted level kernel bias fixed; clamp target probabilities to the resulting reachable interval to obtain an optimistic pair-independent KL lower bound. Compare with actual fitted KL and training-mean constant. Independent pair placements ignore global geometric consistency, so this is a lower bound, not a construction or proof of global feasibility. No bias optimization is added.',controls='Report exact expected native source15-positive probability under uniform context/nonself-pair sampling and actual native-positive fraction on the fixed propagation pair roster. Parent and learned objectives differ; improvement versus a degraded trained control cannot establish improvement versus the frozen parent. All arrays, pairs, bounds and models remain fixed.',uncertainty='Conditional descriptive full-roster means. Shared endpoints preclude treating pair counts as independent confidence units. Fixed-bias lower bounds do not rule out a different learned bias or unbounded geometry.',forecast=dict(cpu_wall_each=300,threads=2,host_gib=6,new_disk_gib=.01,gpu_h=0),stopping='One analytical profile completion for the alreadyregistered bounded/unbounded feasibility question. No new fit, loss weight, movement bound, bias or convergence sweep.'))
    for ds in DATASETS:
        deps=[dict(path=str(ROOT/'fits'/f'propagation-{ds}-{a}'/'fit.json'),status='complete') for a in ['native','raw_distinct','cal_distinct','cal_distinct_bias','cal_average_bias']]+[dict(path=str(ROOT/'scores'/f'growth-{ds}-simultaneous.json'),status='complete')]
        enqueue(spec('25b-objective-audit-'+ds,MODULE+'.objective_audit',['run',ds],threads=2,memory=6,seconds=300,disk=.003,outputs=[ROOT/'reports'/f'objective-audit-{ds}.json'],card='P3',experiment='BDS-R2-objective-audit-v1',registration=REG,sources=[__file__,propagation_targets.__file__,Path(__file__).with_name('common.py')]),deps)


def run(ds):
    from scipy.special import expit
    from .propagation_targets import kl
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'data'/ds;rel=np.load(folder/'relations.npz');p=np.load(checked(read(folder/'propagation.json')['arrays']));n=read(folder/'native.json');base=np.load(checked(n['maps']['train_2m']));near=rel['fit_nearest'];pairs=rel['fit_pairs'];counts=[];results={}
    with threadpool_limits(limits=2):
        for rows in rel['fit_contexts']:counts.append(np.isin(near[rows],rows).sum())
        expected=np.asarray(counts)/(256*255);positive=(near[pairs[:,0]]==pairs[:,1,None]).any(1);difference=np.abs(base[pairs[:,0]]-base[pairs[:,1]])
        for arm in ['native','raw_distinct','cal_distinct','cal_distinct_bias','cal_average_bias']:
            f=read(ROOT/'fits'/f'propagation-{ds}-{arm}'/'fit.json');bound=f['bound'];dmin=np.sum(np.maximum(difference-2*bound,0)**2,axis=1).clip(1e-12);dmax=np.sum((difference+2*bound)**2,axis=1).clip(1e-12);results[arm]={}
            for level,t in [(0,16),(1,1)]:
                prefix='raw' if arm=='raw_distinct' else 'cal';target=p['fit_'+prefix+'_t'+str(t)]
                if arm=='cal_average_bias':target=(p['fit_cal_t1']+p['fit_cal_t16'])*.5
                v=f['pair_diagnostics']['fit'][str(level)];bias=v['bias'];low=expit(-np.log(n['a'])-n['b']*np.log(dmax)+bias).clip(1e-7,1-1e-7);high=expit(-np.log(n['a'])-n['b']*np.log(dmin)+bias).clip(1e-7,1-1e-7);best=np.clip(target,low,high);lower=float(kl(target,best).mean());assert lower<=v['kl']+1e-6
                z=np.load(checked(f['maps']['train_2m'][str(level)]));delta=z-base;sat=np.abs(delta)/bound
                assert sat.max()<1+1e-5
                results[arm][str(level)]=dict(bound=bound,fixed_bias=bias,optimistic_pair_independent_KL=lower,actual_KL=v['kl'],constant_KL=v['constant_kl'],lower_bound_over_constant=lower/v['constant_kl'],fraction_target_outside_fixed_bias_reachable_probability=float(np.mean((target<low)|(target>high))),fraction_residual_components_near_bound=float(np.mean(sat>.999)),residual_component_fraction_quantiles=np.quantile(sat,[0,.5,.9,.99,1]).tolist(),scope='Native-arm calibrated KL is a diagnostic, not its own objective.' if arm=='native' else 'Actual fitted target, but bound holds only at this fitted bias.')
    immutable(ROOT/'reports'/f'objective-audit-{ds}.json',dict(status='complete',experiment_id='BDS-R2-objective-audit-v1',registration=bind(REG),teacher_native_expected_positive_fraction=float(expected.mean()),teacher_context_positive_fraction_quantiles=np.quantile(expected,[0,.05,.5,.95,1]).tolist(),propagation_native_fixed_pair_positive_fraction=float(positive.mean()),fitted_bound_diagnostics=results,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
