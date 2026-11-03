"""One bounded decomposition of the zero-move identity atom in lazy diffusion."""
from .common import *
from .jobs import spec, enqueue
from .substrate import DATASETS
from . import panels
import numpy as np
import sys, time

REG = ROOT / 'registrations/propagation-id-atom-v1.json'


def register():
    from experiments.basemap_design_space_20261027 import propagation_targets as original
    immutable(REG, dict(status='registered', experiment_id='BDS-R2-propagation-id-atom-v1',
        created_utc=now(), campaign=bind(ROOT/'campaign.json'), source=bind(__file__),
        operator=bind(original.__file__), evaluation_source=bind(panels.__file__),
        observation='Exposed FineWeb direct t1 B15=.0005208 versus native .21953, despite neighbor/random AUC=.60186. '
                    'Time16 direct B15=.27396 but broad B2000=.43958 versus native .78516. '
                    'This separates target-ordering failure from neural fitting and motivates one identity-atom decomposition.',
        hypothesis='The zero-move term in [.5(I+P)]^t retains mass 2^-t on an arbitrary stable-ID hash. '
                   'At t1 it can dominate tight affinity retrieval through hash collisions, while being negligible at t16.',
        protocol='Use the existing selected signatures, 128 stable-ID groups and fixed times1/16. '
                 'Report same-group fractions among direct-target top15 and source top15, with original fixed-pair '
                 'probability/KL stratified by same-group and sampled-neighbor status. Construct exactly one '
                 'counterfactual: subtract the known zero-move atom 2^-t*onehot(hash), divide by 1-2^-t. '
                 'This removes only the zero-move component, not return paths or all hash information. '
                 'No graph, grouping, temperature, calibration, student or embedding is refitted.',
        qualification='Original pair target FP32 replay; nonnegative residual and mass error<4e-5; '
                      'mixture reconstruction max error<1e-12 in FP64. All source IDs, ties, budgets and query rows fixed.',
        evaluation='Direct counterfactual raw exp(-JS/.05), clipped and stored FP32 exactly as original, '
                   'over all65536 references for the same256 fitted queries. Six budgets, fractional boundary ties, '
                   'zero/inverse tails, density, source excess, coverage, paired95% row-bootstrap vs original target '
                   'and native. Pair means are descriptive, not independent-pair intervals. No generalization or promotion claim.',
        forecast=dict(cpu_wall_each=900, threads=2, host_gib=8, new_disk_gib=.02, total_cpu_h_upper=1.5, gpu_h=0),
        stopping='One decomposition on each of the three existing datasets, at the two existing times. '
                 'No follow-up fit, group-count/time/temperature sweep or new target calibration admitted. '
                 'Any remaining failure stays unresolved beyond this tested component.'))
    for ds in DATASETS:
        enqueue(spec('25e-propagation-id-atom-'+ds, MODULE+'.propagation_id_atom', ['run',ds],
            threads=2, memory=8, seconds=900, disk=.006,
            outputs=[ROOT/'reports'/f'propagation-id-atom-{ds}.json'], card='P3',
            experiment='BDS-R2-propagation-id-atom-v1', registration=REG,
            sources=[__file__,original.__file__,panels.__file__,Path(__file__).with_name('common.py')]),
            [dict(path=str(ROOT/'reports'/f'propagation-target-profile-{ds}.json'),status='complete')])


def run(ds):
    from scipy.special import expit, logit
    from scipy.stats import spearmanr
    from experiments.basemap_design_space_20261027.propagation_targets import groups, js_rows
    from experiments.basemap_design_space_20261027.code_learning_screen import interval
    from experiments.benchmark_20261019.truth import source_distances
    from experiments.benchmark_20261019.metrics import _distance_excess_summary
    from .propagation_targets import kl
    from .teacher_profiles import inverse
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'data'/ds;a=read(folder/'audit.json')
    target=read(folder/'propagation.json');sig=np.load(checked(target['signatures']));targets=np.load(checked(target['arrays']))
    pair=np.load(folder/'relations.npz')['fit_pairs'];_,t=panels.load_panel(ds,'train_2m--train_2m')
    ids=t['reference_ids'];qi=t['query_ids'];qp=t['query_positions'];rowgroups=t['query_groups'];order=np.argsort(ids)
    hashes=groups(ids,2026102794);same=hashes[pair[:,0]]==hashes[pair[:,1]];positive=np.arange(len(pair))%2==0
    original_path=ROOT/'reports'/f'propagation-target-profile-{ds}.json';original=read(original_path)
    native=original['native_profile'];base=dict(np.load(checked(native['arrays'])));budget=base['actual_budget']
    raw=np.asarray(np.load(checked(a['artifacts']['train_2m']['raw'])),np.float32)
    density=np.digitize(t['cutoff'],np.quantile(t['cutoff'],[.25,.5,.75]));dest=ROOT/'scores'/f'propagation-id-atom-{ds}';dest.mkdir(exist_ok=True)
    records={};profile={};ix=np.linspace(0,len(pair)-1,1024,dtype=int)
    with threadpool_limits(limits=2):
        for timepoint in [1,16]:
            s=np.asarray(sig['fit_t'+str(timepoint)],np.float64);atom=2.**(-timepoint)
            v=s.copy();v[np.arange(len(v)),hashes]-=atom;assert v.min()>=-1e-12
            v/=1-atom;assert abs(v.sum(1)-1).max()<4e-5
            restored=v*(1-atom);restored[np.arange(len(v)),hashes]+=atom;err=float(np.max(np.abs(restored-s)));assert err<1e-12
            ends=pair[ix];oldprob=np.clip(np.exp(-js_rows(s[ends[:,0]],s[ends[:,1]])/.05),1e-7,1-1e-7).astype(np.float32)
            np.testing.assert_array_equal(oldprob,targets['fit_raw_t'+str(timepoint)][ix])
            oldarr=dict(np.load(checked(original['profiles']['raw_t'+str(timepoint)]['arrays'])))
            oldtop=oldarr['top15'];toppos=order[np.searchsorted(ids[order],oldtop)];np.testing.assert_array_equal(ids[toppos],oldtop)
            oldsame=(hashes[toppos]==hashes[qp,None]).mean(1)
            truthsame=[]
            for row,pos in enumerate(qp):
                lo,hi=t['offsets'][row:row+2];where=order[np.searchsorted(ids[order],t['ids'][lo:hi])]
                truthsame.append(float(((hashes[where]==hashes[pos])*t['weights'][lo:hi]).sum()/15))
            targetp=targets['fit_cal_t'+str(timepoint)];loss=kl(targetp,float(targetp.mean()));strata={}
            for h in [False,True]:
                for near in [False,True]:
                    mask=(same==h)&(positive==near);key=f'same_hash={h},sampled_neighbor={near}'
                    strata[key]=dict(pairs=int(mask.sum()),fraction=float(mask.mean()),
                        target_mean=float(targetp[mask].mean()),constant_KL_mean=float(loss[mask].mean()),
                        constant_KL_mass_fraction=float(loss[mask].sum()/loss.sum()))
            pairprob=np.empty(len(pair),np.float32)
            for begin in range(0,len(pair),4096):
                ends=pair[begin:begin+4096];pairprob[begin:begin+len(ends)]=np.clip(np.exp(-js_rows(v[ends[:,0]],v[ends[:,1]])/.05),1e-7,1-1e-7)
            fixedcal=expit(logit(pairprob.astype(float))+target['calibration_logit_offsets'][str(timepoint)])
            data={k:[] for k in ['recall','inverse','source_excess','target_radius','boundary_ties','top15','same_hash_top15']}
            for row,pos in enumerate(qp):
                prob=np.clip(np.exp(-js_rows(v[pos:pos+1],v)/.05),1e-7,1-1e-7).astype(np.float32)
                distance=-prob.astype(np.float64);distance[ids==qi[row]]=np.inf;sorted_d=np.sort(distance[ids!=qi[row]])
                lo,hi=t['offsets'][row:row+2];sourceids=t['ids'][lo:hi];weights=t['weights'][lo:hi]
                where=order[np.searchsorted(ids[order],sourceids)];np.testing.assert_array_equal(ids[where],sourceids);assert abs(weights.sum()-15)<1e-10
                dd=distance[where];strict=np.searchsorted(sorted_d,dd,'left');ties=np.searchsorted(sorted_d,dd,'right')-strict;assert (ties>0).all()
                rec=np.clip((budget[row,:,None]-strict)/ties,0,1)@weights/15;top=np.lexsort((ids,distance))[:15];cut=sorted_d[14]
                values=dict(recall=rec,inverse=inverse(strict,ties,weights,len(sorted_d)),
                    source_excess=np.maximum(source_distances(raw[pos],raw[top],'cosine').astype(float)-t['cutoff'][row],0),
                    target_radius=1+cut,boundary_ties=np.searchsorted(sorted_d,cut,'right')-np.searchsorted(sorted_d,cut,'left'),
                    top15=ids[top],same_hash_top15=float((hashes[top]==hashes[pos]).mean()))
                for key,value in values.items():data[key].append(value)
            data={k:np.asarray(v) for k,v in data.items()};path=dest/f't{timepoint}.npz';np.savez(path,**data,actual_budget=budget,query_ids=qi)
            rec=data['recall'];rho=float(spearmanr(t['cutoff'],data['target_radius']).statistic)
            profile[str(timepoint)]=dict(arrays=bind(path),means=rec.mean(0).tolist(),interval=interval(rec,rowgroups),
                versus_original_target=interval(rec-oldarr['recall'],rowgroups),versus_native=interval(rec-base['recall'],rowgroups),
                zero_fraction=(rec==0).mean(0).tolist(),zero_interval=interval((rec==0).astype(float),rowgroups),
                recall_quantiles=np.quantile(rec,[0,.05,.25,.5,.75,.95,1],axis=0).tolist(),
                inverse_quantiles=np.quantile(data['inverse'],[.5,.9,.95,1],axis=0).tolist(),coverage=1.,
                actual_budgets=np.unique(budget,axis=0).tolist(),source_excess=_distance_excess_summary(data['source_excess']),
                source_density={str(k):dict(rows=int((density==k).sum()),means=rec[density==k].mean(0).tolist(),
                    zero_fraction=(rec[density==k]==0).mean(0).tolist()) for k in np.unique(density)},
                density=dict(radius='1 minus kth target probability',radius_spearman=rho if np.isfinite(rho) else None,
                    radius_quantiles=np.quantile(data['target_radius'],[0,.05,.5,.95,1]).tolist(),
                    boundary_tie_quantiles=np.quantile(data['boundary_ties'],[0,.5,.95,1]).tolist(),
                    identical_signature_rows=int(len(v)-len(np.unique(v,axis=0)))),movement='Native display unchanged; affinity diagnostic only.')
            records[str(timepoint)]=dict(zero_move_atom=atom,mixture_reconstruction_max_error=err,original_pair_replay_exact=True,
                same_hash_reference_fraction=float(np.mean([(hashes==hashes[pos]).sum()-1 for pos in qp])/(len(ids)-1)),
                original_top15_same_hash_fraction=float(oldsame.mean()),source_top15_same_hash_fraction=float(np.mean(truthsame)),
                removed_atom_top15_same_hash_fraction=float(data['same_hash_top15'].mean()),
                same_hash_top15_change=interval((data['same_hash_top15']-oldsame)[:,None],rowgroups),
                original_calibrated_pair_strata=strata,counterfactual_raw_pair_mean=float(pairprob.mean()),
                counterfactual_with_frozen_original_calibration_mean=float(fixedcal.mean()),
                calibration_warning='No new offset fitted; changed prevalence does not automatically give a calibrated training target.')
    immutable(ROOT/'reports'/f'propagation-id-atom-{ds}.json',dict(status='complete',
        experiment_id='BDS-R2-propagation-id-atom-v1',registration=bind(REG),original_profile=bind(original_path),
        diagnostics=records,profiles=profile,scope='Fitted256-row target decomposition; row-bootstrap only. '
            'Removes the zero-move term alone. No new student, grouping, graph, calibration or promotion.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
