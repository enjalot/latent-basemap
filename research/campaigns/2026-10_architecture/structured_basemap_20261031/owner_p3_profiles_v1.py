"""P3 original full-reference ranks, inverse budgets and frozen near/far diagnostic."""
from pathlib import Path
import gc,math,sys,time,traceback
from .durable_common import bind,checked,read,write


def evaluate(spec,out,np,torch):
    from .owner_r4_profiles_v1 import unbundle
    from .owner_r4_truth_v1 import bundle
    from .architecture_profiles_v1 import point_window_rank,score_from_rank
    from .architecture_inverse_v1 import inverse_mass_thresholds
    from .architecture_tail_profiles_v1 import distribution
    from experiments.benchmark_20261019.metrics import _map_distance
    projection=read(spec['projection_result'])['result'];data=read(checked(spec['evaluation_source']))['result'];records={};timings={};begun=time.monotonic()
    def load(b):return np.load(checked(b),allow_pickle=False)
    ri=load(data['roles']['reference']['ids']);rf=load(data['roles']['reference']['families'])
    for name,d in projection['profiles'].items():
        before=time.monotonic();role=d['query_role'];qrole=data['roles'][role];qi=load(qrole['ids']);qf=load(qrole['families']);truth=unbundle(d['source_panel']['truth']);a,b=d['columns']
        qm=np.load(checked(d['query_state']),mmap_mode='r',allow_pickle=False);rm=np.load(checked(d['reference_state']),mmap_mode='r',allow_pickle=False);q=np.array(qm[:,a:b],copy=True);r=np.array(rm[:,a:b],copy=True);qm._mmap.close();rm._mmap.close();del qm,rm
        rank=point_window_rank(q,r,qi,ri,truth,query_families=qf,reference_families=rf);rank_seconds=time.monotonic()-before
        profile=score_from_rank(qi,ri,truth,rank,query_families=qf,reference_families=rf,budget_rounding_rule='ceil');inverse=inverse_mass_thresholds(profile,(1.5,3.75,7.5,11.25,13.5))
        pair={k:load(v) for k,v in d['source_panel']['pairs'].items()};near=np.empty(len(q));far=np.empty(len(q))
        for i in range(len(q)):
            lo,hi=pair['offsets'][i:i+2];dn=_map_distance(q[i],r[pair['near_reference_positions'][lo:hi]]);df=_map_distance(q[i],r[pair['far_reference_positions'][i]])
            near[i]=math.fsum(float(v) for v in pair['near_normalized_weights'][lo:hi]*(np.log1p(dn)-math.log(1-1e-6)))
            far[i]=math.fsum(float(v) for v in np.log1p(df)-np.log(df+1e-6))/15
        profile.update(inverse_budget_10_25_50_75_90=inverse['inverse_budgets'],inverse_targets=inverse['target_masses']/15,unreachable=inverse['unreachable'],zero_recovery=profile['recall']==0,query_ids=qi,query_families=qf,source_density_cutoff=truth['cutoff'],near_pair_loss=near,far_pair_loss=far,near_far_D=.5*near+.5*far)
        summary=dict(queries=len(q),references=len(r),families=len(np.unique(qf)),coverage=distribution(profile['coverage']),excluded_mass=distribution(profile['excluded_mass']),budgets=profile['budgets'].tolist(),recall=[distribution(profile['recall'][:,c]) for c in range(6)],conditional=[distribution(profile['conditional_recall'][:,c]) for c in range(6)],eligible_but_missed=[distribution(profile['eligible_but_missed'][:,c]) for c in range(6)],zero_fraction=(profile['recall']==0).mean(0).tolist(),inverse={str(t):distribution(inverse['inverse_budgets'][:,c]) for c,t in enumerate((.1,.25,.5,.75,.9))},near=distribution(near),far=distribution(far),near_far_D=distribution(profile['near_far_D']),severity='Pending originalFP32CUDAcosine fractional-map-top15 consumer; stableIDtop15 isnot a substitute.',uncertainty='Descriptive distributions only; fouroriginalpaired-familycontrasts follow aftercomplete primaryroster andseverity.',cohorts='Frozen predecessor source-region/density/support/language availability join remains separate savedprofileconsumer. No favorablecohort selection.',rank_dispatch=rank.get('dispatch'),scope=d['definition']['quality'])
        directory=out/'retained'/name;directory.mkdir();write(directory/'profile.json',bundle(directory/'profile.npz',profile));write(directory/'summary.json',summary)
        records[name]=dict(profile=bind(directory/'profile.json'),summary=bind(directory/'summary.json'),definition=d['definition'],source_panel=d['source_panel'],query_state=d['query_state'],reference_state=d['reference_state'],columns=d['columns'],model=d['model'],query_role=role)
        timings[name]=dict(rank_seconds=rank_seconds,total_seconds=time.monotonic()-before);write(out/'progress.json',dict(completed=list(records),timings=timings,elapsed_seconds=time.monotonic()-begun));del q,r,rank,profile,truth,pair;gc.collect()
    if len(records)!=16:raise ValueError('All16original profiles per dataset required')
    return dict(dataset=projection['dataset'],profiles=records,timings=timings,projection=bind(spec['projection_result']),evaluation_source=spec['evaluation_source'],consumer_roster=spec['consumer_roster'],complete_rank_profiles=16,scientific_comparison_complete=False,next='Originalcosinefractionalseverity, frozen cohorts, collision/exposure andfourpaired-familyuncertainty. No utility claim until requiredfieldscomplete.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=evaluate(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
