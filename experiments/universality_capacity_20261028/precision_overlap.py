"""Separate coordinate and truth arithmetic in an overlapping calibration panel."""
from .common import *
from .jobs import spec,enqueue
from . import sources,profiles,density_scores,observed_training,contrasts
import numpy as np
import sys,time

REG=ROOT/'registrations/U0-density-precision-overlap-v1.json'


def register():
    from experiments.benchmark_20261019 import metrics,map_rank_tree
    files=[__file__,sources.__file__,profiles.__file__,density_scores.__file__,observed_training.__file__,metrics.__file__,map_rank_tree.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U0-density-precision-overlap-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],
        question='How much do CPU/GPU projection and FP64/FP32 source-truth differences contribute to overlapping density profiles?',
        roster='All four frozen2D full-horizon models in each space; first256 calibration queries, same clean1M references. No model or method selection based on this audit.',
        crossed_paths='2coordinate paths (CPUFP32/GPUFP32) by2source-truth paths (CPUFP64/GPUFP32), fixed map rankFP64 and full boundary ties. This is an arithmetic diagnostic, not a new scientific model.',
        metrics='Exact truth fractional-mass overlap and cutoff differences; normalized RMS/max coordinate deltas; full recovery/zero/coverage profiles for all4 combinations; paired calibration-family recovery-change intervals. Reference coordinate drift measured overall1Mrows in bounded chunks.',
        interpretation='Report measured differences and preserve original backend contracts. No retroactive equivalence gate, no replacement of primary outcomes by the more favorable path, and no conclusion about other devices or near-tie corpora.',
        forecast=dict(each_seconds=1800,threads=2,host_gib=8,disk_gib=.02)))
    for ds in ['openalex','monet']:
        for n,w in contrasts.CELLS:
            name=f'{ds}-n{n}-w{w}'
            enqueue(spec('18-precision-'+name,MODULE+'.precision_overlap',['run',ds,n,w],threads=2,memory=8,seconds=1800,disk=.02,
                outputs=[ROOT/'precision'/(name+'.json')],card='U0',experiment='UC-U0-density-precision-overlap-v1',registration=REG,sources=files,category='preparation'),
                [dict(path=str(ROOT/'data'/ds/f'density-projections-v2-n{n}/complete.json'),status='complete'),
                 dict(path=str(ROOT/'data'/ds/f'projections-n{n}-v1/complete.json'),status='complete'),
                 dict(path=str(ROOT/'data'/ds/'truth-clean-v1/complete.json'),status='complete')])


def truth_subset(tr,positions,qi):
    from experiments.benchmark_20261019.truth import array_sha256
    flat=np.concatenate([np.arange(tr['offsets'][i],tr['offsets'][i+1]) for i in positions]);out=dict(tr)
    out['offsets']=np.r_[0,np.cumsum([tr['offsets'][i+1]-tr['offsets'][i] for i in positions])].astype(np.int64)
    for key in ['ids','weights']:out[key]=tr[key][flat]
    for key in ['cutoff','eligible_counts']:
        if key in tr:out[key]=tr[key][positions]
    out['query_ids']=qi;out['query_ids_sha256']=array_sha256(np.asarray(qi,np.int64));return out


def run(ds,n,w):
    from experiments.benchmark_20261019 import metrics,map_rank_tree
    n,w=int(n),int(w);t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    cpupr,m,erp,er,q,cqm,crm,mapping=density_scores.context(ds,n,w);a=er['query_ranges']['calibration'][0];pos=np.arange(a,a+256);qi=q['ids'][pos]
    gpup=ROOT/'data'/ds/f'projections-n{n}-v1/complete.json';g=read(gpup)['models'][f'w{w}-u650874'];gqm=np.load(checked(g['coordinates']['queries']));grm=np.load(checked(g['coordinates']['reference_clean']),mmap_mode='r')[:1000000]
    source=sources.Source(ds);role=source.role('reference_clean',1000000);ri=role.ids;cmap=crm[mapping[:1000000]]
    cost=read(ROOT/'reports'/f'cpu-density-cost-{ds}-v1.json');ct=density_scores.bind_truth(np.load(checked(cost['truth'])),qi,ri)
    tp=ROOT/'data'/ds/'truth-clean-v1/complete.json';trr=read(tp);tr=observed_training.load_truth(trr['records']['1000000']['directory']);lookup={int(p):i for i,p in enumerate(trr['query_pack_positions'])};gt=truth_subset(tr,[lookup[int(i)] for i in pos],qi)
    overlap=[]
    for i in range(len(qi)):
        aa,ab=ct['offsets'][i:i+2];ba,bb=gt['offsets'][i:i+2];weights={int(k):float(v) for k,v in zip(ct['ids'][aa:ab],ct['weights'][aa:ab])}
        overlap.append(sum(min(weights.get(int(k),0),float(v)) for k,v in zip(gt['ids'][ba:bb],gt['weights'][ba:bb]))/15)
    sums=np.zeros(2);squares=delta2=0.;maxdelta=0.
    for begin in range(0,1000000,100000):
        x=grm[begin:begin+100000].astype(np.float64);y=cmap[begin:begin+100000].astype(np.float64);d=np.linalg.norm(y-x,axis=1)
        sums+=x.sum(0);squares+=np.square(x).sum();delta2+=np.square(d).sum();maxdelta=max(maxdelta,float(d.max()))
    radius=np.sqrt(squares/1000000-np.square(sums/1000000).sum());records={};arrays={}
    for coord,qm,rm in [('cpu',cqm[pos],cmap),('gpu',gqm[pos],grm)]:
        for truth_name,tr in [('cpu64',ct),('gpu32',gt)]:
            start=time.monotonic();rank=map_rank_tree.exact_map_rank_tree(qm,rm,qi,ri,tr);result=metrics.score_exact(qm,rm,qi,ri,tr,scaled_fractions=(.0001,.001,.01),rank_result=rank)
            key=coord+'-'+truth_name;records[key]=dict(summary=metrics._summary(result),zero_recovery_fraction=(result['recall']==0).mean(0).tolist(),rank_and_score_seconds=time.monotonic()-start);arrays[key]=result['recall']
    paired={}
    for lhs,rhs,label in [('cpu-cpu64','gpu-cpu64','coordinates_given_cpu_truth'),('cpu-gpu32','gpu-gpu32','coordinates_given_gpu_truth'),
                           ('cpu-cpu64','cpu-gpu32','truth_given_cpu_coordinates'),('gpu-cpu64','gpu-gpu32','truth_given_gpu_coordinates'),('cpu-cpu64','gpu-gpu32','combined_backend_change')]:
        paired[label]=profiles.mean_intervals(arrays[lhs]-arrays[rhs],q['families'][pos])
    out=ROOT/'precision';out.mkdir(exist_ok=True);name=f'{ds}-n{n}-w{w}';arr=out/(name+'.npz');np.savez_compressed(arr,query_ids=qi,truth_mass_overlap=overlap,source_cutoff_delta=ct['cutoff']-gt['cutoff'],**arrays)
    immutable(out/(name+'.json'),dict(status='complete',registration=bind(REG),dataset=ds,training_n=n,width=w,cpu_projection=bind(cpupr),gpu_projection=bind(gpup),gpu_truth=bind(tp),cpu_truth=cost['truth'],
        reference_coordinate_normalized_rms=float(np.sqrt(delta2/1000000)/radius),reference_coordinate_normalized_max=maxdelta/radius,
        query_coordinate_normalized_rms=float(np.sqrt(np.mean(np.sum((cqm[pos].astype(float)-gqm[pos].astype(float))**2,axis=1)))/radius),
        mean_truth_fractional_overlap=float(np.mean(overlap)),minimum_truth_fractional_overlap=float(np.min(overlap)),queries_with_any_truth_difference=int(np.count_nonzero(np.asarray(overlap)<1-1e-12)),
        source_cutoff_delta_quantiles=np.quantile(ct['cutoff']-gt['cutoff'],[0,.01,.5,.99,1]).tolist(),crossed_profiles=records,paired_recovery_changes=paired,per_query=bind(arr),
        scope='Calibration-only numerical diagnostic on these sources/devices/checkpoints; primary contracts unchanged.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
