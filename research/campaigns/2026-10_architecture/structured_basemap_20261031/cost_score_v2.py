"""Full-reference scorer liveness on calibration and synthetic stress only."""
from .durable_common import *
from . import sources
from experiments.universality_capacity_20261028 import observed_training,profiles
import numpy as np
import sys,time,gc,resource

REG=ROOT/'registrations/phase-a-cost-score-repair-v1.json'


def select_truth(truth,positions,query_ids):
    from experiments.benchmark_20261019.truth import array_sha256
    chunks=[np.arange(truth['offsets'][p],truth['offsets'][p+1]) for p in positions]
    flat=np.concatenate(chunks)
    return dict(query_ids_sha256=array_sha256(np.asarray(query_ids,dtype=np.int64)),reference_ids_set_sha256=truth['reference_ids_set_sha256'],offsets=np.r_[0,np.cumsum([len(c) for c in chunks])].astype(np.int64),ids=truth['ids'][flat],weights=truth['weights'][flat],
        eligible_counts=truth['eligible_counts'][positions],cutoff=truth['cutoff'][positions])


def density(rm):
    center=np.mean(rm,axis=0,dtype=np.float64)
    radius=np.sqrt(np.mean(np.sum((np.asarray(rm,dtype=np.float64)-center)**2,axis=1)))
    _,counts=np.unique(rm,axis=0,return_counts=True)
    assert np.isfinite(radius) and len(counts)>0


def run(ds):
    assert ds in ['openalex','monet'];r=read(REG)
    for b in r['sources']:checked(b)
    from experiments.benchmark_20261019 import metrics,map_rank_tree
    from experiments.benchmark_20261019.truth import source_distances
    from threadpoolctl import threadpool_info
    began=time.monotonic();out=ROOT/'phase-a/cost-scores'/(ds+'-repair-v1');mkdir_durable(out)
    er=read(PREV/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']))
    positions=np.arange(*er['query_ranges']['calibration']);assert len(positions)==1024
    trr=read(PREV/'data'/ds/'truth-clean-v1/complete.json')
    tr=observed_training.load_truth(trr['records']['4000000']['directory'])
    index={p:i for i,p in enumerate(trr['query_pack_positions'])}
    assert tr['query_ids_sha256']==metrics.array_sha256(q['ids'][np.asarray(trr['query_pack_positions'],np.int64)])
    truth=select_truth(tr,np.asarray([index[p] for p in positions]),q['ids'][positions]);del tr
    pr=read(PREV/'data'/ds/'projections-n4000000-v1/complete.json')
    source=sources.Source(ds);role=source.role('reference_clean',4000000);ri=role.ids;qi=q['ids'][positions]
    records=[]
    for width in [1024,2048]:
        model=pr['models'][f'w{width}-u650874']
        qm=np.load(checked(model['coordinates']['queries']))[positions]
        rm=np.load(checked(model['coordinates']['reference_clean']),mmap_mode='r');assert rm.shape==(4000000,2)
        windows=[]
        for repeat in range(2):
            start=time.monotonic();rank=map_rank_tree.exact_map_rank_tree(qm,rm,qi,ri,truth)
            rank_seconds=time.monotonic()-start;start=time.monotonic()
            result=metrics.score_exact(qm,rm,qi,ri,truth,scaled_fractions=(.0001,.001,.01),rank_result=rank)
            result['inverse_budget']=profiles.inverse_budgets(result)
            metrics._summary(result);profiles.mean_intervals(result['recall'],q['families'][positions])
            profile_seconds=time.monotonic()-start
            top=result['map_top15_reference_positions'];assert np.all(top>=0)
            start=time.monotonic();unique,inv=np.unique(top,return_inverse=True);x=role[unique];lookup=inv.reshape(top.shape)
            for i in range(len(qi)):
                excess=np.maximum(source_distances(q['vectors'][positions[i]],x[lookup[i]],'cosine').astype(np.float64)-float(truth['cutoff'][i]),0)
                assert np.isfinite(excess).all()
            source_excess_seconds=time.monotonic()-start
            arrays={k:v for k,v in result.items() if isinstance(v,np.ndarray)}
            temporary=out/f'window-w{width}-{repeat}.npz';start=time.monotonic();np.savez_compressed(temporary,**arrays)
            serialization_seconds=time.monotonic()-start;artifact=dict(**bind(temporary),bytes=temporary.stat().st_size);temporary.unlink()
            windows.append(dict(repeat=repeat,query_count=len(qi),reference_count=len(ri),rank_seconds=rank_seconds,
                profile_inverse_bootstrap_seconds=profile_seconds,selected_source_rows=len(unique),source_excess_seconds=source_excess_seconds,
                serialization_seconds=serialization_seconds,retired_cost_array=artifact,
                array_bytes=sum(v.nbytes for v in arrays.values()),rank_diagnostics=rank.get('diagnostics',{})))
            del x,result,rank,arrays;gc.collect()
        start=time.monotonic();density(rm);density_seconds=time.monotonic()-start
        records.append(dict(width=width,inherited_projection=bind(PREV/'data'/ds/'projections-n4000000-v1/complete.json'),
            coordinates=model['coordinates'],windows=windows,density_full_reference_seconds=density_seconds))
        del rm,qm;gc.collect()
    # Largest possible unique gather for the6656-query top15 diagnostic is99840.
    # Fixed100000 authorized reference rows conservatively exercise that buffer.
    start=time.monotonic();gather=role[np.arange(100000)];gather_seconds=time.monotonic()-start
    assert gather.shape==(100000,768) and np.isfinite(gather).all();gather_bytes=gather.nbytes;del gather;source.close();gc.collect()
    stress=[]
    for mode in ['coincident','clustered']:
        n=4000000;ids=np.arange(n,dtype=np.int64);query_ids=-np.arange(1,5,dtype=np.int64)
        rm=np.zeros((n,2),np.float32)
        if mode=='clustered':rm[:,0]=np.arange(n,dtype=np.int64)%256
        qm=np.zeros((4,2),np.float32)
        if mode=='clustered':qm[:,0]=np.arange(4)
        tids=np.concatenate([np.arange(15)*256+j if mode=='clustered' else np.arange(15) for j in range(4)])
        truth=dict(query_ids_sha256=metrics.array_sha256(query_ids),reference_ids_set_sha256=metrics.array_sha256(np.sort(ids)),offsets=np.arange(5,dtype=np.int64)*15,ids=tids.astype(np.int64),weights=np.ones(60,np.float64),
            eligible_counts=np.full(4,n,np.int64),cutoff=np.zeros(4,np.float32))
        start=time.monotonic();rank=map_rank_tree.exact_map_rank_tree(qm,rm,query_ids,ids,truth)
        result=metrics.score_exact(qm,rm,query_ids,ids,truth,scaled_fractions=(.0001,.001,.01),rank_result=rank)
        expected_ties=n if mode=='coincident' else n//256
        assert np.all(result['rank_strictly_closer']==0) and np.all(result['rank_tie_count']==expected_ties)
        assert np.allclose(result['recall'],np.minimum(result['budgets']/expected_ties,1))
        stress.append(dict(mode=mode,reference_rows=n,queries=4,complete_map_tie_count=expected_ties,passed=True,
            elapsed_seconds=time.monotonic()-start,rank_diagnostics=rank.get('diagnostics',{})))
        del rank,result,rm;gc.collect()
    result=dict(status='complete',registration=bind(REG),dataset=ds,purpose='Resource liveness and exact tie validity; no developmental quality selection',
        query_role='Frozen1024calibration only',trained_geometry_measurements=records,synthetic_full_reference_stress=stress,
        largest_source_gather=dict(rows=100000,bytes=gather_bytes,seconds=gather_seconds),
        host_process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,threadpools=threadpool_info(),
        limitation='Inherited trained geometry does not guarantee new-map runtime. Full-profile stage caps and remaining scoring allocation protect against drift. No new source truth or protected role is opened.',
        elapsed_seconds=time.monotonic()-began,completed_utc=now())
    assert all(v['num_threads']==1 for v in result['threadpools'])
    immutable(out/'cost.json',result)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
