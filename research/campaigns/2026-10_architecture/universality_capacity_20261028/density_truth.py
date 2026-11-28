"""One source scan supplies all frozen clean/serving density reference tiers."""
from .common import *
from .jobs import spec,enqueue
from . import sources,density_cpu,evaluation_roles
import numpy as np
import sys,time

REG=ROOT/'registrations/U6-full-density-truth-v1.json'


def register():
    forecasts={}
    for ds in ['openalex','monet']:
        p=ROOT/'reports'/f'cpu-density-cost-{ds}-v1.json';c=read(p);assert c['status']=='complete'
        roles=read(ROOT/'data'/ds/'roles.json');nr=roles['records']['reference_serving']['rows']
        timing=c['source_truth_timing']
        base=(timing['read_seconds']+4*timing['math_seconds'])*nr/1000000
        forecasts[ds]=dict(calibration=bind(p),serving_rows=nr,linear_read_plus_1024_query_math_seconds=base,
            admission_bound_seconds=36000 if ds=='monet' else 7200,
            margin='Nested-tier filtering/state updates, CPU contention and read variation included in bound. Clean references are a verified subset of serving, so all tiers share a single source pass.')
        assert base<forecasts[ds]['admission_bound_seconds']*.85
    immutable(REG,dict(status='registered',experiment_id='UC-U6-full-density-truth-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),reader=bind(sources.__file__),streaming_kernel=bind(density_cpu.__file__),evaluation=bind(evaluation_roles.REG),forecasts=forecasts,
        hypothesis='At fixed model and query identities, additional reference competitors can require many more inspected candidates even when small-reference quality is useful. Clean-unseen and serving-population ladders address different contracts.',
        query_roster='The1024 dev density queries frozen in U2-evaluation-panels-v1 before fit outcomes. Never calibration-as-development or confirmation.',
        reference_roster='For each policy,1M,4M,16M when available, and its largest eligible population. All counts are conditional on the protected-family audit and prospective training union. MONET is not claimed to cover103.8M when eligible references are smaller.',
        arithmetic='Use the separately qualified CPU FP64 exhaustive source-truth backend consistently at EVERY density tier, including1M/4M. Complete exact FP64 boundary ties and fractional weights. Four independent full-reference rowwise witnesses must match IDs and weights at every tier. Primary U2 CUDA FP32 profiles remain separate; overlap differences are audited rather than silently treated as identical.',
        construction='Read serving rows in ascending physical source order. Verify clean-selector subset and record exact frozen-order prefix membership. Compute source distances once per block, update each applicable tier, and discard source vectors. No full-corpus embedding copy.',
        cost_role='New source scans, PCA, truth construction and verification are charged here. Model projection, map scoring and any serving index have separate costs.',
        forecast_resources=dict(threads=8,host_gib=16,new_disk_gib=.03),
        stopping='Failure of source parity, subset identity, row counts, full-reference witnesses or resource bounds stops that space. No changed gates or larger confirmation roster. Larger model projections and map scoring require separate measured admissions.'))
    for ds,f in forecasts.items():
        enqueue(spec('08-full-density-truth-'+ds,MODULE+'.density_truth',['run',ds],threads=8,memory=16,seconds=f['admission_bound_seconds'],disk=.03,
            outputs=[ROOT/'data'/ds/'density-truth-v1/complete.json'],card='U6',experiment='UC-U6-full-density-truth-v1',registration=REG,
            sources=[__file__,sources.__file__,density_cpu.__file__,evaluation_roles.__file__]),
            [dict(path=str(ROOT/'data'/ds/'evaluation-v1/complete.json'),status='complete')])


def tiers(n):return sorted(set([a for a in [1000000,4000000,16000000] if a<=n]+[n]))


def run(ds):
    t=time.monotonic();r=read(REG)
    for key in ['source','reader','streaming_kernel']:checked(r[key])
    from threadpoolctl import threadpool_limits
    from experiments.benchmark_20261019.truth import array_sha256
    density_cpu.fixture()
    erp=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(erp);qp=np.load(checked(er['queries']));positions=qp['dense_positions'];qi=qp['ids'][positions]
    q=np.asarray(qp['vectors'][positions],np.float64);qn=np.linalg.norm(q,axis=1);qsort=np.sort(qi)
    source=sources.Source(ds);serving=source.role('reference_serving');clean=source.role('reference_clean')
    universe=source.shape[0];clean_rank=np.full(universe,-1,np.int32);clean_rank[clean.rows]=np.arange(len(clean),dtype=np.int32)
    # The union is exactly serving; no numerical reads of anything outside it.
    assert np.count_nonzero(clean_rank[serving.rows]>=0)==len(clean)
    order=np.argsort(serving.rows,kind='stable');witness_rows=np.unique(np.linspace(0,len(q)-1,4).astype(np.int64))
    keys=[(p,n) for p,role in [('clean',clean),('serving',serving)] for n in tiers(len(role))]
    state={key:[(np.empty(0,np.float64),np.empty(0,np.int64)) for _ in q] for key in keys}
    witness={key:[(np.empty(0,np.float64),np.empty(0,np.int64)) for _ in witness_rows] for key in keys}
    counts={key:0 for key in keys};read_s=0.;math_s=0.;source_digest=hashlib.sha256();out=ROOT/'data'/ds/'density-truth-v1';out.mkdir(exist_ok=True)
    with threadpool_limits(limits=8):
        for begin in range(0,len(serving),20000):
            a=time.monotonic();pos=order[begin:begin+20000];global_rows=serving.rows[pos];ids=np.asarray(serving.ids[pos],np.int64)
            x32=serving[pos];read_s+=time.monotonic()-a;source_digest.update(global_rows.tobytes());source_digest.update(x32.tobytes())
            a=time.monotonic();where=np.searchsorted(qsort,ids);assert not np.any((where<len(qsort))&(qsort[np.minimum(where,len(qsort)-1)]==ids))
            x=x32.astype(np.float64);rn=np.linalg.norm(x,axis=1);assert np.all(rn>0) and np.isfinite(x).all()
            d=1-np.clip((q@x.T)/(qn[:,None]*rn[None,:]),-1,1)
            wd=1-np.clip(np.stack([np.sum(x*q[row],axis=1,dtype=np.float64)/(qn[row]*rn) for row in witness_rows]),-1,1)
            cr=clean_rank[global_rows]
            for key in keys:
                policy,n=key;mask=(pos<n) if policy=='serving' else ((cr>=0)&(cr<n))
                if not np.any(mask):continue
                rid=ids[mask];counts[key]+=len(rid)
                for row in range(len(q)):state[key][row]=density_cpu.merge_nearest(*state[key][row],d[row,mask],rid)
                for local in range(len(witness_rows)):witness[key][local]=density_cpu.merge_nearest(*witness[key][local],wd[local,mask],rid)
            math_s+=time.monotonic()-a
            if begin%1000000==0:write(out/'live.json',dict(status='running',source_rows_completed=begin+len(pos),source_rows_total=len(serving),read_seconds=read_s,math_seconds=math_s,updated_utc=now()))
    records={}
    for key in keys:
        policy,n=key;assert counts[key]==n;tr=density_cpu.finish(state[key],qi,n);wr=density_cpu.finish(witness[key],qi[witness_rows],n)
        for local,row in enumerate(witness_rows):
            a,b=tr['offsets'][row:row+2];c,d=wr['offsets'][local:local+2]
            assert np.array_equal(tr['ids'][a:b],wr['ids'][c:d]) and np.array_equal(tr['weights'][a:b],wr['weights'][c:d]),(key,'Independent FP64 witness mismatch')
        rp=clean if policy=='clean' else serving
        path=out/f'{policy}-{n}.npz';np.savez_compressed(path,**tr,eligible_counts=np.full(len(q),n,np.int64))
        records[f'{policy}-{n}']=dict(policy=policy,references=n,arrays=bind(path),source_cutoff_dtype='float64',k=15,metric='cosine',
            query_ids_sha256=array_sha256(qi),reference_ids_sha256=array_sha256(np.asarray(rp.ids[:n],np.int64)),
            backend='numpy-cpu-fp64-gemm-exhaustive',distance_arithmetic='FP64 cosine dot/norm on qualified FP32 source vectors; read tiles20000; all full-reference candidates evaluated.',
            tie_policy='exact-float64-distance-equality;complete-cutoff-ties;fractional-boundary-mass',
            witness_rows=witness_rows.tolist(),witness_ids_weights_exact=True,
            max_witness_cutoff_delta=float(np.max(np.abs(tr['cutoff'][witness_rows]-wr['cutoff']))))
    immutable(out/'complete.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,
        roles=bind(source.role_path),evaluation=bind(erp),query_pack_positions=positions.tolist(),records=records,
        clean_is_subset_of_serving_verified=True,total_source_rows=len(serving),canonical_source_chunk_sha256=source_digest.hexdigest(),
        source_pca_verified_rows=source.verified_rows,source_read_seconds=read_s,math_seconds=math_s,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
