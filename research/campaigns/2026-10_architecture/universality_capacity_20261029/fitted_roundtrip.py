"""H32: fitted native geometry versus self-excluded query reinsertion."""
from .common import *
from . import local_affine_v2 as affine
from experiments.benchmark_20261019 import truth,truth_gpu
from experiments.universality_capacity_20261028 import observed_training
import numpy as np
import sys,time

teacher=affine.teacher
REG=ROOT/'registrations/hierarchy-fitted-roundtrip-v1.json'
QUAL=ROOT/'reports/hierarchy-fitted-roundtrip-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-fitted-roundtrip-enrollment-v1.json'
EXPERIMENT='UC-B2-H32-fitted-roundtrip-v1'
METHODS=('fitted','bary','attraction','affine')
NDEV,NCAL=512,32


def directory(ds):return ROOT/'hierarchy'/ds/'fitted-roundtrip-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def unresolved(out,name,reason):
    immutable(out/name,dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason=reason,completed_utc=now()))


def targets(q,x,qi,ids):
    return truth_gpu.build_truth_gpu(q,x,qi,ids,'cosine',query_batch=256,reference_chunk_rows=65536,
        audit_query_count=16,audit_reference_count=4096,global_audit_query_count=4)


def qualify():
    from . import finer_atlas_evaluate as exact
    r=registry();start=time.monotonic()
    for b in r['inherited_qualifications']:assert read(checked(b))['status']=='passed'
    rng=np.random.default_rng(301032);records=[]
    for kind in ('random','identical_nonzero'):
        x=rng.normal(size=(2560,23)).astype(np.float32)
        if kind=='identical_nonzero':x[:]=0;x[:,0]=1
        ids=rng.permutation(np.arange(len(x),dtype=np.int64)*19+7)
        owner=np.arange(len(x))%16;ix=np.arange(64);q=x[ix];qi=ids[ix];qo=owner[ix]
        nn,dd=teacher.base.local_search(x,q,ids,qi,owner,qo)
        assert not np.any(ids[nn]==qi[:,None])
        tr=targets(q,x,qi,ids)
        assert np.array_equal(tr['eligible_counts'],np.full(len(q),len(x)-1))
        for i in range(len(q)):
            lo,hi=tr['offsets'][i:i+2]
            assert qi[i] not in tr['ids'][lo:hi]
        for dim in (2,3):
            native=rng.normal(size=(len(x),dim)).astype(np.float32)
            padded=native if dim==3 else np.c_[native,np.zeros(len(x),np.float32)]
            fn=affine.LocalAffineMap(x,padded);z,s,w=fn(q,nn,dd)
            expected,ew=affine.cpu_oracle(q,x,padded,nn)
            assert np.allclose(z['affine'],expected,atol=2e-6,rtol=2e-6)
            assert np.allclose(w,ew,atol=1e-10,rtol=1e-10)
            assert np.array_equal(z['bary'][:,:dim],teacher.geometry.interpolation(native,nn,dd))
            if dim==2:assert np.all(z['affine'][:,2]==0) and np.all(z['bary'][:,2]==0)
            for selected in (np.array([0]),np.arange(63,-1,-1),np.r_[32:64,0:32,0]):
                zz,ss,ww=fn(q[selected],nn[selected],dd[selected])
                assert np.array_equal(zz['affine'],z['affine'][selected]) and np.array_equal(ww,w[selected])
            value=exact.partitioned_score(native[ix],native,qi,ids,tr,qo,owner)
            oracle=exact.independent_oracle(native[ix],native,qi,ids,tr,qo,owner,value)
            assert not np.any(ids[value['map_top15_reference_positions']]==qi[:,None])
            records.append(dict(kind=kind,dimension=dim,self_excluded_source_and_map=True,
                zero_third_axis_exact=dim==2,cpu_affine_oracle=True,canonical_request_invariance=True,rank_oracle=oracle))
            del fn
    immutable(QUAL,dict(status='passed',registration=bind(REG),checks=records,
        scope='Numerical self exclusion, full source ties, 2D zero padding and exact owner-restricted ranks; no dataset outcome.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def prepare(ds):
    start=time.monotonic();r=registry();inp=r['inputs'][ds];out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    state=np.load(checked(inp['state']));support=np.load(checked(inp['support_roles']))
    ids=support['training_ids'];families=support['training_families'];owner=state['training_owner']
    assert len(ids)==262144 and np.array_equal(ids,state['training_ids'])
    seen=set();dev=[];cal=[]
    for label in range(16):
        candidates=np.random.default_rng(301032+label).permutation(np.flatnonzero(owner==label));chosen=[]
        for pos in candidates:
            family=int(families[pos])
            if family in seen:continue
            seen.add(family);chosen.append(int(pos))
            if len(chosen)==34:break
        assert len(chosen)==34,'Insufficient distinct training families in registered owner'
        dev.extend(chosen[:32]);cal.extend(chosen[32:])
    pos=np.array(dev+cal,np.int64);assert len(pos)==NDEV+NCAL and len(np.unique(families[pos]))==len(pos)
    path=out/'probe-roster.npz'
    np.savez_compressed(path,positions=pos,query_ids=ids[pos],families=families[pos],owners=owner[pos],
        source_rows=support['training_rows'][pos],development=np.arange(NDEV),calibration=np.arange(NDEV,NDEV+NCAL))
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,roster=bind(path),
        support=inp['support_roles'],query_ids_sha256=truth.array_sha256(ids[pos]),
        roles='512 training-only probes,32 per owner, plus32 cost-only probes,2 per owner; all544 families distinct. Roster frozen before targets or query coordinates.',
        scope='Equal-window diagnostic conditional on existing fitted training support; not population-weighted or heldout generalization.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def project(ds):
    start=time.monotonic();r=registry();inp=r['inputs'][ds];out=directory(ds)
    if not QUAL.exists() or read(QUAL)['status']!='passed' or not (out/'prepare.json').exists():
        unresolved(out,'projection-attempt.json','Missing passed qualification or frozen probe roster');return
    prep=read(out/'prepare.json');a=np.load(checked(prep['roster']));pos=a['positions'];qi=a['query_ids'];qo=a['owners']
    source,support,x=teacher.native_support.support(ds)
    assert bind(source.role_path)==r['source_roles'][ds]
    pre=read(checked(inp['prepare']));assert teacher.atlas.sha_bytes(x)==pre['support_sha256'] and source.source_bindings==pre['source_bindings']
    assert np.array_equal(support.ids[pos],qi)
    state=np.load(checked(inp['state']));owner=state['training_owner'];qx=x[pos]
    cal=a['calibration'];tick=time.monotonic();pilot=targets(qx[cal],x,qi[cal],support.ids);seconds=time.monotonic()-tick
    forecast=4*seconds*len(pos)/len(cal)+90;remaining=900-(time.monotonic()-start)
    immutable(out/'target-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),
        pilot_rows=len(cal),pilot_seconds=seconds,forecast_remaining_seconds=forecast,available_seconds=remaining,
        formula='4*complete32-cost-probe source-truth time*544/32+90; includes source audits and subsequent placement.',created_utc=now()))
    if forecast>=remaining:source.close();unresolved(out,'projection-attempt.json','Registered source-target cost gate');return
    tr=targets(qx,x,qi,support.ids)
    size=sum(v.nbytes for v in tr.values() if isinstance(v,np.ndarray))
    if size>2*1024**2:
        source.close();unresolved(out,'projection-attempt.json','Full cutoff-tie target arrays exceed registered2MiB target storage limit; no ties dropped');return
    assert np.all(tr['eligible_counts']==len(x)-1)
    truth.save_truth(tr,out/'truth')
    nn,dd=teacher.base.local_search(x,qx,support.ids,qi,owner,qo)
    graph=np.load(checked(inp['graph_arrays']))
    assert np.array_equal(nn,graph['indices'][pos]) and np.array_equal(dd,graph['distances'][pos])
    assert not np.any(support.ids[nn]==qi[:,None])
    arrays=dict(query_ids=qi,positions=pos,owners=qo,anchor_indices=nn,anchor_distances=dd)
    for dim in (2,3):
        native=np.load(checked(inp[f'coordinates_d{dim}']))
        padded=native if dim==3 else np.c_[native,np.zeros(len(native),np.float32)]
        fn=affine.LocalAffineMap(x,padded);z,stats,weights=fn(qx,nn,dd)
        if dim==2:assert np.all(z['affine'][:,2]==0) and np.all(z['bary'][:,2]==0)
        attraction,_=teacher.kernel.place(native,nn,dd,qo,state['negative_candidates'],r['kernel']['a'],r['kernel']['b'],0.)
        arrays.update({f'd{dim}_fitted':native[pos],f'd{dim}_bary':z['bary'][:,:dim],
            f'd{dim}_affine':z['affine'][:,:dim],f'd{dim}_attraction':attraction,
            f'd{dim}_affine_statistics':stats,f'd{dim}_affine_weights':weights})
        assert np.array_equal(arrays[f'd{dim}_bary'],teacher.geometry.interpolation(native,nn,dd))
        expected,ew=affine.cpu_oracle(qx[:16],x,padded,nn[:16])
        assert np.allclose(z['affine'][:16],expected,atol=2e-6,rtol=2e-6)
        assert np.allclose(weights[:16],ew,atol=1e-10,rtol=1e-10)
        del fn
    assert np.array_equal(arrays['d2_affine_weights'],arrays['d3_affine_weights'])
    p=out/'query-placements.npz';np.savez_compressed(p,**arrays)
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(p),roster=prep['roster'],
        truth_manifest=bind(out/'truth/truth.json'),source_role=r['source_roles'][ds],
        exact_existing_graph_neighborhoods=True,self_excluded_source_and_targets=True,dimension_independent_affine_weights=True,
        mapping='Same fitted references in every cell; only query coordinates switch among native fitted, positive barycentric, existing attraction and fixed affine insertion.',
        source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),projection=bind(out/'projection.json'),completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
