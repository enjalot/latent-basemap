"""Bound training-only materialization, induced graph and source contexts."""
from .common import *
from .jobs import enqueue, spec
import numpy as np
import sys
import time

REG=ROOT/'registrations/pilot-substrate-v1.json'
OUT=ROOT/'reports/pilot-substrate-v1.json'


def slim(binding):
    return {k:binding[k] for k in ['path','sha256']}


def register():
    roles=ROOT/'reports/data-roles-v1.json';assert read(roles)['status']=='complete'
    base=RANK/'specs/oa-2000000-N2-common-v3.json';b=read(base)
    fit=Path(b['output_dir'])/'fit_receipt.json';f=read(fit)
    gather=Path(b['gather_receipt_path']);g=read(gather)
    graph=Path(b['graph']['directory'])/'graph_receipt.json';gg=read(graph)
    immutable(REG,dict(status='registered',experiment_id='BDS-DATA-01-substrate-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),roles=bind(roles),
        base=bind(base),parent=bind(fit),gather=bind(gather),gathered_vectors=slim(g['output']),
        graph_receipt=bind(graph),knn=slim(gg['artifacts']['knn_indices.npy']),
        fuzzy=dict(path=b['edges_path'],sha256=f['binding']['edges_sha256']),
        parent_train_coordinates=slim(f['inference_roles']['train']['coordinates']),
        source_identity=b['source_vector_store_identity'],
        graph_policy='Induce the retained weighted symmetric2M fuzzy graph on the complete pilot-fit families, preserving weights; record lost edge mass, components and isolated rows. This is a pilot graph, not a new exact-global-kNN graph.',
        native_sampling_policy='P1 compares matched native-pair objectives on this same induced graph. Parent-frozen rank-negative refreshes ensure identical pair draws across architectures. Full2M followup requires a new registration.',
        context_policy=dict(anchor_count_per_role=128,roles=['fit','validation'],sizes=[32,256],
            max_hops=4,max_candidates=1024,view_seeds=[2026102711,2026102712,2026102713],
            shared_fraction=.5,order='BFS each frontier in stable-ID order; visit neighbor lists in stable-ID order; exclude all internal-validation rows except the evaluation anchor. Rank bounded candidates by FP64 cosine on decoded normalizedFP32 vectors with stable-ID ties.',
            construction='Context anchors sampled evenly within frozen fit/validation roles. Preserve anchor plus floor((size-1)/2) nearest shared IDs; independently sample remaining IDs per fixed view seed. Record actual overlap. Contexts are bounded source neighborhoods, not exact global top256.',
            teacher_exposure='Teacher fitting uses context rows from allowed2M minus internal validation. Validation anchor is held out from every fitted local map. Context construction is allowed to use its source embedding only for declared insertion/evaluation. Students may not fit validation rows; actual teacher support and student endpoint exposure must be separately registered.'),
        calibration_policy='Only fitting-role coordinates determine displacement bound, prototype choices and later loss scales. No development outcomes or predecessor confirmation access.',
        outputs=[str(OUT)]))
    enqueue(spec('pilot-substrate-v1',MODULE+'.prepare_pilot',['run'],threads=2,memory=10,
        seconds=1200,disk=1.2,outputs=[OUT],card='shared',experiment='BDS-DATA-01-substrate-v1',
        registration=REG,sources=[__file__,Path(__file__).with_name('common.py')]))


def normalized(x):
    x=np.asarray(x,np.float32)
    norms=np.linalg.norm(x,axis=1,keepdims=True)
    assert (norms>0).all() and np.isfinite(norms).all()
    return x/norms


def candidates(anchor,knn,stable_ids,excluded,max_hops=4,limit=1024):
    seen={int(anchor)};frontier=[int(anchor)]
    for _ in range(max_hops):
        nxt=[]
        for row in sorted(frontier,key=lambda v:int(stable_ids[v])):
            for value in sorted(knn[row],key=lambda v:int(stable_ids[v])):
                v=int(value)
                if v in seen or excluded[v]:continue
                seen.add(v);nxt.append(v)
                if len(seen)>=limit:
                    return np.array(sorted(seen),np.int64)
        frontier=nxt
        if not frontier:break
    return np.array(sorted(seen),np.int64)


def run():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    start=time.monotonic();r=read(REG);checked(r['source'])
    role=read(checked(r['roles']));base=read(checked(r['base']))
    checked(r['gather']);checked(r['graph_receipt']);checked(r['parent'])
    x=np.load(checked(r['gathered_vectors']),mmap_mode='r')
    q=np.load(checked(r['parent_train_coordinates']),mmap_mode='r')
    knn=np.load(checked(r['knn']),mmap_mode='r')
    rows={k:np.load(checked(role['arrays'][k+'.parent_positions'])) for k in ['fit','validation','old']}
    parent_ids=np.load(base['roles']['train']['ids'],mmap_mode='r')
    out=ROOT/'data/pilot-v1';out.mkdir(exist_ok=False);arrays={}
    def save(name,arr):
        p=out/(name+'.npy');np.save(p,arr);arrays[name]=bind(p)
    for key in ['fit','validation']:
        values=normalized(x[rows[key]])
        save(key+'.vectors.f32',values)
        save(key+'.parent_coordinates.f32',np.asarray(q[rows[key]]))
    # Full source payload is not duplicated. A retained full-file identity and
    # exact source witnesses connect the allowed gathered2M to the original.
    source_id=r['source_identity'];sp=Path(source_id['path']);st=sp.stat()
    assert st.st_size==source_id['bytes'] and st.st_mtime_ns==source_id['mtime_ns']
    assert sha(source_id['verification_receipt_path'])==source_id['verification_receipt_sha256']
    source=np.load(sp,mmap_mode='r');selectors=np.load(base['roles']['train']['store_rows'],mmap_mode='r')
    witness=np.linspace(0,len(x)-1,128,dtype=np.int64)
    np.testing.assert_array_equal(x[witness],source[selectors[witness]])
    del source
    with np.load(checked(r['fuzzy'])) as edges:
        src=edges['sources'];dst=edges['targets'];weight=edges['weights']
        assert int(edges['n_nodes'])==len(x)
        mapping=np.full(len(x),-1,np.int32);mapping[rows['fit']]=np.arange(len(rows['fit']),dtype=np.int32)
        keep=(mapping[src]>=0)&(mapping[dst]>=0)
        si=mapping[src[keep]];di=mapping[dst[keep]];wi=weight[keep]
        ep=out/'fuzzy_edges.npz'
        np.savez(ep,sources=si,targets=di,weights=wi,n_nodes=np.asarray(len(rows['fit'])))
        arrays['fuzzy_edges']=bind(ep)
        degree=np.bincount(si,minlength=len(rows['fit']))
        adj=csr_matrix((np.ones(len(si),np.uint8),(si,di)),shape=(len(rows['fit']),len(rows['fit'])))
        ncomp,component=connected_components(adj,directed=False)
        save('graph.components',component)
        graph_diagnostic=dict(original_edges=len(src),retained_edges=len(si),
            retained_fraction=float(keep.mean()),retained_weight_fraction=float(wi.sum(dtype=np.float64)/weight.sum(dtype=np.float64)),
            isolated_rows=int((degree==0).sum()),components=int(ncomp),
            degree_quantiles=np.quantile(degree,[0,.1,.5,.9,1]).tolist(),
            interpretation='Uniform family-closed pilot induction reduces neighborhood support. Report this target change; do not infer failure of full-support native training from a pilot result.')
    excluded=np.zeros(len(x),bool);excluded[rows['validation']]=True
    context=[];meta=[];pool_offsets=[0];pool_values=[]
    for label in ['fit','validation']:
        anchors=rows[label][np.linspace(0,len(rows[label])-1,128,dtype=np.int64)]
        for anchor in anchors:
            pool=candidates(anchor,knn,parent_ids,excluded)
            values=normalized(x[pool]).astype(np.float64)
            av=normalized(x[[anchor]])[0].astype(np.float64)
            dist=1-values@av
            near=pool[np.lexsort((parent_ids[pool],dist))]
            near=near[near!=anchor]
            pool_values.extend(near.tolist());pool_offsets.append(len(pool_values))
            for size in [32,256]:
                if len(near)<size-1:
                    meta.append(dict(role=label,anchor=int(anchor),size=size,status='short',available=len(near)+1))
                    continue
                shared=near[:(size-1)//2];rest=near[len(shared):]
                views=[]
                for seed in r['context_policy']['view_seeds']:
                    rng=np.random.default_rng(np.random.SeedSequence([seed,int(parent_ids[anchor]),size]))
                    extra=rng.choice(rest,size=size-1-len(shared),replace=False)
                    view=np.r_[anchor,shared,extra].astype(np.int64);views.append(view)
                    context.append(view)
                meta.append(dict(role=label,anchor=int(anchor),size=size,status='complete',
                    context_indices=list(range(len(context)-3,len(context))),
                    common_other_ids=len(set(views[0][1:])&set(views[1][1:])),
                    view_seeds=r['context_policy']['view_seeds']))
    offsets=np.r_[0,np.cumsum([len(v) for v in context])]
    save('contexts.offsets',offsets);save('contexts.parent_positions',np.concatenate(context))
    save('candidate_pools.offsets',np.asarray(pool_offsets,np.int64));save('candidate_pools.parent_positions',np.asarray(pool_values,np.int64))
    context_path=out/'contexts.json';write(context_path,meta);arrays['contexts_metadata']=bind(context_path)
    fitted=np.asarray(q[rows['fit']],np.float64);center=np.median(fitted,axis=0)
    radius=float(np.quantile(np.linalg.norm(fitted-center,axis=1),.95))
    immutable(OUT,dict(status='complete',experiment_id='BDS-DATA-01-substrate-v1',registration=bind(REG),
        arrays=arrays,counts=role['counts'],graph=graph_diagnostic,
        contexts=dict(complete=sum(m['status']=='complete' for m in meta),short=sum(m['status']=='short' for m in meta),
            actual_teacher_rows='Individual context IDs recorded; all nonanchor validation rows excluded.'),
        training_coordinate_calibration=dict(center=center.tolist(),p95_radius=radius,residual_per_axis_bound=.25*radius),
        original_source_witness_count=128,source_cache_full_sha_verified=True,
        predecessor_confirmation_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print(json.dumps(dict(status='complete',graph=graph_diagnostic,contexts=read(OUT)['contexts'])),flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
