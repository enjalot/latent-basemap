"""Fresh request features with exact development replay before first exposure."""
from .common import *
from .jobs import enqueue,spec
from . import fresh_primary
from experiments.openalex_scale48_20261024 import anchors4m as training
from experiments.openalex_scale48_20261024 import support_reference_transfer as reference
from experiments.openalex_scale48_20261024 import reconstruction_weights as weights_core
from experiments.openalex_windows_20261024.source_micro_core import TRI
from experiments.openalex_windows_20261024.scale_atlas import vote_owner
import numpy as np
import sys
import time

REG=ROOT/'registrations/fresh-primary-source-inputs-v1.json'
BASE=ROOT/'data/fresh-primary-inputs'
OUT=BASE/'receipt.json'


def load(b):return np.load(checked(b),mmap_mode='r')


def register():
    primary=read(fresh_primary.REG);fp=primary['references']['native_fit'];fit=read(checked(fp))
    p=read(checked(fit['partition']));tp=read(checked(p['original_partition']))
    anchor=PRIOR/'anchors-4m/openalex-denseon/dev_queries.json'
    qual=PRIOR/'reports/anchors-4m-canary-openalex-denseon-v1.json'
    assert read(qual)['source']==bind(training.__file__) and read(qual)['status']=='passed'
    immutable(REG,dict(status='registered',source=bind(__file__),primary_contract=bind(fresh_primary.REG),
        training_core=bind(training.__file__),reference_core=bind(reference.__file__),
        weight_core=bind(weights_core.__file__),weight_numerical_core=bind(weights_core.core.__file__),
        training_anchor_qualification=bind(qual),old_training_anchors=bind(anchor),
        old_reference_anchors=fit['query_source15'],reference_partition=fit['partition'],
        training_owner=tp['owner'],query_arrays=primary['queries']['arrays'],
        scope='Only fresh_primary4096. Read no reference evaluation truth and no reserve embeddings.',
        qualification='Replay all4096 development training and in-owner reference anchor indices before opening fresh vectors. Reference GEMMs use512 padded rows so request batching is numerically fixed; reject if this changes the saved development anchors.',
        anchor_rule='Exhaustive FP32 dot products of independently L2-normalized source vectors; TF32 off, exact boundary ties in signed stable-ID order. Owner chosen by training-anchor vote.',
        independent_requests='Replay full anchor/similarity arrays for three queries alone and reversed. Six fresh reference lookups compare to full stable sort; training lookup uses full stable sort and FP64 scalar witnesses.',
        timing='Record training index preparation, complete lookup including input reads, individual warmed training searches, in-owner reference lookup, and CPU source feature preparation. No GPU-transfer or cache-free claim is inferred from warm timings.'))
    enqueue(spec('fresh-primary-source-inputs-v1',MODULE+'.fresh_source_lookup',['run'],threads=4,memory=20,
        seconds=1800,gpu=True,disk=.1,outputs=[OUT]),dependencies=[{**bind(REG),'status':'registered'}])


def reference_lookup(torch,source,query,query_owner,ref_owner,ref_ids,witness_rows=()):
    # Stable-ID sorting reproduces the reference graph's endpoint order.
    order=np.lexsort((ref_ids,ref_owner));sizes=np.bincount(ref_owner);starts=np.r_[0,np.cumsum(sizes)]
    result=np.empty((len(query),15),np.int32);similarity=np.empty((len(query),15),np.float32)
    seen=np.zeros(len(query),bool);records=[];total_ties=0;start=time.monotonic()
    for cell in np.unique(query_owner):
        rows=order[starts[cell]:starts[cell+1]];queries=np.flatnonzero(query_owner==cell)
        rv=source.vectors('proj_8m',rows,normalize=True);tx=torch.from_numpy(rv).cuda()
        for first in range(0,len(queries),512):
            qr=queries[first:first+512];pad=np.minimum(np.arange(512),len(qr)-1)
            q=torch.from_numpy(query[qr[pad]]).cuda()
            with torch.inference_mode():
                scores=q@tx.T;ix,ties=reference.topk(torch,scores,15);total_ties+=ties
                result[qr]=rows[ix[:len(qr)].cpu().numpy()]
                similarity[qr]=scores[:len(qr)].gather(1,ix[:len(qr)]).cpu().numpy()
                for i,row in enumerate(qr):
                    if int(row) in witness_rows:
                        full=scores[i].sort(descending=True,stable=True)
                        np.testing.assert_array_equal(rows[full.indices[:15].cpu().numpy()],result[row])
                        selected=source.vectors('proj_8m',result[row],normalize=True).astype(np.float64)
                        scalar=np.sum(selected*query[row].astype(np.float64)[None,:],axis=1)
                        np.testing.assert_allclose(scalar,similarity[row],rtol=0,atol=2e-6)
                        records.append(dict(row=int(row),owner=int(cell),full_stable_sort=True,
                            FP64_selected_similarity_max_error=float(abs(scalar-similarity[row]).max())))
            seen[qr]=True
    assert seen.all() and (ref_owner[result]==query_owner[:,None]).all()
    torch.cuda.synchronize()
    return result,similarity,dict(seconds=time.monotonic()-start,tie_fallback_padded_rows=total_ties,witnesses=records)


def run():
    from basemap.run_controller import require_active_lease
    from experiments.benchmark_20261019.truth_roles import IndexedEmbeddingRole
    from experiments.openalex_scale48_20261024.public_source import Source
    start=time.monotonic();require_active_lease();reg=read(REG)
    for field,path in [('source',__file__),('training_core',training.__file__),('reference_core',reference.__file__),
                       ('weight_core',weights_core.__file__),('weight_numerical_core',weights_core.core.__file__)]:
        assert reg[field]==bind(path)
    primary=read(checked(reg['primary_contract']));checked(reg['training_anchor_qualification'])
    p=read(checked(reg['reference_partition']));n=primary['references']['count']
    owner=load(p['owner']);ids=load(p['ids']);train_owner=load(reg['training_owner'])
    a=training.ExactAnchors('openalex-denseon');torch=a.torch;source=a.source
    np.testing.assert_array_equal(source.arrays('proj_8m')[1][:n],ids[:n])
    oldq=source.vectors('dev_queries',normalize=True)
    old_train=load(read(checked(reg['old_training_anchors']))['neighbors']);old_refs=load(reg['old_reference_anchors'])
    observed=np.empty_like(old_train)
    for first in range(0,len(oldq),a.batch):observed[first:first+a.batch]=a.search(oldq[first:first+a.batch])[0]
    np.testing.assert_array_equal(observed,old_train)
    old_owner=vote_owner(train_owner[observed]);np.testing.assert_array_equal(old_owner,owner[n:])
    actual,_,dev_receipt=reference_lookup(torch,source,oldq,old_owner,owner[:n],ids[:n],[0,2048,4095])
    np.testing.assert_array_equal(actual,old_refs)
    immutable(BASE/'development-replay.json',dict(status='passed',registration=bind(REG),
        all4096_training_anchor_rows_bitwise=True,all4096_reference_anchor_rows_bitwise=True,
        all_original_owner_votes_bitwise=True,reference_receipt=dev_receipt,fresh_vectors_opened=False,completed_utc=now()))
    arrays=reg['query_arrays'];qrows=load(arrays['store_rows']);qi=load(arrays['stable_ids'])
    assert len(qrows)==len(qi)==4096 and not np.intersect1d(qi,ids[:n]).size
    immutable(BASE/'exposure.json',dict(status='registered',registration=bind(REG),query_role='fresh_primary',
        first_vector_access_utc=now(),reserve_opened=False))
    tick=time.monotonic();query=IndexedEmbeddingRole(source.store,qrows)[:]
    norms=np.linalg.norm(query,axis=1,keepdims=True);assert (norms>0).all() and np.isfinite(norms).all();query/=norms
    ta=np.empty((4096,15),np.int32);sim=np.empty((4096,15),np.float32)
    for first in range(0,4096,a.batch):ta[first:first+a.batch],sim[first:first+a.batch]=a.search(query[first:first+a.batch])
    torch.cuda.synchronize();training_seconds=time.monotonic()-tick
    query_owner=vote_owner(train_owner[ta]);witness=np.array([0,2048,4095]);warm=[]
    for rows in [witness,witness[::-1],*map(lambda v:np.array([v]),witness)]:
        t=time.monotonic();ix,vs=a.search(query[rows]);torch.cuda.synchronize();warm.append(dict(rows=len(rows),seconds=time.monotonic()-t))
        np.testing.assert_array_equal(ix,ta[rows]);np.testing.assert_array_equal(vs,sim[rows])
    with torch.inference_mode():
        padded=query[witness[np.minimum(np.arange(a.batch),len(witness)-1)]]
        full=(torch.from_numpy(padded).cuda()@a.tx.T)[:len(witness)].sort(dim=1,descending=True,stable=True)
        np.testing.assert_array_equal(a.order[full.indices[:,:15].cpu().numpy()],ta[witness])
    scalar=[]
    for row in [0,4095]:
        q=query[row].astype(np.float64);better=0;values=np.empty(15)
        for first in range(0,4000000,16384):
            x=a.xview[first:first+16384].astype(np.float64);dots=x@q
            better+=int((dots>float(sim[row,-1])+2e-6).sum())
            keep=(ta[row]>=first)&(ta[row]<first+len(x));values[keep]=dots[ta[row,keep]-first]
        assert better<15;np.testing.assert_allclose(values,sim[row],rtol=0,atol=2e-6)
        scalar.append(dict(row=row,strictly_better_beyond_2e_6=better,selected_FP64_max_error=float(abs(values-sim[row]).max())))
    training_preparation=a.preparation_seconds;del a.tx;torch.cuda.empty_cache()
    ra,rs,reference_timing=reference_lookup(torch,source,query,query_owner,owner[:n],ids[:n],np.linspace(0,4095,6,dtype=int))
    for rows in [witness[::-1],*map(lambda v:np.array([v]),witness)]:
        ix,vs,_=reference_lookup(torch,source,query[rows],query_owner[rows],owner[:n],ids[:n])
        np.testing.assert_array_equal(ix,ra[rows]);np.testing.assert_array_equal(vs,rs[rows])
    tick=time.monotonic();grams=np.empty((4096,120),np.float32);training_gram=np.empty((4096,15,15))
    weights=np.empty((4096,3,15));diagnostics=np.empty((4096,3,len(weights_core.core.DIAGNOSTIC_FIELDS)))
    for first in range(0,4096,64):
        rows=np.arange(first,first+64)
        rv=source.vectors('proj_8m',ra[rows].ravel(),normalize=True).reshape(len(rows),15,768).astype(np.float64)
        delta=rv-query[rows,None,:].astype(np.float64)
        value=np.einsum('bid,bjd->bij',delta,delta,optimize=False);grams[rows]=value[:,TRI[0],TRI[1]].astype(np.float32)
        tv=source.vectors('train_4m',ta[rows].ravel(),normalize=True).reshape(len(rows),15,768)
        for i,row in enumerate(rows):
            training_gram[row]=weights_core.gram(query[row],tv[i])
            weights[row],diagnostics[row]=weights_core.core.source_weights(training_gram[row])
    features_seconds=time.monotonic()-tick;saved={}
    for key,value in dict(query_normalized=query,training_anchors=ta,training_similarities=sim,query_owner=query_owner,
        reference_anchors=ra,reference_similarities=rs,reference_gram_packed=grams,training_gram=training_gram,
        weights=weights,weight_diagnostics=diagnostics).items():
        path=BASE/(key+'.npy');assert not path.exists();np.save(path,value);saved[key]=bind(path)
    source.close()
    immutable(OUT,dict(status='complete',registration=bind(REG),primary_contract=reg['primary_contract'],arrays=saved,
        query_arrays=arrays,reference_partition=reg['reference_partition'],training_owner=reg['training_owner'],
        development_replay=bind(BASE/'development-replay.json'),training_index_preparation_seconds=training_preparation,
        training_lookup_including_query_read_seconds=training_seconds,training_warm_queries=warm,
        training_scalar_witnesses=scalar,reference_lookup=reference_timing,source_feature_seconds=features_seconds,
        bitwise_single_and_reversed_anchor_requests=True,evaluation_truth_opened=False,reserve_opened=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Fresh primary source inputs complete',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
