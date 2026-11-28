"""Public-query and training-anchor geometry, independent of reference truth."""
from .common import *
from . import reconstruction_routing_core as core
from .public_source import Source
import numpy as np
import time

BASE=ROOT/'reports/reconstruction-routing/source-weights'


def path(support):
    support=int(support);assert support in [2,4]
    return BASE/f'support{support}m'/'complete.json'


def gram(query,anchors):
    q=np.asarray(query);a=np.asarray(anchors)
    assert q.ndim==1 and a.shape==(15,len(q)) and q.dtype==a.dtype==np.float32
    assert np.isfinite(q).all() and np.isfinite(a).all()
    np.testing.assert_allclose(np.r_[np.linalg.norm(q),np.linalg.norm(a,axis=1)],1.,rtol=0,atol=5e-7)
    delta=a.astype(np.float64)-q.astype(np.float64)
    return delta@delta.T


def source_binding_check(source,bindings,support):
    role=f'train_{int(support)}m';g=read(bindings['training_gather']['path'])
    assert bind(bindings['training_gather']['path'])==bindings['training_gather']
    assert g['status']=='complete' and g['rows']==int(support)*1000000 and g['role_name']==role
    identity=g['role_identity'];train=source.arrays(role);query=source.arrays('dev_queries')
    for actual,key in [(train[0],'store_rows'),(train[1],'ordered_ids')]:
        p=Path(identity[key+'_path']);assert sha(p)==identity[key+'_sha256']
        np.testing.assert_array_equal(actual,np.load(p,mmap_mode='r'))
    for key,position in [('rows',2),('ids',3)]:
        assert bind(query[position])==bindings['source_roles']['dev_queries'][key]
    assert bindings['anchor_query_ids']==bindings['source_roles']['dev_queries']['ids']
    return dict(role_manifest=bind(source.path),training_gather=bindings['training_gather'],
        training_rows=bind(train[2]),training_ids=bind(train[3]),query_rows=bind(query[2]),query_ids=bind(query[3]),
        source_store=source.binding)


def prepare(support):
    from threadpoolctl import threadpool_limits
    from . import reconstruction_routing as study
    threadpool_limits(1);study.validate();support=int(support);assert support in [2,4]
    if support==4:assert read(study.BASE/'transfer-admitted.json')['transfer_admitted']
    start=time.monotonic();cpu=time.process_time();master=read(study.MASTER)
    row=next(c for c in master['cases'] if c['source_support_rows']==support*1000000 and c['reference_count']==1000000)
    b=row['inputs'];anchors=study.inputs.array(b['anchors']);assert anchors.shape==(4096,15)
    assert ((anchors>=0)&(anchors<support*1000000)).all()
    assert (np.diff(np.sort(anchors,axis=1),axis=1)>0).all()
    source=Source('openalex-denseon')
    try:
        binding=source_binding_check(source,b,support)
        queries=source.vectors('dev_queries',normalize=True)
        unique,inverse=np.unique(anchors,return_inverse=True)
        vectors=source.vectors(f'train_{support}m',unique,normalize=True)
        inverse=inverse.reshape(anchors.shape)
        assert len(queries)==4096
        grams=np.empty((4096,15,15));weights=np.empty((4096,3,15));details=np.empty((4096,3,len(core.DIAGNOSTIC_FIELDS)))
        for i in range(4096):
            grams[i]=gram(queries[i],vectors[inverse[i]])
            weights[i],details[i]=core.source_weights(grams[i])
        for i in [4095,2048,0]:
            replay=gram(queries[i],vectors[inverse[i]]);np.testing.assert_array_equal(replay,grams[i])
            w,d=core.source_weights(replay);np.testing.assert_array_equal(w,weights[i]);np.testing.assert_array_equal(d,details[i])
    finally:source.close()
    output=path(support);arrays=study.save_arrays(output.parent,dict(gram=grams,weights=weights,diagnostics=details))
    immutable(output,dict(status='complete',master=bind(study.MASTER),qualification=bind(study.QUAL),intent=bind(study.INTENT),
        source_support_rows=support*1000000,query_count=4096,anchors=b['anchors'],training_gather=b['training_gather'],
        query_ids=b['anchor_query_ids'],source_inputs=binding,arrays=arrays,arms=core.WEIGHT_ARMS,
        diagnostic_fields=core.DIAGNOSTIC_FIELDS,unique_training_anchors=len(unique),independent_replay_rows=[4095,2048,0],
        evaluation_truth_opened=False,reference_vectors_read=False,query_interactions=False,
        source=bind(__file__),core=bind(core.__file__),cpu_seconds=time.process_time()-cpu,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R53 source reconstruction weights complete',support,'M support',flush=True)


def load(support,reg,master):
    from . import bulk_window_inputs as inputs
    p=path(support);r=read(p)
    assert r['status']=='complete' and r['master']==bind(master) and r['source']==bind(__file__) and r['core']==bind(core.__file__)
    assert r['source_support_rows']==int(support)*1000000 and r['query_count']==4096
    assert not r['evaluation_truth_opened'] and not r['reference_vectors_read'] and not r['query_interactions']
    b=reg['inputs'];assert r['anchors']==b['anchors'] and r['training_gather']==b['training_gather'] and r['query_ids']==b['anchor_query_ids']
    assert r['arms']==core.WEIGHT_ARMS and r['diagnostic_fields']==core.DIAGNOSTIC_FIELDS
    w=inputs.array(r['arrays']['weights']);d=inputs.array(r['arrays']['diagnostics'])
    assert w.shape==(4096,3,15) and d.shape==(4096,3,len(core.DIAGNOSTIC_FIELDS))
    return lambda row:(w[int(row)],d[int(row)]),bind(p)
