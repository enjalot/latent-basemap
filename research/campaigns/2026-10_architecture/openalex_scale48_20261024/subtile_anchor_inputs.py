"""R41 provenance only: bind reference anchor rows to the current fixed map."""
from .common import *
from . import boundary_diffusion_routing as parent
from . import bulk_window_inputs as inputs
from experiments.openalex_windows_20261024.scale_atlas import vote_owner
import numpy as np
import time

AUDIT = ROOT/'reports/subtile-reference-anchor-inputs-v1.json'


def validate_rows(neighbors, training_owner, reference_owner, ids, expected_ids, chunk=16384):
    n=len(reference_owner)
    assert neighbors.ndim==2 and neighbors.shape[1]==15 and len(neighbors)>=n
    assert np.issubdtype(neighbors.dtype,np.integer)
    assert ids.ndim==expected_ids.ndim==1 and len(ids)>=n and len(expected_ids)==n
    np.testing.assert_array_equal(ids[:n],expected_ids)
    for first in range(0,n,chunk):
        a=np.asarray(neighbors[first:min(first+chunk,n)])
        assert ((a>=0)&(a<len(training_owner))).all()
        assert (np.diff(np.sort(a,axis=1),axis=1)>0).all()
        np.testing.assert_array_equal(vote_owner(training_owner[a]),reference_owner[first:first+len(a)])
    return n


def context(support,count):
    x=parent.context(support,count);c=x['case'];n=c['count']
    path=(PRIOR/'anchors-2m' if c['support']==2 else ROOT/'anchors-4m')/'openalex-denseon'/f"{c['role']}.json"
    receipt=read(path)
    assert receipt['status']=='complete' and receipt['dataset']=='openalex-denseon'
    assert receipt['role']==c['role'] and receipt['source_anchor_training_rows']==c['support']*1000000
    assert receipt['rows']==(1000000 if c['role']=='ref_heldout' else 8000000)
    assert receipt['training_gather']==x['bindings']['training_gather']
    assert receipt['stable_ids_prefix_of']==x['bindings']['source_roles'][c['role']]['ids']
    anchors=inputs.array(receipt['neighbors']);ids=inputs.array(receipt['stable_ids_prefix_of'])
    training_owner=inputs.array(x['bindings']['training_owner'])
    assert anchors.shape==(receipt['rows'],15)
    validate_rows(anchors,training_owner,x['owner'][:n],ids,x['ids'][:n])
    bindings=dict(x['bindings'],reference_anchor_receipt=bind(path),reference_anchors=receipt['neighbors'],
        reference_anchor_ids=receipt['stable_ids_prefix_of'])
    return dict(x,bindings=bindings,reference_anchors=anchors,training_owner=training_owner)


def run():
    start=time.monotonic();cpu=time.process_time();cases=[]
    # A small independent tie case and malformed input checks exercise this audit,
    # not the new routing algorithm or any evaluation outcomes.
    training=np.arange(45,dtype=np.int32)%5
    anchors=np.arange(30,dtype=np.int32).reshape(2,15)
    owners=np.array([0,0],np.int32);ids=np.array([101,102],np.int64)
    assert validate_rows(anchors,training,owners,ids,ids)==2
    bad=[]
    for name,aa,oo,ii in [
        ('duplicate',np.zeros_like(anchors),owners,ids),
        ('out_of_range',anchors+45,owners,ids),
        ('wrong_owner',anchors,owners+1,ids),
        ('wrong_ids',anchors,owners,ids[::-1]),
        ('floating_indices',anchors.astype(float),owners,ids),
        ('missing_column',anchors[:,:14],owners,ids)]:
        try:validate_rows(aa,training,oo,ii,ids)
        except (AssertionError,ValueError,IndexError):bad.append(name)
        else:raise AssertionError(name)
    for support,count in inputs.CASES:
        x=context(support,count)
        cases.append(dict(key=x['case']['key'],source_support_rows=support*1000000,reference_count=count,
            bindings=x['bindings'],all_reference_ids_replayed=True,all_reference_owner_votes_replayed=True,
            all_fifteen_anchors_distinct_and_in_range=True))
        print('R41 reference input audit',x['case']['key'],flush=True)
    immutable(AUDIT,dict(status='passed',source=bind(__file__),cases=cases,negative_fixtures_rejected=bad,
        inherited_sources=[bind(parent.__file__),bind(inputs.__file__)],
        new_reference_index_built=False,new_routes_built=False,evaluation_truth_opened=False,
        cpu_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':run()
