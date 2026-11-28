"""UNINSTALLED original OpenAlex A1M graph adapter for P2 R2.

Finite-CDF domain addendum applied; no new relations or P1 family/complement filtering. Called only inside a
separately admitted stage, after exact input ownership and source checks.
"""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
from .durable_common import ROOT,bind,checked,immutable,now
from .p1_assets import restore_graph
from .p1_source_assets_v1 import authenticate
from .p2_events_v3 import RootLaw,digest_array

POLICY={
    'identity':'p2-r2-original-weighted-directed-role-id-sort-v1',
    'positive_edges':'All original directed edges with byte-exact FP32 weights; sort by canonical stable endpoint IDs. No family exclusion, threshold, symmetrization, normalization or edge merging.',
    'invalid_originals':'Reject nonpositive/nonfinite weight, self relation or duplicate directed edge; no silent filtering. A changed graph law requires a new prospective recipe.',
    'negative_pairs':'Uniform ordered nonself stable-ID pairs, including same-family/source-neighbor pairs; noise is logged, not filtered.',
    'canonical_rows':'Exact guarded Source.Role output, in sorted stable-ID order; no repeated normalization/PCA and no endpoint deduplication.'}


def canonical_graph(ordered_ids,sources,targets,weights,identity):
    ids=np.asarray(ordered_ids);a=np.asarray(sources);b=np.asarray(targets);w=np.asarray(weights)
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(ids)<2 or len(ids)>2**32 or np.any(ids<0):
        raise ValueError('Original unique nonnegative integer stable IDs required')
    if (a.ndim!=1 or b.ndim!=1 or w.ndim!=1 or not len(a) or len(a)!=len(b) or len(a)!=len(w)
        or a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu' or w.dtype!=np.float32):
        raise ValueError('Exact original integer endpoints and FP32 weight vector required')
    n=len(ids)
    if np.any(a<0) or np.any(b<0) or np.any(a>=n) or np.any(b>=n):raise ValueError('Original endpoint outside role')
    if not np.isfinite(w).all() or np.any(w<=0):raise ValueError('Original weights invalid; no filter authorized')
    role_order=np.argsort(ids,kind='stable')
    sorted_ids=ids[role_order].astype(np.uint64)
    if np.any(sorted_ids[1:]<=sorted_ids[:-1]):raise ValueError('Duplicate canonical stable IDs')
    inverse=np.empty(n,np.uint32);inverse[role_order]=np.arange(n,dtype=np.uint32)
    canonical_a=inverse[a];canonical_b=inverse[b]
    order=np.lexsort((canonical_b,canonical_a))
    canonical_a=canonical_a[order];canonical_b=canonical_b[order];canonical_w=w[order]
    # RootLaw validates self/duplicate edges, positive finite-CDF mass, strict
    # stable-ID order, and takes immutable bytes-backed copies of all arrays.
    law=RootLaw(sorted_ids,canonical_a,canonical_b,canonical_w,identity=identity)
    report={'policy':POLICY,'original_edges':len(a),'retained_edges':len(law.a),
        'original_weight_sum_float64':float(w.sum(dtype=np.float64)),
        'canonical_weight_sum_float64':float(law.weights.sum(dtype=np.float64)),
        'original_arrays_sha256':{k:digest_array(v) for k,v in [('ids',ids),('sources',a),('targets',b),('weights',w)]},
        'role_order_sha256':digest_array(role_order),'law_bindings':law.bindings,
        'finite_cdf':law.cdf_metadata,'all_original_edges_and_FP32_weights_retained':True,
        'canonicalization':'Stable-ID ascending role permutation, inverse endpoint remapping, lexicographic directed-edge permutation only.'}
    return role_order,law,report


class CanonicalRows:
    def __init__(self,role,role_order,law):
        self.role=role;self.order=np.asarray(role_order,dtype=np.int64).copy();self.law=law
        self.shape=(len(law.ids),768);self.rows_read=0;self.gather_seconds=0.
        if not np.array_equal(np.asarray(role.ids)[self.order],law.ids):raise ValueError('Canonical role-ID mapping differs')
    def __len__(self):return len(self.order)
    def __getitem__(self,indices):
        indices=np.asarray(indices)
        if indices.ndim!=1 or indices.dtype.kind not in 'iu' or np.any(indices<0) or np.any(indices>=len(self.order)):
            raise ValueError('Exact bounded ordered endpoint vector required')
        start=time.monotonic();values=self.role[self.order[indices]]
        self.gather_seconds+=time.monotonic()-start;self.rows_read+=len(indices)
        if values.dtype!=np.float32 or values.shape!=(len(indices),768) or not np.isfinite(values).all():
            raise ValueError('Guarded canonical rows changed dtype/shape/finiteness')
        return values


def prepare(source,identity,output):
    output=Path(output)
    if output!=output.resolve() or output==ROOT/'phase-b' or not output.is_relative_to(ROOT/'phase-b') or output.exists():
        raise ValueError('New canonical owned P2 scratch scope required')
    output.mkdir(parents=True);started=time.monotonic()
    # This reused function only authenticates the existing source/graph lineage;
    # P1.prepare/canonical_edges/complement/anchor event law is never invoked.
    role,families,manifest=authenticate(source,identity)
    ids=np.asarray(role.ids);rows=np.asarray(role.rows)
    training=source.roles['records'][identity['role_name']]
    exact_ids=np.load(checked(training['ids']),mmap_mode='r',allow_pickle=False)
    exact_rows=np.load(checked(training['selector']),mmap_mode='r',allow_pickle=False)
    if (len(role)!=1000000 or ids.ndim!=1 or rows.ndim!=1 or ids.dtype.kind not in 'iu' or rows.dtype.kind not in 'iu'
        or np.any(ids<0) or np.any(rows<0) or not np.array_equal(ids,exact_ids) or not np.array_equal(rows,exact_rows)):
        raise ValueError('Exact registered ordered role IDs/selector differ')
    del exact_ids,exact_rows
    times={'authenticate_seconds':time.monotonic()-started};began=time.monotonic()
    raw=output/'restored-original-fuzzy-edges.npz'
    restored=restore_graph(identity['edge_archive']['path'],raw,expected_archive_sha256=identity['edge_archive']['sha256'],
        expected_raw_sha256=manifest['graph_sha256'],expected_raw_bytes=manifest['graph_bytes'])
    times['restore_seconds']=time.monotonic()-began;began=time.monotonic()
    with np.load(raw,allow_pickle=False) as original:
        if set(original.files)!={'sources','targets','weights','n_nodes'} or int(original['n_nodes'])!=1000000:
            raise ValueError('Original OpenAlex graph schema/population differs')
        a,b,w=original['sources'],original['targets'],original['weights']
        if len(a)!=manifest['n_edges']:raise ValueError('Original edge count differs')
        order,law,canonical=canonical_graph(ids,a,b,w,identity)
        same_family=families[a]==families[b]
        canonical['retained_nonself_same_family_edges']=int(same_family.sum())
        canonical['retained_nonself_same_family_weight']=float(w[same_family].sum(dtype=np.float64))
        del a,b,w,same_family
    times['load_sort_and_law_seconds']=time.monotonic()-began
    reader=CanonicalRows(role,order,law)
    producer={'schema':'p2-original-graph-law-producer-v1','status':'complete','created_utc':now(),
        'identity':identity,'original_graph_manifest':identity['edge_manifest'],
        'normalized_graph_input_sha256':manifest['normalized_input_full_sha256'],
        'training_role':training,'canonicalization':canonical,'law_bindings':law.bindings,
        'role_order_sha256':digest_array(order),'raw_recovery':restored,
        'timings':times,'elapsed_seconds':time.monotonic()-started,
        'retirement':'Raw recovery remains owned until the enclosing completed component receipt and retirement intent authenticate it. Failed scratch remains preserved.'}
    immutable(output/'complete.json',producer)
    return reader,law,producer


def qualify_canonicalization():
    ids=np.array([999,17,101],np.int64)
    a=np.array([2,1],np.int64);b=np.array([0,2],np.int64);w=np.array([3.,1.],np.float32)
    order,law,report=canonical_graph(ids,a,b,w,{'synthetic':'p2-original-order-fixture-v1'})
    if not (np.array_equal(order,[1,2,0]) and np.array_equal(law.ids,[17,101,999])
        and np.array_equal(law.a,[0,1]) and np.array_equal(law.b,[1,2]) and np.array_equal(law.weights,[1.,3.])):
        raise AssertionError('Stable-ID remapping changed original weighted edges')
    rejected=[]
    variants=[('duplicate-id',np.array([17,17,101],np.int64),a,b,w),
        ('self-edge',ids,np.array([1,1],np.int64),np.array([1,2],np.int64),w),
        ('duplicate-edge',ids,np.array([1,1],np.int64),np.array([2,2],np.int64),w),
        ('nonpositive',ids,a,b,np.array([3.,0.],np.float32)),
        ('nonfinite',ids,a,b,np.array([3.,np.nan],np.float32)),
        ('outside-role',ids,np.array([3,1],np.int64),b,w)]
    for name,vi,va,vb,vw in variants:
        try:canonical_graph(vi,va,vb,vw,{'synthetic':name})
        except ValueError:rejected.append(name)
        else:raise AssertionError('Invalid original accepted: '+name)
    class Role:
        def __init__(self):self.ids=ids;self.requested=[]
        def __getitem__(self,positions):
            self.requested.append(positions.tolist())
            return np.repeat(self.ids[positions,None].astype(np.float32),768,axis=1)
    role=Role();reader=CanonicalRows(role,order,law);actual=reader[np.array([2,0,2,1],np.uint32)]
    if role.requested!=[[0,1,0,2]] or not np.array_equal(actual[:,0],[999.,17.,999.,101.]):
        raise AssertionError('Guarded reads changed duplicate/order multiplicity')
    return {'status':'passed','independent_three_ID_remap':True,'weights_preserved':True,
        'invalid_original_rejections':rejected,'duplicate_endpoint_occurrences_preserved':True,
        'scope':'Synthetic ordering/validation/reader wrapper only; no real source authentication or preprocessing qualification.'}
