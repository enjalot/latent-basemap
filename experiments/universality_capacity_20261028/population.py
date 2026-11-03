"""U0 metadata-only inventory and complete transitive identity closure."""
from .common import *
from .jobs import spec, enqueue
import numpy as np
import time
import sys

MANIFESTS={
 'openalex':BENCH/'datasets/openalex-denseon/roles-rowwise-v1/manifest.json',
 'monet':BENCH/'datasets/monet-dino-pca768/roles-paired-cache-v3/manifest.json',
}
REG=ROOT/'registrations/U0-population-closure-v1.json'


def path_of(value):return Path(value['path'] if isinstance(value,dict) else value)


def inputs(ds):
    path=MANIFESTS[ds];m=read(path);i=m['identity_audit'];keys={k:path_of(v) for k,v in i['family_ids'].items()}
    keys['exact_vector']=path_of(i['exact_vector_digests'])
    protected=[path_of(i['protected_exclusions'])]
    for role in ['dev_queries','test_queries','ref_heldout']:
        q=Path(m['role_arrays'][role]);protected.append(q if q.is_absolute() else path.parent/q)
    if ds=='openalex':
        protected += [PRIOR/'data/fresh-queries'/f'{role}.store_rows.npy' for role in ['primary','reserve']]
    external={k:path_of(v) for k,v in i.get('external_protected_keys',{}).get('families',{}).items()}
    return dict(manifest=path,keys=keys,protected=protected,external=external,
                row_ids=Path(m['source']['row_id_path']),rows=m['source']['shape'][0],
                eligible_pool=Path(m['source']['source_index_path']) if ds=='openalex' else None)


def register():
    records={}
    for ds in MANIFESTS:
        v=inputs(ds)
        records[ds]=dict(manifest=bind(v['manifest']),rows=v['rows'],
            keys={k:bind(p) for k,p in v['keys'].items()},
            protected=[bind(p) for p in v['protected']],external={k:bind(p) for k,p in v['external'].items()},
            row_ids=bind(v['row_ids']),eligible_pool=bind(v['eligible_pool']) if v['eligible_pool'] else None)
    immutable(REG,dict(status='registered',experiment_id='UC-U0-population-closure-v1',campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),datasets=records,created_utc=now(),
        question='Can the existing populations support three disjoint4Mstreams, fixed heldouts and futureMONET8M/sampling reservations without inherited protected family leakage?',
        scope='Identity metadata only; no embeddings, scores, fresh outcomes, reserve outcomes or confirmation inference. IntegerSSCD0is valid. All-zero byte-family keys are missing; exact-vector zeros are invalid. Transitive closure covers the full available universe, not selected rows only.',
        exclusions='Inherit registered protected rows/external image keys; additionally exclude benchmarkdev/test/ref-heldout families, and ScaleExplained primary/reserve families by identity metadata. Projection-universe and prior training rows are reusable; this does not reuse historical scores as new confirmation.',
        construction='Globally union equal stable IDs, family keys and exact-vector digests. Verify every joining edge after compression, then exclude complete components touched by protected rows/external keys. This stage freezes no outcome-dependent selection.',
        next='A separately registered role allocation fixes seeds, atomic-family sampling, nested prefix rule, allpotentialtrainingunions, confirmation and reference roles before embeddings/fits.',
        forecast=dict(cpu_threads_each=4,wall_seconds_each=10800,ram_gib_each=36,disk_gib_each=1.3,total_cpu_core_hours_bound=30),
        stop='Missing/mismatched identity evidence, invalid digests, inadequateinventory or closure disagreement blocks only the affected data path. No disjointness relaxation.'))
    for ds in MANIFESTS:
        out=ROOT/'data'/ds/'identity-closure.json'
        enqueue(spec('00-population-'+ds,MODULE+'.population',['build',ds],threads=4,memory=36,seconds=10800,disk=1.3,
            outputs=[out],card='U0',experiment='UC-U0-population-closure-v1',registration=REG,sources=[__file__],category='preparation'))


def closure(keys,n,callback=None):
    from numba import njit
    @njit(cache=False)
    def union(parent,left,right):
        for a,b in zip(left,right):
            while parent[a]!=a:
                parent[a]=parent[parent[a]];a=parent[a]
            while parent[b]!=b:
                parent[b]=parent[parent[b]];b=parent[b]
            if a!=b:parent[max(a,b)]=min(a,b)
    parent=np.arange(n,dtype=np.uint32);events=[]
    for name,array in keys.items():
        t=time.monotonic();a=np.asarray(array)
        assert a.ndim==1 and len(a)==n
        order=np.argsort(a,kind='stable');ordered=a[order]
        same=ordered[1:]==ordered[:-1]
        if a.dtype.kind in 'VS':same &= ordered[1:]!=np.zeros(1,dtype=a.dtype)[0]
        pos=np.flatnonzero(same)
        union(parent,order[pos].astype(np.uint32),order[pos+1].astype(np.uint32))
        events.append(dict(key=name,equal_join_edges=int(len(pos)),seconds=time.monotonic()-t))
        del order,ordered,same,pos
        if callback:callback(events[-1])
    while True:
        compressed=parent[parent]
        if np.array_equal(parent,compressed):break
        parent=compressed
    return parent,events


def qualify():
    keys=dict(family=np.array([1,1,2,3,0,0]),vector=np.array([b'a',b'b',b'b',b'd',b'e',b'f'],dtype='S1'),missing=np.array([b'']*6,dtype='S1'))
    got,_=closure(keys,6);np.testing.assert_array_equal(got,[0,0,0,3,4,4])
    # No joining via the missing byte key; valid integer zero joins normally.
    return dict(transitive_family_vector=True,integer_zero_is_valid=True,zero_byte_key_is_missing=True)


def build(ds):
    t=time.monotonic();reg=read(REG);r=reg['datasets'][ds];checked(reg['source']);folder=ROOT/'data'/ds;folder.mkdir(parents=True,exist_ok=True)
    q=qualify();m=read(checked(r['manifest']));n=r['rows'];arrays={}
    for name,b in r['keys'].items():arrays[name]=np.load(checked(b),mmap_mode='r')
    stable=np.load(checked(r['row_ids']),mmap_mode='r');assert stable.shape==(n,)
    assert len(np.unique(stable))==n,'stable source IDs must be unique'
    for name in ['exact_vector','paired_full_exact_vector']:
        if name in arrays:assert not np.any(arrays[name]==np.zeros(1,dtype=arrays[name].dtype)[0]),'invalid missing vector digest'
    parent,events=closure(arrays,n,lambda v:print(json.dumps(v),flush=True))
    forbidden=np.zeros(n,dtype=bool);protected=[]
    for b in r['protected']:
        rows=np.load(checked(b),mmap_mode='r');assert rows.ndim==1 and rows.dtype.kind in 'iu' and (not len(rows) or int(rows.max())<n)
        forbidden[parent[rows]]=True;protected.append(dict(binding=b,rows=len(rows),components=int(np.count_nonzero(forbidden))))
    for key,b in r['external'].items():
        values=np.load(checked(b),mmap_mode='r');hits=np.flatnonzero(np.isin(arrays[key],values))
        forbidden[parent[hits]]=True;protected.append(dict(external_key=key,binding=b,matching_rows=len(hits),components=int(np.count_nonzero(forbidden))))
    allowed=np.ones(n,dtype=bool)
    if r['eligible_pool']:
        allowed[:]=False;allowed[np.load(checked(r['eligible_pool']),mmap_mode='r')]=True
    allowed &= ~forbidden[parent]
    eligible=np.flatnonzero(allowed).astype(np.uint32)
    # Complete-key adjacency is an independent verification after transitive closure.
    verifications=[]
    for name,a in arrays.items():
        order=np.argsort(a,kind='stable');values=a[order];same=values[1:]==values[:-1]
        if a.dtype.kind in 'VS':same &= values[1:]!=np.zeros(1,dtype=a.dtype)[0]
        pos=np.flatnonzero(same)
        assert np.array_equal(parent[order[pos]],parent[order[pos+1]])
        verifications.append(dict(key=name,all_joining_edges_closed=True,edges=len(pos)))
        del order,values,same,pos
    np.save(folder/'components.u32.npy',parent);np.save(folder/'eligible.u32.npy',eligible)
    np.save(folder/'protected-components.u32.npy',np.flatnonzero(forbidden).astype(np.uint32))
    unique,counts=np.unique(parent[eligible],return_counts=True)
    immutable(folder/'identity-closure.json',dict(status='complete',experiment_id=reg['experiment_id'],registration=bind(REG),dataset=ds,
        source_manifest=r['manifest'],full_source_rows=n,eligible_rows=len(eligible),eligible_families=len(unique),
        eligible_family_sizes=dict(max=int(counts.max()),quantiles=np.quantile(counts,[.5,.9,.99,1]).tolist()),
        components=bind(folder/'components.u32.npy'),eligible=bind(folder/'eligible.u32.npy'),protected_components=bind(folder/'protected-components.u32.npy'),
        protected_inputs=protected,fixture_checks=q,closure_events=events,full_key_verifications=verifications,
        metadata_only=True,protected_outcomes_opened=False,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    print(ds,len(eligible),'eligible rows',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
