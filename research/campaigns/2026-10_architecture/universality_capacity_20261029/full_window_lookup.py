"""H36: reconstruct the fixed H27 map in RAM and measure its full static index."""
from .common import *
from . import finer_full_population as mapping, strong_window_lookup as prior
from experiments.benchmark_20261019 import truth
import numpy as np
import scipy
import resource
import gc
import sys
import time

REG=ROOT/'registrations/hierarchy-full-window-lookup-v1.json'
QUAL=ROOT/'reports/hierarchy-full-window-lookup-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-full-window-lookup-enrollment-v1.json'
EXPERIMENT='UC-B2-H36-full-window-lookup-v1'
BOUNDS=dict(openalex=2100,monet=9300)
COUNTS=mapping.COUNTS
BUDGETS=(15,250,2000)
BATCHES=(1,32,256,1024)


def directory(ds):
    return ROOT/'hierarchy'/ds/'full-window-lookup-v1'


def registry():
    r=read(REG)
    for b in r['sources']:
        checked(b)
    return r


def rss():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1])*1024
    raise AssertionError('Current process RSS unavailable')


def unresolved(out,reason,projection=None):
    immutable(out/'lookup.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),
        reason=reason,projection=projection,completed_utc=now()))


def qualify():
    start=time.monotonic();r=registry();checks=[]
    for b in r['inherited_qualifications']:
        assert read(checked(b))['status']=='passed'
    for ds,inp in r['inputs'].items():
        p=read(checked(inp['full_projection']))
        assert p['references']==COUNTS[ds] and p['windows']==64 and p['dimension']==3
        assert not p['full_coordinates_persisted'] and p['all_query_coordinates_exact']
        with np.load(checked(inp['queries'])) as q, np.load(checked(inp['roles'])) as role, np.load(checked(inp['fine_arrays'])) as kept:
            assert np.array_equal(q['query_ids'],role['query_ids'])
            assert np.array_equal(q['d3'],kept['queries_dense'])
            assert kept['reference_dense'].shape==(1000000,3)
            assert np.unique(q['query_owner'][4096:5120]).tolist()==list(range(64))
        old=read(checked(inp['old_lookup']))
        assert old['scipy_version']==scipy.__version__ and old['numpy_version']==np.__version__
        checks.append(dict(dataset=ds,references=COUNTS[ds],exact_retained_query_identity=True,
            exact_one_million_retention_shape=True,all64_calibration_owners=True,
            inherited_index_library_versions_unchanged=True))
    immutable(QUAL,dict(status='passed',registration=bind(REG),checks=checks,
        scope='Existing H27 projection and H28 numerical index qualifications reused with their exact sources; actual full index still requires all64 dense oracles before timings.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def run(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease();start=time.monotonic();r=registry();inp=r['inputs'][ds];out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    if not QUAL.exists() or read(QUAL)['status']!='passed':
        unresolved(out,'Inherited implementation/input qualification did not pass');return
    tick=time.monotonic()
    for b in inp.values():
        checked(b)
    identity_seconds=time.monotonic()-tick
    previous=read(inp['full_projection']['path']);pre=read(inp['fine_prepare']['path'])
    state=dict(np.load(inp['fine_state']['path']));role=dict(np.load(inp['roles']['path']))
    saved=dict(np.load(inp['queries']['path']))
    with np.load(inp['fine_arrays']['path']) as a:
        old_one_million=a['reference_dense']
    with np.load(inp['root_arrays']['path']) as a:
        old_root=a['reference_global']
    assert old_root.shape==(4000000,2)
    old_owner=state['reference_owner']
    layout=np.load(inp['fine_coordinates']['path']);layout_sha=mapping.teacher.atlas.sha_bytes(layout)
    source,support,x=mapping.teacher.native_support.support(ds)
    assert bind(source.role_path)==r['source_roles'][ds]
    assert mapping.teacher.atlas.sha_bytes(x)==pre['support_sha256'] and source.source_bindings==pre['source_bindings']
    assert np.array_equal(support.ids,state['training_ids'])
    ref=source.role('reference_clean');n=len(ref);assert n==COUNTS[ds]
    ri=np.asarray(ref.ids,np.int64);assert truth.array_sha256(ri)==previous['reference_ids_sha256']
    assert np.array_equal(ri[:4000000],role['reference_ids'])
    q,pos,_=mapping.teacher.atlas.query_pack(ds,mapping.teacher.atlas.registry());qx=q['vectors'][pos];qi=role['query_ids']
    assert np.array_equal(q['ids'][pos],qi)
    def request(v,ids):
        return mapping.project_vectors(x,support.ids,state,{3:layout},v,ids,r['kernel'])
    rz,qo,qz=request(qx,qi)
    assert np.array_equal(rz,saved['root']) and np.array_equal(qo,saved['query_owner']) and np.array_equal(qz[3],saved['d3'])
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
        rr,oo,zz=request(qx[ix],qi[ix]);assert np.array_equal(rr,rz[ix]) and np.array_equal(oo,qo[ix]) and np.array_equal(zz[3],qz[3][ix])
    bulk=np.tile(np.arange(4096,5120),16);times=[]
    for repeat in range(2):
        tick=time.monotonic();rr,oo,zz=request(qx[bulk],qi[bulk]);times.append(time.monotonic()-tick)
        assert np.array_equal(rr,rz[bulk]) and np.array_equal(oo,qo[bulk]) and np.array_equal(zz[3],qz[3][bulk])
    order=np.argsort(ref.rows,kind='stable');observations=[]
    for begin in (0,n//2-10000,n-20000):
        ix=order[begin:begin+20000];loads=[]
        for repeat in range(2):
            tick=time.monotonic();v=ref[ix];loads.append(time.monotonic()-tick)
            if repeat:
                assert np.array_equal(v,old_values)
            old_values=v
        observations.append(dict(sorted_position=int(begin),rows=len(ix),cold_seconds=loads[0],warm_seconds=loads[1]))
    prior_components=previous['source_read_seconds']+previous['kernel_seconds']
    current_io=max(previous['source_read_seconds'],max(v['warm_seconds']/v['rows']*n for v in observations))
    current_kernel=times[-1]*n/len(bulk)
    forecast=2*max(prior_components,current_io+current_kernel)+1200
    remaining=BOUNDS[ds]-(time.monotonic()-start)
    immutable(out/'projection-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),
        inherited_complete_projection_components_seconds=prior_components,source_estimate_seconds=current_io,kernel_estimate_seconds=current_kernel,
        calibration_cold_warm_seconds=times,physical_source_segments=observations,forecast_remaining_seconds=forecast,available_seconds=remaining,
        formula='2*max(previous completed exact H27 source+kernel components, max(previous exact sourceIO,worst warm physicalsegment*N/rows)+current warm16384kernel*N/16384)+1200index/completion reserve',
        scope='New serving experiment and separately admitted dependency reconstruction. OriginalH27 bounds/gates remain unchanged.',created_utc=now()))
    if forecast>=remaining:
        source.close();unresolved(out,'Registered reconstruction cost gate');return
    rm=np.empty((n,3),np.float32);ro=np.empty(n,np.uint8)
    components=np.load(checked(r['components'][ds]),mmap_mode='r');forbidden=np.zeros(len(components),bool)
    forbidden[components[support.rows]]=True;forbidden[q['families'][pos]]=True
    load_seconds=kernel_seconds=0.;digest=hashlib.sha256();prefix=0
    for begin in range(0,n,20000):
        ix=order[begin:begin+20000];assert not forbidden[components[ref.rows[ix]]].any()
        tick=time.monotonic();v=ref[ix];load_seconds+=time.monotonic()-tick
        digest.update(ix.tobytes());digest.update(v.tobytes())
        tick=time.monotonic();rr,oo,zz=request(v,ref.ids[ix]);kernel_seconds+=time.monotonic()-tick
        assert np.isfinite(zz[3]).all();rm[ix],ro[ix]=zz[3],oo
        first=ix<1000000;prefix+=int(first.sum());assert np.array_equal(zz[3][first],old_one_million[ix[first]])
        old=ix<4000000;assert np.array_equal(rr[old],old_root[ix[old]]) and np.array_equal(oo[old],old_owner[ix[old]])
        if begin%1000000==0:
            write(out/'live.json',dict(status='reconstructing',rows=begin+len(ix),references=n,source_read_seconds=load_seconds,
                kernel_seconds=kernel_seconds,elapsed_seconds=time.monotonic()-start,updated_utc=now()))
    assert prefix==1000000 and layout_sha==mapping.teacher.atlas.sha_bytes(layout)
    coordinate_hash=mapping.teacher.atlas.sha_bytes(rm);owner_hash=mapping.teacher.atlas.sha_bytes(ro)
    assert coordinate_hash==previous['coordinate_sha256']['d3'] and owner_hash==previous['reference_owner_sha256']
    assert digest.hexdigest()==previous['source_stream_sha256']
    ix=np.array([0,999999,1000000,3999999,4000000,n-1,0]);rr,oo,zz=request(ref[ix],ref.ids[ix])
    assert np.array_equal(oo,ro[ix]) and np.array_equal(zz[3],rm[ix])
    projection=out/'reconstruction.json'
    immutable(projection,dict(status='complete',registration=bind(REG),dataset=ds,references=n,original=inp['full_projection'],
        coordinate_sha256=coordinate_hash,reference_owner_sha256=owner_hash,source_stream_sha256=digest.hexdigest(),
        reference_ids_sha256=truth.array_sha256(ri),all_full_population_hashes_exact=True,retained1m_coordinates_exact=True,
        old4m_roots_and_owners_exact=True,all_query_coordinates_exact=True,singleton_reverse_duplicate_exact=True,
        source_read_seconds=load_seconds,kernel_seconds=kernel_seconds,source_pca_verified_rows=source.verified_rows,
        full_reference_family_exclusions=True,full_coordinates_persisted=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close();del ref,source,support,x,order,forbidden,components,q,pos,old_one_million,old_root,old_owner,v,old_values
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    if BOUNDS[ds]-(time.monotonic()-start)<900:
        unresolved(out,'Less than registered900s remains for index construction/oracles/timing',bind(projection));return
    cal=np.arange(4096,5120);qm,qowner=qz[3][cal],qo[cal]
    assert not np.isin(qi[cal],ri).any()
    counts=np.bincount(ro,minlength=64);assert counts.min()>=2000
    before_rss=rss();tick=time.monotonic();index=prior.kernel.WindowIndex(rm,ri,ro);build_seconds=time.monotonic()-tick;after_rss=rss()
    represented=np.unique(qowner);assert represented.tolist()==list(range(64))
    witness=np.asarray([np.flatnonzero(qowner==i)[0] for i in represented]);oracles=[];tick=time.monotonic()
    for k in BUDGETS:
        got,_=index.lookup(qm[witness],qowner[witness],k);expected=prior.kernel.dense(index,qm[witness],qowner[witness],k)
        assert np.array_equal(got,expected)
        oracles.append(dict(k=k,full_dense_exact=True,queries=64,calibration_positions=witness.tolist(),
            owner_windows=represented.tolist(),positions_sha256=prior.array_sha(got)))
    oracle_seconds=time.monotonic()-tick;timings=[];hashes={}
    def observe(k,batch,repeat):
        tick=time.monotonic();positions,candidates=index.lookup(qm[:batch],qowner[:batch],k);seconds=time.monotonic()-tick
        h=prior.array_sha(positions);key=(k,batch)
        if key in hashes:
            assert hashes[key]==h
        hashes[key]=h
        timings.append(dict(k=k,batch=batch,repeat=repeat,seconds=seconds,queries_per_second=batch/seconds,
            cutoff_candidates_mean=float(candidates.mean()),cutoff_candidates_max=int(candidates.max()),positions_sha256=h))
        return seconds
    pilot=observe(2000,1024,0);timing_forecast=3*pilot*35+60;remaining=BOUNDS[ds]-(time.monotonic()-start)
    admitted=timing_forecast<remaining
    if admitted:
        for k in BUDGETS:
            for batch in BATCHES:
                for repeat in range(3):
                    if (k,batch,repeat)!=(2000,1024,0):observe(k,batch,repeat)
    assert coordinate_hash==mapping.teacher.atlas.sha_bytes(rm) and owner_hash==mapping.teacher.atlas.sha_bytes(ro)
    assert truth.array_sha256(ri)==previous['reference_ids_sha256']
    payload=dict(input_float32_coordinates=int(rm.nbytes),index_float64_coordinates=int(index.z.nbytes),
        reference_ids=int(index.ids.nbytes),owner_array=int(index.owner.nbytes),
        owner_partition_positions=sum(int(p.nbytes) for p,_,_ in index.windows.values()),
        tree_data=sum(int(t.data.nbytes) for _,t,_ in index.windows.values()),
        tree_indices=sum(int(t.indices.nbytes) for _,t,_ in index.windows.values()))
    immutable(out/'lookup.json',dict(status='complete',scientific_status='complete' if admitted else 'partial',registration=bind(REG),
        dataset=ds,references=n,windows=64,dimension=3,reconstruction=bind(projection),original_quality=inp['full_quality'],
        inherited_4m_lookup=inp['old_lookup'],input_identity_seconds=identity_seconds,index_build_seconds=build_seconds,
        oracle_seconds=oracle_seconds,oracle_checks=oracles,observations=timings,reference_owner_counts=counts.tolist(),
        timing_gate=dict(admitted=admitted,pilot_seconds=pilot,forecast_remaining_seconds=timing_forecast,remaining_seconds=remaining,
            formula='3*actual1024-queryB2000pilot*35remainingobservations+60; pilot is first ofthreeordered observations'),
        process_rss_before_index_bytes=before_rss,process_rss_after_index_bytes=after_rss,
        process_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),explicit_payload_bytes=payload,
        scipy_version=scipy.__version__,numpy_version=np.__version__,coordinates_and_ids_unchanged=True,
        validity='ExactH27fullpopulation coordinate/owner/source-stream/ID hashes; all64full dense indexoracles at15/250/2000, stable-IDties and unchanged coordinate inputs.',
        mechanism='Static coordinate indexing atfull population, distinct from source-space placement andquality. No newmap, target orreference visibility.',
        utility='Actualindexbuild and36ordered warm requests, payload/RSS/candidatecosts. Threeordered observations onsharedhost, not replication, causal speedup orproduction latencytails.',
        cost_scope='All reconstruction, source/PCA, calibration, denseoracles, indexing andtiming charged tothis wholeGPUstage because fullcoordinateslive only inRAM. Warmlookup excludespointinsertion, encoder, network, rendering andincrementalindexupdates; no clicked-reference selfexclusion.',
        memory_scope='CurrentRSS difference is a process delta, notisolated indexallocation; peakRSS is cumulative. Explicitarray payloads include deliberateindexcopies but omit tree-node/Python allocator overhead and canalias other inputs. Fullcoordinatecache notretained.',
        promotion='Not assessed',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
