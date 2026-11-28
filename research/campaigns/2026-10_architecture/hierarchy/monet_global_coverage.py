"""Exact full-corpus source-neighbor coverage for512 fixed development queries."""
import gc
import hashlib
import mmap
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from hierarchy_gpu import Lease
from monet_roles import header, membership, KEYTYPE

OUT = H / 'monet-global-coverage-v1'
ROLES = H / 'monet-regional-roles-v1'
META = H / 'monet-identity-metadata-v1'
D = Path('/data2/monet')
N = 103816750
SPLIT = 19344847
BLOCK = 262144
TOL = 1e-12
WITNESS = np.array([0,63,64,127,128,255,383,511])


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def normalized(a):
    result = np.array(a, np.float32, order='C', copy=True)
    length = np.linalg.norm(result, axis=1, keepdims=True)
    assert np.isfinite(result).all() and np.all(length > 0)
    result /= length
    return result


def metadata_and_roles():
    prefix = np.load(META/'id-prefix.u16.npy',mmap_mode='r'); value = np.load(META/'id-value.u64.npy',mmap_mode='r')
    cluster = np.load(META/'cluster.u64.npy',mmap_mode='r')
    valid = np.load(META/'id-valid.bool.npy',mmap_mode='r') & np.load(META/'cluster-valid.bool.npy',mmap_mode='r')
    def keys(rows):
        a=np.empty(len(rows),KEYTYPE);a['prefix']=prefix[rows];a['value']=value[rows];return a
    protected=np.load(ROLES/'protected-rows.u32.npy')
    protected_keys=np.unique(keys(protected)); protected_families=np.unique(cluster[protected])
    query_families=np.load(ROLES/'query-families.u64.npy');query_keys=np.load(ROLES/'query-identities.npy')
    eligible=np.empty(N,bool)
    for begin in range(0,N,1048576):
        check();end=min(begin+1048576,N);pos=np.arange(begin,end,dtype=np.uint32)
        eligible[begin:end]=(valid[begin:end] & ~membership(pos,protected) &
            ~membership(cluster[begin:end],protected_families) & ~membership(cluster[begin:end],query_families) &
            ~membership(keys(pos),protected_keys) & ~membership(keys(pos),query_keys))
        write(OUT/'progress.json',{'status':'qualifying_global_reference_roles','utc':now(),'processed':end,'total':N})
    positions=np.flatnonzero(eligible).astype(np.uint32);before=len(positions)
    order=positions[np.lexsort((value[positions],prefix[positions]))]
    unique=np.ones(len(order),bool)
    unique[1:]=(prefix[order[1:]] != prefix[order[:-1]]) | (value[order[1:]] != value[order[:-1]])
    # np.lexsort is stable: each exactID keeps its first eligible full position.
    eligible[:]=False;eligible[order[unique]]=True
    np.save(OUT/'eligible-reference.bool.npy',eligible)
    write(OUT/'reference-roles.json',{'status':'complete','utc':now(),'before_ID_collapse':before,
        'reference_rows':int(eligible.sum()),'duplicate_ID_rows_removed':int((~unique).sum()),
        'protected_and_all8192_query_IDs_and_families_excluded':True,
        'eligible_reference_sha256':sha(OUT/'eligible-reference.bool.npy'),
        'exact_query_vector_policy':'Per-query identical normalizedFP32 vectors excluded during both exhaustive passes,includingdifferentIDs/families. No candidate labels used.'})
    specs=[]
    for d in [2,3]:
        for w in range(16):
            root=ROLES/f'{d}d-w{w:02d}';r=read(root/'roles.json')
            for name,digest in r['files'].items():checked(root/name,digest)
            dev=np.load(root/'development-fullpos.u32.npy')
            rng=np.random.default_rng(2026101901+d*100+w)
            selected=np.r_[np.sort(rng.choice(64,8,replace=False)),64+np.sort(rng.choice(64,8,replace=False))]
            for local in selected:specs.append({'dimension':d,'window':w,'development_local_row':int(local),'full_position':int(dev[local])})
    rows=np.array([r['full_position'] for r in specs],np.uint32)
    assert len(rows)==512 and len(np.unique(rows))==512 and not eligible[rows].any()
    np.save(OUT/'query-fullpos.u32.npy',rows);write(OUT/'query-roles.json',specs)
    del positions,order,unique,valid,protected_keys,protected_families;gc.collect()
    return eligible,rows,specs,keys


def gather_queries(rows):
    result=np.empty((len(rows),512),np.float32)
    for part,mask,offset in [('pool-20m',rows<SPLIT,0),('pool-complement-88m',rows>=SPLIT,SPLIT)]:
        mm=np.load(D/part/'clip512.f32.npy',mmap_mode='r');result[mask]=mm[rows[mask]-offset];del mm
    return normalized(result)


def blocks(eligible, digests):
    for part,offset in [('pool-20m',0),('pool-complement-88m',SPLIT)]:
        path=D/part/'clip512.f32.npy';mm=np.load(path,mmap_mode='r');hasher=hashlib.sha256()
        with path.open('rb') as source:hasher.update(source.read(mm.offset))
        for begin in range(0,len(mm),BLOCK):
            check();end=min(begin+BLOCK,len(mm));raw=mm[begin:end]
            hasher.update(memoryview(raw).cast('B'))
            mask=eligible[offset+begin:offset+end]
            positions=np.flatnonzero(mask).astype(np.uint32)+np.uint32(offset+begin)
            if len(positions):
                data=normalized(raw[mask]);yield positions,data,offset+end
                del data
            del raw;mm._mmap.madvise(mmap.MADV_DONTNEED)
        digests[str(path)]=hasher.hexdigest();del mm


def run():
    tick=time.monotonic();plan=read(H/'monet-global-coverage-intent-v1.json');write(OUT/'contract.json',plan)
    for path,digest in plan['input_sha256'].items():check();checked(path,digest)
    roles=read(ROLES/'summary.json')
    for record in roles['source_headers']:assert header(Path(record['path']))==record
    eligible,qids,specs,keys=metadata_and_roles();query=gather_queries(qids)
    np.save(OUT/'query-vectors.f32.npy',query)
    q64=query.astype(np.float64);self_score=np.sum(q64*q64,axis=1)
    assert np.max(abs(self_score-1))<1e-6
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(4)
    digests=[];clone_counts=[];cpu_error=0.;buffers=[[] for _ in qids];cpu_buffers=[[] for _ in WITNESS]
    with Lease('hierarchy-monet-fullcorpus-source-coverage') as lease:
        torch.cuda.set_per_process_memory_fraction(.8);torch.cuda.reset_peak_memory_stats()
        qgpu=torch.from_numpy(q64).to('cuda');clone_threshold=torch.from_numpy(self_score-1e-10).to('cuda')
        best=torch.full((512,30),-torch.inf,dtype=torch.float64,device='cuda')
        best_ids=torch.zeros((512,30),dtype=torch.int64,device='cuda')
        cpu_best=np.full((len(WITNESS),30),-np.inf)
        truth_entries=0
        for pass_number in [1,2]:
            hashes={};clones=np.zeros(512,np.int64);processed=0;pass_start=time.monotonic()
            for positions,data,full_processed in blocks(eligible,hashes):
                lease.check();check();x64=data.astype(np.float64);gpu=torch.from_numpy(x64).to('cuda')
                score=qgpu @ gpu.T
                independent=q64[WITNESS] @ x64.T
                observed=score[WITNESS].cpu().numpy()
                error=float(abs(independent-observed).max());assert error<=TOL;cpu_error=max(cpu_error,error)
                # Identical vectors necessarily have dot=self_score within a
                # conservative1e-10 band. Confirm full512component bit equality.
                potential=torch.nonzero(score>=clone_threshold[:,None],as_tuple=False)
                for begin in range(0,len(potential),8192):
                    pair=potential[begin:begin+8192];equal=torch.all(gpu[pair[:,1]]==qgpu[pair[:,0]],dim=1)
                    actual=pair[equal];score[actual[:,0],actual[:,1]]=-torch.inf
                    if len(actual):clones+=np.bincount(actual[:,0].cpu().numpy(),minlength=512)
                # IndependentCPU clone exclusion uses CPU scores and vectors.
                for wi,qi in enumerate(WITNESS):
                    candidate=np.flatnonzero(independent[wi]>=self_score[qi]-1e-10)
                    if len(candidate):
                        exact=np.all(data[candidate]==query[qi],axis=1);independent[wi,candidate[exact]]=-np.inf
                if pass_number==1:
                    local_k=min(30,len(positions));val,index=torch.topk(score,local_k,dim=1)
                    global_ids=torch.from_numpy(positions.astype(np.int64)).to('cuda')[index]
                    merged=torch.cat([best,val],1);all_ids=torch.cat([best_ids,global_ids],1)
                    best,take=torch.topk(merged,30,dim=1);best_ids=torch.gather(all_ids,1,take)
                    local=np.partition(independent,-local_k,axis=1)[:,-local_k:]
                    cpu_best=np.sort(np.partition(np.concatenate([cpu_best,local],1),-30,axis=1)[:,-30:],axis=1)[:,::-1]
                    del val,index,global_ids,merged,all_ids,take
                else:
                    selected=torch.nonzero(score>=threshold[:,None]-TOL,as_tuple=False)
                    rr=selected[:,0].cpu().numpy();cc=selected[:,1].cpu().numpy()
                    vv=score[selected[:,0],selected[:,1]].cpu().numpy()
                    truth_entries+=len(rr);assert truth_entries<=2000000,'complete truth CSR capacity;refuse truncation'
                    for qi in np.unique(rr):
                        take=rr==qi;buffers[int(qi)].append((positions[cc[take]],vv[take]))
                    for wi,qi in enumerate(WITNESS):
                        local=np.flatnonzero(independent[wi]>=boundaries[qi]-TOL)
                        if len(local):cpu_buffers[wi].append((positions[local],independent[wi,local]))
                    del selected,rr,cc,vv
                processed+=len(data)
                write(OUT/'progress.json',{'status':'exhaustive_fullcorpus_cosine','utc':now(),'pass':pass_number,
                    'full_rows_processed':full_processed,'total_full_rows':N,'eligible_rows_processed':processed,
                    'pass_seconds':time.monotonic()-pass_start,'CPU_full_reference_max_error':cpu_error,
                    'GPU_peak_allocated_bytes':torch.cuda.max_memory_allocated()})
                del gpu,score,x64,independent,observed,potential,data;gc.collect();lease.check()
            assert processed==eligible.sum()
            digests.append(hashes);clone_counts.append(clones)
            if pass_number==1:
                values=best.cpu().numpy();indices=best_ids.cpu().numpy().astype(np.uint32)
                assert np.isfinite(values).all()
                np.testing.assert_allclose(values[WITNESS],cpu_best,atol=TOL,rtol=0)
                boundaries=values[:,14].copy();threshold=torch.from_numpy(boundaries).to('cuda')
                np.save(OUT/'nearest30.u32.npy',indices);np.save(OUT/'nearest30-cosine.f64.npy',values)
                np.save(OUT/'CPU-witness-nearest30-cosine.f64.npy',cpu_best)
                write(OUT/'first-pass.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-pass_start,
                    'source_embedding_sha256':hashes,'CPU_top30_max_error':float(abs(values[WITNESS]-cpu_best).max()),
                    'exact_vector_clone_counts':clones.tolist()})
            else:
                assert digests[0]==digests[1]
                np.testing.assert_array_equal(clone_counts[0],clones)
        allocated=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
        del qgpu,best,best_ids,threshold;torch.cuda.empty_cache();lease.check()
    ids=[];mass=[];offsets=[0];counts=[]
    for qi,parts in enumerate(buffers):
        local_ids=np.concatenate([p[0] for p in parts]);scores=np.concatenate([p[1] for p in parts])
        order=np.argsort(local_ids);local_ids=local_ids[order];scores=scores[order]
        assert len(np.unique(local_ids))==len(local_ids)
        strict=scores>boundaries[qi]+TOL;band=abs(scores-boundaries[qi])<=TOL
        assert np.all(strict|band) and strict.sum()<15<=len(scores)
        weight=np.where(strict,1.,(15-int(strict.sum()))/int(band.sum()))
        assert abs(weight.sum()-15)<1e-10
        if qi in WITNESS:
            wi=int(np.flatnonzero(WITNESS==qi)[0]);cpu_ids=np.concatenate([p[0] for p in cpu_buffers[wi]])
            cpu_scores=np.concatenate([p[1] for p in cpu_buffers[wi]]);take=np.argsort(cpu_ids)
            np.testing.assert_array_equal(cpu_ids[take],local_ids)
            np.testing.assert_allclose(cpu_scores[take],scores,atol=TOL,rtol=0)
        ids.extend(local_ids.tolist());mass.extend(weight.tolist());offsets.append(len(ids))
        counts.append({'strict':int(strict.sum()),'boundary':int(band.sum())})
    ids=np.array(ids,np.uint32);mass=np.array(mass,np.float64);offsets=np.array(offsets,np.uint32)
    for name,array in [('truth-indices.u32.npy',ids),('truth-weights.f64.npy',mass),('truth-indptr.u32.npy',offsets),
                       ('truth-boundary.f64.npy',boundaries),('exact-vector-clone-counts.i64.npy',clone_counts[0])]:np.save(OUT/name,array)
    coverage=[]
    for qi,spec in enumerate(specs):
        d,w=spec['dimension'],spec['window'];key=f'{d}d-w{w:02d}';reference=np.load(ROLES/key/'reference-fullpos.u32.npy')
        lo,hi=offsets[qi:qi+2];truth=ids[lo:hi];weights=mass[lo:hi]
        row_coverage=weights[np.isin(truth,reference)].sum()/15
        identity_coverage=weights[membership(keys(truth),np.sort(keys(reference)))].sum()/15
        routes=np.load(H/f'monet-hierarchy-diagnostics-v1/{key}/parent-query-routes.i8.npy')[spec['development_local_row']]
        child=[]
        for j in routes[:2]:child.append(reference[np.load(H/f'monet-child-graphs-v2/{key}/child{int(j)}/parent-indices.u32.npy')])
        coverage.append({**spec,'source15_mass_in_regional_rows':float(row_coverage),
                         'source15_mass_in_regional_IDs':float(identity_coverage),
                         'source15_mass_in_first_child_rows':float(weights[np.isin(truth,child[0])].sum()/15),
                         'source15_mass_in_two_child_union_rows':float(weights[np.isin(truth,np.concatenate(child))].sum()/15)})
    for record in roles['source_headers']:assert header(Path(record['path']))==record
    summary={str(d):{key:float(np.mean([r[key] for r in coverage if r['dimension']==d])) for key in
             ['source15_mass_in_regional_rows','source15_mass_in_regional_IDs','source15_mass_in_first_child_rows','source15_mass_in_two_child_union_rows']} for d in [2,3]}
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'dimensions':summary,
        'queries':512,'reference_rows':int(eligible.sum()),'coverage':coverage,'truth_counts':counts,
        'source_embedding_sha256':digests[0],'two_full_source_hash_passes_equal':True,
        'CPU_exhaustive_witness_query_indices':WITNESS.tolist(),'CPU_full_reference_max_score_error':cpu_error,
        'CPU_witness_complete_truth_IDs_agree':True,'exact_normalized_query_vectors_excluded_per_query':True,
        'GPU_peak_allocated_bytes':allocated,'GPU_peak_reserved_bytes':reserved,'sampled_whole_device_peak_bytes':lease.peak,
        'files':{p.name:sha(p) for p in OUT.glob('*.npy')},'confirmation_quality_opened':False,
        'scope':'Full-corpus exactsource coverage diagnostic on512fixedpreviouslyopeneddevelopmentqueries. No newconfirmation, no full-map rankscore, and no representation-independent or corpus-probability-sample confidenceclaim.'})


if __name__=='__main__':
    with threadpool_limits(limits=4):run()
