"""Full eligible-corpus truth for all existing queries in eight fixed MONET regions."""
import gc
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from hierarchy_gpu import Lease
from monet_roles import header
from monet_global_coverage import normalized, gather_queries, blocks, N, TOL, ROLES

OUT = H/'monet-expanded-global-truth-v1'
OLD = H/'monet-global-coverage-v1'
WITNESS = None


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def prepare():
    eligible = np.load(OLD/'eligible-reference.bool.npy')
    assert eligible.shape == (N,) and eligible.dtype == bool and int(eligible.sum()) == 101076700
    oldspecs = read(OLD/'query-roles.json'); specs = []; witnesses = []
    for d in [2, 3]:
        for w in [0, 4, 8, 12]:
            folder = ROLES/f'{d}d-w{w:02d}'; record = read(folder/'roles.json')
            for name, digest in record['files'].items(): checked(folder/name, digest)
            rows = np.load(folder/'development-fullpos.u32.npy'); assert len(rows) == 128
            oldlocal = {x['development_local_row'] for x in oldspecs if x['dimension'] == d and x['window'] == w}
            # One previously unselected point per inner/outer half in each region.
            witnesses.extend(len(specs)+next(i for i in range(begin, begin+64) if i not in oldlocal) for begin in [0, 64])
            specs.extend({'dimension': d, 'window': w, 'development_local_row': i, 'full_position': int(row)} for i, row in enumerate(rows))
    rows = np.array([x['full_position'] for x in specs], np.uint32)
    assert len(rows) == len(np.unique(rows)) == 1024 and not eligible[rows].any()
    np.save(OUT/'query-fullpos.u32.npy', rows); write(OUT/'query-roles.json', specs)
    write(OUT/'reference-roles.json', {'reference_rows': int(eligible.sum()), 'eligible_mask_path': str(OLD/'eligible-reference.bool.npy'), 'eligible_mask_sha256': sha(OLD/'eligible-reference.bool.npy'), 'unchanged_all8192_query_and_protected_ID_family_policy': True, 'query_scope': 'All old development rows in eight pre-existing regions; no protected confirmation.'})
    return eligible, rows, specs, np.array(witnesses, int)


def run():
    tick=time.monotonic();plan=read(H/'monet-expanded-global-truth-intent-v1.json');write(OUT/'contract.json',plan)
    for path,digest in plan['input_sha256'].items():check();checked(path,digest)
    roles=read(ROLES/'summary.json')
    for record in roles['source_headers']:assert header(Path(record['path']))==record
    eligible,qids,specs,witness=prepare();query=gather_queries(qids)
    global WITNESS
    WITNESS = witness; nq = len(qids); assert nq == 1024
    np.save(OUT/'query-vectors.f32.npy',query)
    q64=query.astype(np.float64);self_score=np.sum(q64*q64,axis=1)
    assert np.max(abs(self_score-1))<1e-6
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(4)
    digests=[];clone_counts=[];cpu_error=0.;buffers=[[] for _ in qids];cpu_buffers=[[] for _ in WITNESS]
    with Lease('hierarchy-monet-expanded-global-truth') as lease:
        torch.cuda.set_per_process_memory_fraction(.8);torch.cuda.reset_peak_memory_stats()
        qgpu=torch.from_numpy(q64).to('cuda');clone_threshold=torch.from_numpy(self_score-1e-10).to('cuda')
        best=torch.full((nq,30),-torch.inf,dtype=torch.float64,device='cuda')
        best_ids=torch.zeros((nq,30),dtype=torch.int64,device='cuda')
        cpu_best=np.full((len(WITNESS),30),-np.inf)
        truth_entries=0
        for pass_number in [1,2]:
            hashes={};clones=np.zeros(nq,np.int64);processed=0;pass_start=time.monotonic()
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
                    if len(actual):clones+=np.bincount(actual[:,0].cpu().numpy(),minlength=nq)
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
    previous = read(OLD/'summary.json'); assert digests[0] == previous['source_embedding_sha256']
    oldspecs = read(OLD/'query-roles.json'); oldids, oldmass, oldoff = [np.load(OLD/name) for name in ['truth-indices.u32.npy', 'truth-weights.f64.npy', 'truth-indptr.u32.npy']]
    oldquery = np.load(OLD/'query-vectors.f32.npy'); index = {int(row): i for i, row in enumerate(qids)}; replayed = 0
    for oi, spec in enumerate(oldspecs):
        qi = index.get(spec['full_position'])
        if qi is None: continue
        assert specs[qi] == spec
        np.testing.assert_array_equal(query[qi], oldquery[oi])
        lo, hi = offsets[qi:qi+2]; ol, oh = oldoff[oi:oi+2]
        np.testing.assert_array_equal(ids[lo:hi], oldids[ol:oh]); np.testing.assert_array_equal(mass[lo:hi], oldmass[ol:oh]); replayed += 1
    assert replayed == 128
    for record in roles['source_headers']: assert header(Path(record['path'])) == record
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'queries': nq, 'regions': 8, 'reference_rows': int(eligible.sum()), 'old_global_queries_replayed_exactly': replayed,
          'query_roles_sha256': sha(OUT/'query-roles.json'), 'eligible_reference_sha256': sha(OLD/'eligible-reference.bool.npy'),
          'source_embedding_sha256': digests[0], 'both_source_hash_passes_match_prior_full_scan': True,
          'CPU_exhaustive_witness_query_indices': WITNESS.tolist(), 'CPU_full_reference_max_score_error': cpu_error,
          'CPU_witness_complete_truth_IDs_agree': True, 'exact_normalized_query_vectors_excluded_per_query': True,
          'GPU_peak_allocated_bytes': allocated, 'GPU_peak_reserved_bytes': reserved, 'sampled_whole_device_peak_bytes': lease.peak,
          'truth_counts': counts, 'files': {p.name: sha(p) for p in OUT.glob('*.npy')},
          'confirmation_opened': False, 'production_promotion': False,
          'scope': 'Global exact source truth for1024already-exposed development queries in eight fixed1Mregions,including128oldglobalprobes. No newfitting, confirmation, extra region independence or fullmapquality claim.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
