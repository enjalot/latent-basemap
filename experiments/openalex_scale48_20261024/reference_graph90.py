"""Extend4M exact local graphs while replaying their original top15 bitwise.

Keep the original8M graph's GEMM dimensions and512-row batch boundaries, but
zero every excluded reference/query vector and mask it before selection. Only
the first4M reference features are read. This preserves the floating-point
arithmetic of retained pairwise scores without using excluded endpoints.
"""
from .common import *
import numpy as np
import time
import sys


def select(torch,sim,allowed,k):
    scores=sim.clone();scores[:,~allowed]=-torch.inf
    nk=k+1;_,idx=scores.topk(nk,dim=1,sorted=False);idx=idx.sort(dim=1,stable=True).values
    values=scores.gather(1,idx);order=values.sort(dim=1,descending=True,stable=True).indices
    idx=idx.gather(1,order);values=values.gather(1,order)
    tied=values[:,k-1]==values[:,k]
    for row in torch.nonzero(tied).flatten().tolist():
        full=scores[row].sort(descending=True,stable=True)
        idx[row]=full.indices[:nk];values[row]=full.values[:nk]
    assert torch.isfinite(values[:,:k]).all()
    return idx[:,:k],values[:,:k],int(tied.sum())


def qualify():
    from experiments.openalex_windows_20261024.prepare import setup
    torch=setup();rng=np.random.default_rng(111)
    for fixture in ['random','tied']:
        x=rng.normal(size=(144,24)).astype(np.float32)
        if fixture=='tied':x[:40]=x[40]
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        allowed=np.arange(len(x))%3!=0;keep=np.flatnonzero(allowed);zeros=x.copy();zeros[~allowed]=0
        old=torch.from_numpy(x).cuda();new=torch.from_numpy(zeros).cuda();mask=torch.from_numpy(allowed).cuda()
        for a in range(0,len(x),37):
            b=min(a+37,len(x));s0=old[a:b]@old.T;s1=new[a:b]@new.T
            take=np.flatnonzero(allowed[a:b]);np.testing.assert_array_equal(s0[take][:,mask].cpu(),s1[take][:,mask].cpu())
            s1[torch.arange(b-a,device='cuda'),torch.arange(a,b,device='cuda')]=-torch.inf
            idx,values,_=select(torch,s1[take],mask,15)
            dense=s0[take].cpu().numpy();dense[:,~allowed]=-np.inf;dense[np.arange(len(take)),a+take]=-np.inf
            expected=np.argsort(-dense,axis=1,kind='stable')[:,:15]
            np.testing.assert_array_equal(idx.cpu(),expected)
            np.testing.assert_array_equal(values.cpu(),np.take_along_axis(dense,expected,axis=1))
    # Real inherited OpenAlex source15 rows verify normalization and GEMM replay
    # before the full4M job allocates its reference feature buffer.
    from .public_source import Source
    regp=ROOT/'registrations/reference4m-graph90-v1.json';reg=read(regp)
    original=read(reg['original_graph']['path']);prefix=read(reg['prefix_graph']['path'])
    source=Source('openalex-denseon');records=[]
    for cell in [0,len(original['files'])//2,len(original['files'])-1]:
        with np.load(original['files'][cell]['path']) as a:oldrows=a['rows'].copy()
        with np.load(prefix['files'][cell]['path']) as a:prefixrows=a['rows'].copy();oldidx=a['indices'].copy()
        take=np.flatnonzero(oldrows<4000000);rows=oldrows[take];keep=prefixrows<4000000
        np.testing.assert_array_equal(rows,prefixrows[keep])
        tx=torch.zeros((len(oldrows),768),device='cuda',dtype=torch.float32)
        tx[take]=torch.from_numpy(source.vectors('proj_8m',rows,normalize=True)).cuda()
        allowed=torch.zeros(len(oldrows),device='cuda',dtype=torch.bool);allowed[take]=True
        mapping=np.full(len(oldrows),-1,np.int32);mapping[take]=np.arange(len(take))
        tested=0
        for a in [0,((len(oldrows)-1)//512)*512]:
            b=min(a+512,len(oldrows));batch=np.flatnonzero(oldrows[a:b]<4000000)
            if not len(batch):continue
            sim=tx[a:b]@tx.T
            sim[torch.arange(b-a,device='cuda'),torch.arange(a,b,device='cuda')]=-torch.inf
            idx,_,_=select(torch,sim[batch],allowed,90)
            np.testing.assert_array_equal(oldrows[idx[:,:15].cpu().numpy()],prefixrows[oldidx[keep,:][mapping[a+batch],1:16]])
            tested+=len(batch)
        records.append(dict(cell=cell,reference_queries_replayed=tested,original_graph=original['files'][cell],prefix_graph=prefix['files'][cell]))
        del tx,sim,idx;torch.cuda.empty_cache()
    source.close()
    write(ROOT/'reports/reference-graph90-qualification-v1.json',dict(status='passed',
        excluded_endpoint_zeroing_preserves_retained_gemm_scores_bitwise=True,
        dense_stable_sort_self_exclusion_and_boundary_ties=True,
        real_parent_source15_replay=records,registration=bind(regp),
        core=bind(Path(__file__)),completed_utc=now()))


def run():
    from experiments.openalex_windows_20261024.prepare import setup
    from .public_source import Source
    torch=setup();start=time.monotonic();regp=ROOT/'registrations/reference4m-graph90-v1.json';reg=read(regp)
    qual=read(reg['qualification']);assert qual['status']=='passed' and qual['core']==bind(Path(__file__))
    parent=read(reg['parent_fit']['path']);original=read(reg['original_graph']['path']);prefix=read(reg['prefix_graph']['path'])
    for key in ['parent_fit','original_graph','prefix_graph']:
        assert bind(reg[key]['path'])==reg[key]
    n=parent['reference_count'];assert n==4000000 and prefix['partition']==parent['partition']
    p=read(parent['partition']['path']);assert bind(parent['partition']['path'])==parent['partition']
    ids=np.load(p['ids']['path'],mmap_mode='r')[:n]
    source=Source('openalex-denseon');source_rows,source_ids=source.arrays('proj_8m')[:2]
    np.testing.assert_array_equal(ids,source_ids[:n])
    vectors=np.empty((n,768),np.float32);order=np.argsort(source_rows[:n],kind='stable')
    for a in range(0,n,32768):
        take=order[a:a+32768];vectors[take]=source.vectors('proj_8m',take,normalize=True)
    witness=np.array([0,n//2,n-1]);np.testing.assert_array_equal(vectors[witness],source.vectors('proj_8m',witness,normalize=True))
    source.close();out=Path(reg['output']);assert not out.exists();out.mkdir(parents=True)
    files=[];witnesses=[];total=ties=0;minimum=1000
    assert len(original['files'])==len(prefix['files'])==p['realized_leaves']
    for cell,(oldb,prefixb) in enumerate(zip(original['files'],prefix['files'])):
        assert bind(oldb['path'])==oldb and bind(prefixb['path'])==prefixb
        with np.load(oldb['path']) as a:oldrows=a['rows'].copy()
        with np.load(prefixb['path']) as a:prefixrows=a['rows'].copy();oldindices=a['indices'].copy()
        take=np.flatnonzero(oldrows<n);rows=oldrows[take];keep=prefixrows<n
        np.testing.assert_array_equal(rows,prefixrows[keep]);assert len(rows)>91
        np.testing.assert_array_equal(np.argsort(ids[rows],kind='stable'),np.arange(len(rows)))
        allowed=torch.zeros(len(oldrows),device='cuda',dtype=torch.bool);allowed[take]=True
        tx=torch.zeros((len(oldrows),768),device='cuda',dtype=torch.float32);tx[take]=torch.from_numpy(vectors[rows]).cuda()
        mapping=np.full(len(oldrows),-1,np.int32);mapping[take]=np.arange(len(take))
        indices=np.empty((len(rows),91),np.int32);indices[:,0]=np.arange(len(rows));filled=np.zeros(len(rows),bool)
        for a in range(0,len(oldrows),512):
            b=min(a+512,len(oldrows));batch=np.flatnonzero(oldrows[a:b]<n)
            if not len(batch):continue
            with torch.inference_mode():
                scores=tx[a:b]@tx.T
                scores[torch.arange(b-a,device='cuda'),torch.arange(a,b,device='cuda')]=-torch.inf
                ix,val,tied=select(torch,scores[batch],allowed,90);ties+=tied
                dest=mapping[a+batch];indices[dest,1:]=mapping[ix.cpu().numpy()];filled[dest]=True
                if a==0 and cell in [0,p['realized_leaves']//2,p['realized_leaves']-1]:
                    dense=scores[batch[0]].clone();dense[~allowed]=-torch.inf
                    full=dense.sort(descending=True,stable=True);np.testing.assert_array_equal(ix[0].cpu(),full.indices[:90].cpu())
                    ri=rows[dest[0]];selected=rows[indices[dest[0],1:]]
                    scalar=np.sum(vectors[selected].astype(np.float64)*vectors[ri].astype(np.float64),axis=1)
                    error=float(abs(scalar-val[0].cpu().numpy()).max());assert error<2e-6
                    witnesses.append(dict(cell=cell,reference_row=int(ri),fp64_score_error=error,full_stable_sort=True))
        assert filled.all() and (indices>=0).all()
        assert not (indices[:,1:]==np.arange(len(rows))[:,None]).any()
        # This is the admission gate: preserve every source15 used by the fitted parent.
        np.testing.assert_array_equal(rows[indices[:,:16]],prefixrows[oldindices[keep,:16]])
        path=out/f'leaf{cell:04d}.npz';np.savez(path,rows=rows,indices=indices);files.append(bind(path));total+=len(rows)
        del tx,scores,ix,val;torch.cuda.empty_cache()
        write(out/'progress.json',dict(completed_cells=cell+1,total_cells=p['realized_leaves'],rows=total,elapsed_seconds=time.monotonic()-start,updated_utc=now()))
        if cell%32==0:print('REFERENCE4M LONG GRAPH',cell,total,time.monotonic()-start,flush=True)
    assert total==n
    write(out/'complete.json',dict(status='complete',partition=parent['partition'],files=files,rows=n,
        neighbors_excluding_self=90,all4m_parent_source15_replayed_bitwise=True,
        original_shape_graph=reg['original_graph'],old_prefix_graph=reg['prefix_graph'],
        query_feature_rows_read=0,nonprefix_reference_feature_rows_read=0,query_endpoints=0,
        metric='Exhaustive FP32 cosine with inherited8MGEMM dimensions,512row boundaries,excluded inputs zeroedandmasked;stable source-ID ties;selfcolumn0then90neighbors.',
        role_manifest=source.record['role_manifest'],tie_rows=ties,witnesses=witnesses,
        qualification=bind(reg['qualification']),registration=bind(regp),source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':{'qualify':qualify,'run':run}[sys.argv[1]]()
