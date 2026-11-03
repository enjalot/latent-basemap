"""Qualified support neighbors and exact heldout-reference source truth."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from common import H,guard,now,read,write,sha
from gpu import Lease


def normalized(x):
    x=np.asarray(x,np.float64);return x/np.linalg.norm(x,axis=1,keepdims=True)


def support_neighbors(reference,queries,lease,folder):
    k=30;take=96;r=normalized(reference);q=normalized(queries);nq=len(q)
    rg=torch.as_tensor(r.astype(np.float32),device='cuda')
    index=np.empty((nq,k),np.int32);cosine=np.empty((nq,k),np.float64)
    for begin in range(0,nq,1024):
        lease.check();end=min(begin+1024,nq);qg=torch.as_tensor(q[begin:end].astype(np.float32),device='cuda')
        score=qg@rg.T;_,ix=torch.topk(score,take,dim=1);ix=ix.cpu().numpy()
        for b in range(0,len(ix),128):
            ids=ix[b:b+128];dots=np.einsum('nd,nkd->nk',q[begin+b:begin+b+len(ids)],r[ids])
            order=np.lexsort((ids,-dots),axis=1)[:,:k]
            index[begin+b:begin+b+len(ids)]=np.take_along_axis(ids,order,axis=1)
            cosine[begin+b:begin+b+len(ids)]=np.take_along_axis(dots,order,axis=1)
        if begin%16384==0:write(folder/'progress.json',{'status':'support_neighbors','utc':now(),'rows':end,'total':nq})
    del rg,qg,score;torch.cuda.empty_cache()
    witness=np.unique(np.r_[np.linspace(0,nq-1,48).astype(int),np.arange(nq-16,nq)])
    credits=[];error=0
    for begin in range(0,len(witness),8):
        lease.check();w=witness[begin:begin+8];oracle=q[w]@r.T
        for row,query in zip(oracle,w):
            cutoff=np.partition(row,-k)[-k];strict=np.flatnonzero(row>cutoff+1e-12)
            pred=index[query];good=np.isin(pred,strict).sum();ties=np.sum(abs(row[pred]-cutoff)<=1e-12)
            credits.append((good+min(ties,k-len(strict)))/k)
            error=max(error,float(np.max(abs(row[pred]-cosine[query]))))
    assert np.mean(credits)>=.995 and min(credits)>=.98
    return index,cosine,{'witnesses':witness.tolist(),'mean_recall':float(np.mean(credits)),'min_recall':float(min(credits)),
        'max_score_error':error,'source':'CPUFP64exhaustive','k':k,'FP32_candidates':96}


def source_truth(reference,queries,lease):
    r=normalized(reference);q=normalized(queries);rg=torch.as_tensor(r,device='cuda');indices=[];weights=[];offsets=[0]
    for begin in range(0,len(q),64):
        lease.check();qg=torch.as_tensor(q[begin:begin+64],device='cuda');dot=(qg@rg.T).cpu().numpy()
        for row in dot:
            cutoff=np.partition(row,-15)[-15];strict=row>cutoff+1e-12;tie=abs(row-cutoff)<=1e-12
            ids=np.flatnonzero(strict|tie);weight=np.ones(len(ids),np.float64)
            weight[tie[ids]]=(15-int(strict.sum()))/int(tie.sum())
            assert np.isclose(weight.sum(),15,atol=1e-10,rtol=0)
            indices.append(ids.astype(np.int32));weights.append(weight);offsets.append(offsets[-1]+len(ids))
    del rg,qg;torch.cuda.empty_cache();ip=np.asarray(offsets,np.int64);ix=np.concatenate(indices);w=np.concatenate(weights)
    witnesses=np.unique(np.linspace(0,len(q)-1,16).astype(int));error=0
    for query in witnesses:
        lease.check();oracle=q[query]@r.T;cutoff=np.partition(oracle,-15)[-15]
        strict=oracle>cutoff+1e-12;tie=abs(oracle-cutoff)<=1e-12;expected=np.flatnonzero(strict|tie)
        lo,hi=ip[query:query+2];np.testing.assert_array_equal(expected,ix[lo:hi])
        want=np.ones(len(expected));want[tie[expected]]=(15-int(strict.sum()))/int(tie.sum())
        error=max(error,float(np.max(abs(want-w[lo:hi]))));np.testing.assert_allclose(want,w[lo:hi],atol=1e-14,rtol=0)
    return ix,w,ip,{'witnesses':witnesses.tolist(),'exact_source_ID_and_weight_parity':True,'maximum_weight_difference':error,
        'main':'GPUFP64exhaustiveallreferences','oracle':'CPUFP64exhaustive','tie_tolerance':1e-12,'truth_k':15}


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);intent=read(H/'source-search-intent-v1.json');write(out/'intent.json',intent)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;records=[]
    for name in intent['panels']:
        source=H/'evaluation-panels-v1'/name
        while not (source/'complete.json').exists():
            guard()
            if (H/'evaluation-panels-v1/terminal.json').exists():assert read(H/'evaluation-panels-v1/terminal.json')['status']=='complete'
            write(out/'progress.json',{'status':'waiting_for_roles','utc':now(),'name':name});time.sleep(5)
        folder=out/name;folder.mkdir();receipt=read(source/'complete.json')
        for filename in ['query-vectors.f32.npy','reference-vectors.f32.npy']:assert sha(source/filename)==receipt['files'][filename]
        support=np.array(np.load(H/'training-panels-v1'/name/'vectors.f32.npy',mmap_mode='r')[:65536])
        ref=np.load(source/'reference-vectors.f32.npy');query=np.load(source/'query-vectors.f32.npy');tick0=time.monotonic()
        with Lease('hierarchy-transfer-heldout-source-search') as lease:
            torch.cuda.set_per_process_memory_fraction(.8)
            nn,cos,neighbor_check=support_neighbors(support,np.concatenate([ref,query]),lease,folder)
            ids,weights,indptr,truth_check=source_truth(ref,query,lease)
        for filename,array in [('nearest-support.i32.npy',nn),('support-cosine.f64.npy',cos),('truth-indices.i32.npy',ids),('truth-weights.f64.npy',weights),('truth-indptr.i64.npy',indptr)]:np.save(folder/filename,array)
        r={'status':'complete','utc':now(),'name':name,'reference_rows':len(ref),'query_rows':len(query),'training_rows':len(support),
            'role_receipt_sha256':sha(source/'complete.json'),'neighbor_qualification':neighbor_check,'truth_qualification':truth_check,
            'files':{p.name:sha(p) for p in folder.glob('*.npy')},'seconds':time.monotonic()-tick0,'map_quality_scored':False}
        write(folder/'complete.json',r);records.append(r);print({'completed':name,'seconds':r['seconds']},flush=True)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'panels':records,'map_quality_scored':False})


if __name__=='__main__':run()
