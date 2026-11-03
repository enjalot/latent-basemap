"""Frozen 262K coordinate replication; see coordinate-teacher262-v1.json.

Only support/reference size and the registered 262K update dose differ from
65K. Shared insertion keeps fixed canonical batches and identical objectives.
"""
from __future__ import annotations
import sys
import time
import numpy as np
from .common import *
from .project import parent_path,coordinates
from .sources import Source
from .teacher import setup,decode,insert

def neighbors(dataset):
    torch=setup();start=time.monotonic();source=Source(dataset)
    reg=read(ROOT/'registrations/coordinate-teacher262-v1.json');assert dataset in reg['datasets']
    xp=ROOT/'data'/dataset/'262144/support.json';support=read(xp)
    assert bind(support['vectors']['path'])==support['vectors']
    x=np.load(support['vectors']['path'],mmap_mode='r');ids=source.arrays('train_2m')[1][:262144]
    order=np.argsort(ids,kind='stable');tx=torch.from_numpy(np.array(x[order],copy=True)).cuda()
    assert not torch.isfinite(tx).logical_not().any()
    out=ROOT/'teacher-neighbors262'/dataset;assert not out.exists();out.mkdir(parents=True)
    records={}
    for role,count in [('dev_queries',4096),('ref_heldout',262144)]:
        rows,rids,*_=source.arrays(role);assert not np.isin(rids[:count],ids).any()
        chosen=np.empty((count,15),np.int32);values=np.empty((count,15),np.float32)
        for first in range(0,count,512):
            xx=source.vectors(role,slice(first,min(first+512,count)),normalize=True)
            with torch.inference_mode():
                sim=torch.from_numpy(xx).cuda()@tx.T
                sorted_sim,sorted_indices=torch.sort(sim,dim=1,descending=True,stable=True)
                selected=sorted_indices[:,:15].cpu().numpy()
                chosen[first:first+len(xx)]=order[selected]
                values[first:first+len(xx)]=sorted_sim[:,:15].cpu().numpy()
        witnesses=[]
        for row in np.linspace(0,count-1,4,dtype=int):
            q=source.vectors(role,[row],normalize=True)[0].astype(np.float64)
            sim=np.asarray(x,dtype=np.float64)@q
            threshold=values[row,-1]
            assert int((sim>threshold+2e-6).sum())<15
            np.testing.assert_allclose(sim[chosen[row]],values[row],rtol=0,atol=2e-6)
            assert len(np.unique(chosen[row]))==15
            witnesses.append(dict(row=int(row),strictly_better_beyond_2e_6=int((sim>threshold+2e-6).sum())))
        p=out/f'{role}.indices.npy';v=out/f'{role}.similarities.npy'
        np.save(p,chosen,allow_pickle=False);np.save(v,values,allow_pickle=False)
        records[role]=dict(rows=count,neighbors=bind(p),similarities=bind(v),scalar_witnesses=witnesses,
            stable_ids_prefix_of=bind(source.arrays(role)[3]))
    write(out/'complete.json',dict(status='complete',registration=bind(ROOT/'registrations/coordinate-teacher262-v1.json'),
        training_support=bind(xp),roles=records,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close();print('teacher source anchors complete',dataset,flush=True)

def fit(dataset,arm):
    torch=setup();start=time.monotonic()
    from .train import ContextSampler,kernel_loss
    from .tiles import grid_from_training,audit_coordinates
    rp=ROOT/'registrations/coordinate-teacher262-v1.json';reg=read(rp);assert arm in reg['arms']
    pp=parent_path(dataset,262144);parent=read(pp);source=Source(dataset)
    base=np.array(coordinates(parent,'train_2m'),copy=True);grid=grid_from_training(base)
    neighbor_path=ROOT/'teacher-neighbors262'/dataset/'complete.json';neighbor=read(neighbor_path);assert neighbor['status']=='complete'
    key=f'{dataset}-262144-N2-teacher_{arm}-s42';out=ROOT/'fits'/key;assert not out.exists();out.mkdir()
    ep=ROOT/'data'/dataset/'262144/fuzzy/fuzzy_edges.npz'
    with np.load(ep) as edges:sampler=ContextSampler(base,grid,edges,arm,42,'cuda')
    context_report=sampler.report
    b=torch.from_numpy(base).cuda();delta=torch.nn.Parameter(torch.zeros((2,*b.shape),device='cuda'))
    opt=torch.optim.Adam([delta],lr=.01);losses=[];fit_start=time.monotonic()
    for step in range(8192):
        level=2+step%2;src,dst,labels,weights=sampler.sample(level);endpoints=torch.cat((src,dst))
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group['lr']=.01*.5*(1+np.cos(np.pi*step/8192))
        y=decode(b[endpoints],delta[level-2,endpoints],grid,level,arm)
        loss=kernel_loss(y[:len(src)],y[len(src):],labels,weights);loss.backward()
        assert torch.isfinite(delta.grad).all();opt.step()
        if step%256==0:losses.append([step,float(loss)]);print('teacher fit',key,step,float(loss),flush=True)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-fit_start
    mp=out/'training-deltas.npy';np.save(mp,delta.detach().cpu().numpy(),allow_pickle=False)
    saved=torch.from_numpy(np.load(mp)).cuda()
    with torch.inference_mode():
        train={z:decode(b,saved[z-2],grid,z,arm).cpu().numpy() for z in (2,3)}
        for z in (2,3):np.testing.assert_array_equal(train[z],decode(b,delta[z-2],grid,z,arm).cpu().numpy())
    del delta,saved,opt,sampler,b;torch.cuda.empty_cache()
    roles={};audits={};insertion={};witness=[]
    for role,count in [('train_2m',262144),('dev_queries',4096),('ref_heldout',262144)]:
        rb=np.asarray(coordinates(parent,role)[:count]);ids=source.arrays(role)[1][:count];levels={'0':parent['inference_roles'][role]['coordinates']}
        if role!='train_2m':
            rec=neighbor['roles'][role];assert bind(rec['neighbors']['path'])==rec['neighbors']
            anchors=np.load(rec['neighbors']['path'])
        audits[role]={};insertion[role]={}
        for level in (2,3):
            t=time.monotonic();path=out/f'{role}.z{level}.npy'
            if role=='train_2m':value=train[level]
            else:
                value=np.empty((count,2),np.float32);details=[]
                for first in range(0,count,1024):
                    take=slice(first,min(first+1024,count))
                    value[take],detail=insert(rb[take],ids[take],anchors[take],base,train[level],grid,level,arm)
                    details.append(detail)
                insertion[role][str(level)]=dict(seconds=time.monotonic()-t,rows=count,
                    identity_fallback_rows=sum(d['identity_fallback_rows'] for d in details),
                    batch_loss_diagnostics=details)
                if role=='dev_queries':
                    single,_=insert(rb[:1],ids[:1],anchors[:1],base,train[level],grid,level,arm)
                    np.testing.assert_array_equal(single,value[:1])
                    witness.append(dict(level=level,record=int(ids[0]),batch_vs_single_bitwise=True))
            np.save(path,value,allow_pickle=False);reloaded=np.load(path,mmap_mode='r')
            np.testing.assert_array_equal(reloaded,value)
            audit=audit_coordinates(rb,reloaded,grid,level)
            if arm!='unconstrained':assert audit['ownership_violations']==0
            audits[role][str(level)]=audit;levels[str(level)]=bind(path)
        roles[role]=dict(rows=count,stable_ids_prefix_of=bind(source.arrays(role)[3]),levels=levels)
    binding=dict(dataset=dataset,train_rows=262144,dimension=2,arm='teacher_'+arm,seed=42,updates=8192,
        parent=bind(pp),registration=bind(rp),neighbors=bind(neighbor_path),edges=bind(ep),sampler=context_report,fit_recipe=reg['fit'],
        insertion_clarification=bind(ROOT/'registrations/coordinate-teacher-insertion-clarification-v1.json'),
        numerical_batch_correction=bind(ROOT/'registrations/coordinate-teacher-fixed-batch-v2.json'),
        source_roles_opened_for_fit=['train_2m'],parent_frozen=True)
    write(out/'fit_receipt.json',dict(status='complete',binding=binding,grid=grid,model_path=str(mp),model_sha256=sha(mp),
        inference_roles=roles,containment=audits,actual_updates=8192,fit_seconds=fit_seconds,fit_losses=losses,
        insertion=insertion,insertion_batch_independence=witness,trainable_parameters=1048576,
        teacher_only=True,shared_neural_forward=False,completed_utc=now(),elapsed_seconds=time.monotonic()-start,
        sealed_test_opened=False))
    source.close();print('teacher complete',key,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='neighbors':neighbors(*sys.argv[2:])
    elif sys.argv[1]=='fit':fit(*sys.argv[2:])
