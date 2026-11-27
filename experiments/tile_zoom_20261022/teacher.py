"""Bounded free-coordinate diagnostic, with frozen-train insertion.

This is an optimization/insertion baseline, not a deployable neural model.
Unseen source vectors choose training anchors; no development labels or
development-reference truth enters either coordinate optimization.
"""
from __future__ import annotations
import os
os.environ.setdefault('NVIDIA_TF32_OVERRIDE','0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys
import time
import numpy as np
from .common import *
from .project import parent_path,coordinates
from .sources import Source

def register():
    immutable(ROOT/'registrations/coordinate-teacher-v1.json',dict(
        purpose='Prespecified bounded geometric-headroom diagnostic after negative neural screens; no architecture repair',
        datasets=['openalex-denseon','monet-dino-pca768'],training_rows=65536,dimensions=2,
        arms=['unconstrained','tile_only','ghost'],levels=[2,3],seed=42,
        parent='existing actual-support 65K common parent; immutable ownership',
        fit=dict(parameters='one independent 2D residual per training row per level, 262144 scalars',
            updates=4096,level_tasks='alternate 2,3',optimizer='Adam',learning_rate=.01,
            schedule='cosine to zero',loss='qualified UMAP kernel; same ContextSampler and pair count as neural arms',
            containment='optimize through registered bounded_residual; unconstrained diagnostic uses base+width*delta'),
        insertion=dict(reference='frozen optimized training coordinates only',source_neighbors=15,
            source_search='exhaustive FP32 cosine on actual 65K training support, stable-ID tie order',
            updates=256,optimizer='Adam',learning_rate=.05,schedule='cosine to zero',
            positive_support='all 15 source anchors for ghost/unconstrained; same-owner anchors for tile_only',
            negatives=135,ghost_global_negatives=34,local_negative_weight='(owner_count/training_rows)**.75',
            query_coupling='none; independent per-row loss and deterministic ID/step/slot negative samples',
            empty_positive_rule='identity fallback, counted explicitly',
            batching='1024 rows, summed per-row normalized losses; no global gradient clipping',
            containment='same frozen owner and bounded decoder as fit, no alignment or clipping',
            cost='report insertion separately from neural forward latency'),
        numerical_qualification='scalar source-neighbor witnesses; reload containment; independent batched/single insertion witness',
        readout='65K unseen global panel, fitted queries separate; no fresh or large-scale claim',
        maximum_GPU_job_seconds=3600,maximum_new_output_gib=.15,
        reason_for_followup='Initial and feature-reuse heads failed 65K; determine whether flexible coordinates offer headroom',
        selection_uses_development_outcomes=True,test_roles_opened=False))

def setup():
    from basemap.run_controller import require_active_lease
    require_active_lease()
    import torch
    torch.set_num_threads(4);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.85)
    return torch

def neighbors(dataset):
    torch=setup();start=time.monotonic();source=Source(dataset)
    reg=read(ROOT/'registrations/coordinate-teacher-v1.json');assert dataset in reg['datasets']
    xp=ROOT/'data'/dataset/'65536/support.json';support=read(xp)
    assert bind(support['vectors']['path'])==support['vectors']
    x=np.load(support['vectors']['path'],mmap_mode='r');ids=source.arrays('train_2m')[1][:65536]
    order=np.argsort(ids,kind='stable');tx=torch.from_numpy(np.array(x[order],copy=True)).cuda()
    assert not torch.isfinite(tx).logical_not().any()
    out=ROOT/'teacher-neighbors'/dataset;assert not out.exists();out.mkdir(parents=True)
    records={}
    for role,count in [('dev_queries',4096),('ref_heldout',65536)]:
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
    write(out/'complete.json',dict(status='complete',registration=bind(ROOT/'registrations/coordinate-teacher-v1.json'),
        training_support=bind(xp),roles=records,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close();print('teacher source anchors complete',dataset,flush=True)

def decode(base,delta,grid,level,arm):
    from .tiles import bounded_residual
    return base+delta*(grid['root_width']/2**level) if arm=='unconstrained' else bounded_residual(base,delta,grid,level)

def insert(base,ids,anchors,train_base,train_coords,grid,level,arm,steps=256):
    """Fix CUDA reduction geometry, including for a single-point request.

    Padding rows have independent parameters and do not enter real-row loss
    diagnostics. Fixed shape avoids shape-dependent floating-point kernels;
    there is still no coupling between the optimized rows.
    """
    count=len(base)
    assert 0<count<=1024
    take=np.minimum(np.arange(1024),count-1)
    value,detail=_insert_fixed(np.asarray(base)[take],np.asarray(ids)[take],
        np.asarray(anchors)[take],train_base,train_coords,grid,level,arm,steps,count)
    return value[:count],detail

def _insert_fixed(base,ids,anchors,train_base,train_coords,grid,level,arm,steps,real_count):
    import torch
    from .tiles import numpy_owner
    from .train import kernel_loss
    # All RNG inputs are record-specific. Loading a different viewport cannot
    # change a record's anchors, reference frame, gradients, or negative draws.
    owner=numpy_owner(train_base,grid,level);qo=numpy_owner(base,grid,level)
    cells,inverse=np.unique(owner,axis=0,return_inverse=True)
    order=np.argsort(inverse,kind='stable');counts=np.bincount(inverse);begins=np.r_[0,np.cumsum(counts)[:-1]]
    mapping={tuple(c):(int(b),int(n)) for c,b,n in zip(cells,begins,counts)}
    starts=np.array([mapping.get(tuple(c),(0,0))[0] for c in qo]);sizes=np.array([mapping.get(tuple(c),(0,0))[1] for c in qo])
    positive=np.ones(anchors.shape,bool) if arm!='tile_only' else np.all(owner[anchors]==qo[:,None,:],axis=2)
    active=positive.any(axis=1);b=torch.as_tensor(base,device='cuda');tc=torch.as_tensor(train_coords,device='cuda')
    aa=torch.as_tensor(anchors.astype(np.int64),device='cuda');pm=torch.as_tensor(positive,device='cuda',dtype=torch.float32)
    starts=torch.as_tensor(starts,device='cuda');sizes=torch.as_tensor(sizes,device='cuda');order=torch.as_tensor(order,device='cuda')
    qid=torch.as_tensor(np.asarray(ids,dtype=np.int64)%2147483647,device='cuda')[:,None]
    slot=torch.arange(135,device='cuda')[None,:];is_global=slot>=101 if arm!='tile_only' else torch.zeros_like(slot,dtype=torch.bool)
    is_global=is_global.expand(len(base),-1) | ((sizes[:,None]==0) & (arm!='tile_only'))
    local_weight=(sizes.float()/len(train_base)).pow(.75)[:,None]
    nw=torch.where(is_global,torch.ones_like(local_weight),local_weight).expand(-1,135)
    mask=torch.as_tensor(active,device='cuda',dtype=torch.float32)
    delta=torch.nn.Parameter(torch.zeros_like(b));opt=torch.optim.Adam([delta],lr=.05)
    losses=[]
    for step in range(steps):
        # Products are bounded well below int64 overflow.
        draw=(qid*48271+(step+1)*104729+(slot+1)*13007+(level+1)*7919+42)%2147483647
        for _ in range(3):draw=(draw*48271)%2147483647
        local=order[starts[:,None]+draw%sizes[:,None].clamp_min(1)]
        neg=torch.where(is_global,draw%len(train_base),local)
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group['lr']=.05*.5*(1+np.cos(np.pi*step/steps))
        y=decode(b,delta,grid,level,arm)
        targets=torch.cat((tc[aa],tc[neg]),dim=1)
        r2=(y[:,None,:]-targets).square().sum(-1)
        radial=torch.where(r2==0,torch.zeros_like(r2),r2.clamp_min(torch.finfo(r2.dtype).tiny).pow(.7905))
        probability=(1+1.9328*radial).reciprocal().clamp(1e-7,1-1e-7)
        weights=torch.cat((pm,nw),dim=1)
        labels=torch.cat((torch.ones_like(pm),torch.zeros_like(nw)),dim=1)
        loss=torch.nn.functional.binary_cross_entropy(probability,labels,reduction='none')
        per_row=(loss*weights).sum(1)/weights.sum(1).clamp_min(1)
        total=(per_row*mask).sum();total.backward();assert torch.isfinite(delta.grad).all();opt.step()
        if step in (0,steps-1):
            actual=per_row[:real_count][mask[:real_count].bool()]
            losses.append(float(actual.mean()) if len(actual) else 0.)
    with torch.no_grad():output=decode(b,delta,grid,level,arm).cpu().numpy()
    assert np.isfinite(output).all()
    np.testing.assert_array_equal(output[~active],base[~active])
    return output,dict(identity_fallback_rows=int((~active[:real_count]).sum()),retained_source_anchor_fraction=float(positive[:real_count].mean()),
        initial_sampled_loss=losses[0],final_sampled_loss=losses[-1])

def fit(dataset,arm):
    torch=setup();start=time.monotonic()
    from .train import ContextSampler,kernel_loss
    from .tiles import grid_from_training,audit_coordinates
    rp=ROOT/'registrations/coordinate-teacher-v1.json';reg=read(rp);assert arm in reg['arms']
    pp=parent_path(dataset,65536);parent=read(pp);source=Source(dataset)
    base=np.array(coordinates(parent,'train_2m'),copy=True);grid=grid_from_training(base)
    neighbor_path=ROOT/'teacher-neighbors'/dataset/'complete.json';neighbor=read(neighbor_path);assert neighbor['status']=='complete'
    key=f'{dataset}-65536-N2-teacher_{arm}-s42';out=ROOT/'fits'/key;assert not out.exists();out.mkdir()
    ep=ROOT/'data'/dataset/'65536/fuzzy/fuzzy_edges.npz'
    with np.load(ep) as edges:sampler=ContextSampler(base,grid,edges,arm,42,'cuda')
    context_report=sampler.report
    b=torch.from_numpy(base).cuda();delta=torch.nn.Parameter(torch.zeros((2,*b.shape),device='cuda'))
    opt=torch.optim.Adam([delta],lr=.01);losses=[];fit_start=time.monotonic()
    for step in range(4096):
        level=2+step%2;src,dst,labels,weights=sampler.sample(level);endpoints=torch.cat((src,dst))
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group['lr']=.01*.5*(1+np.cos(np.pi*step/4096))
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
    for role,count in [('train_2m',65536),('dev_queries',4096),('ref_heldout',65536)]:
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
    binding=dict(dataset=dataset,train_rows=65536,dimension=2,arm='teacher_'+arm,seed=42,updates=4096,
        parent=bind(pp),registration=bind(rp),neighbors=bind(neighbor_path),edges=bind(ep),sampler=context_report,fit_recipe=reg['fit'],
        insertion_clarification=bind(ROOT/'registrations/coordinate-teacher-insertion-clarification-v1.json'),
        numerical_batch_correction=bind(ROOT/'registrations/coordinate-teacher-fixed-batch-v2.json'),
        source_roles_opened_for_fit=['train_2m'],parent_frozen=True)
    write(out/'fit_receipt.json',dict(status='complete',binding=binding,grid=grid,model_path=str(mp),model_sha256=sha(mp),
        inference_roles=roles,containment=audits,actual_updates=4096,fit_seconds=fit_seconds,fit_losses=losses,
        insertion=insertion,insertion_batch_independence=witness,trainable_parameters=262144,
        teacher_only=True,shared_neural_forward=False,completed_utc=now(),elapsed_seconds=time.monotonic()-start,
        sealed_test_opened=False))
    source.close();print('teacher complete',key,flush=True)

def qualify():
    torch=setup()
    from .tiles import grid_from_training,numpy_owner
    rng=np.random.default_rng(20261022)
    train=rng.uniform(-2,2,(256,2)).astype(np.float32);base=rng.uniform(-2,2,(8,2)).astype(np.float32)
    base[-1]=[100.,100.];grid=grid_from_training(train);ids=np.arange(1234,1242,dtype=np.int64)
    anchors=np.argsort(((base[:,None]-train[None])**2).sum(2),axis=1)[:,:15]
    results=[]
    for arm in ('unconstrained','tile_only','ghost'):
        for level in (2,3):
            full,detail=insert(base,ids,anchors,train,train,grid,level,arm,steps=32)
            one,_=insert(base[:1],ids[:1],anchors[:1],train,train,grid,level,arm,steps=32)
            np.testing.assert_array_equal(full[:1],one)
            if arm!='unconstrained':np.testing.assert_array_equal(numpy_owner(full,grid,level),numpy_owner(base,grid,level))
            if arm=='tile_only':np.testing.assert_array_equal(full[-1],base[-1])
            results.append(dict(arm=arm,level=level,finite=True,batch_independent=True,**detail))
    write(ROOT/'reports/coordinate-teacher-qualification-v1.json',dict(status='passed',results=results,
        source=bind(Path(__file__)),completed_utc=now()))

if __name__=='__main__':
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='qualify':qualify()
    elif sys.argv[1]=='neighbors':neighbors(*sys.argv[2:])
    elif sys.argv[1]=='fit':fit(*sys.argv[2:])
    else:raise SystemExit('register|neighbors|fit')
