"""Coarse coordinate regression and source mid-neighborhood ranking.

All numerical inputs and hyperparameters come from a registered task. There
is no corpus access in the request package and no fine coordinate head.
"""
from pathlib import Path
import math,time
import numpy as np
import torch
from .io import read,write,bind,load,checked
from .models import CoarseStudent

def state_cpu(model):return {k:v.detach().cpu() for k,v in model.state_dict().items()}

def prepare_pairs(root,roster,spec):
    """Training-only FP32 cosine ranks; a declared 65,536-anchor sample."""
    root=Path(root);ds=spec['dataset'];data=roster['data'][ds];out=root/'targets'/ds/'source-pairs';out.mkdir(parents=True,exist_ok=True)
    raw=load(data['source_train']);assert raw.shape==(2000000,768)
    ids=load(data['training_ids']);assert len(np.unique(ids))==len(raw)
    x=torch.as_tensor(np.array(raw,copy=True),device='cuda');x=x/torch.linalg.vector_norm(x,dim=1,keepdim=True)
    rng=np.random.Generator(np.random.PCG64(spec['seed']));anchors=rng.choice(len(x),spec['anchors'],replace=False).astype(np.int64)
    ranks=np.array(spec['positive_ranks'],np.int64);k=int(ranks.max());pos=np.empty((len(anchors),len(ranks)),np.int64);sims=np.empty(pos.shape,np.float32);neg=np.empty(len(anchors),np.int64);negative_sim=np.empty(len(anchors),np.float32);cutoff=np.empty(len(anchors),np.float32)
    tick=time.monotonic()
    for first in range(0,len(anchors),256):
        a=anchors[first:first+256];q=x[torch.as_tensor(a,device='cuda')];bestv=torch.full((len(a),k),-torch.inf,device='cuda');besti=torch.full((len(a),k),-1,device='cuda',dtype=torch.int64);bestkey=torch.full_like(besti,-1)
        for lo in range(0,len(x),65536):
            block=q@x[lo:lo+65536].T
            local=a-lo;valid=(local>=0)&(local<block.shape[1]);rows=np.flatnonzero(valid)
            if len(rows):block[torch.as_tensor(rows,device='cuda'),torch.as_tensor(local[valid],device='cuda')]=-torch.inf
            # Exact FP32 value ordering, with canonical A row as a secondary key.
            block=block+0.0  # Canonicalize signed zero before the tie key.
            bits=block.view(torch.int32).to(torch.int64)
            ordered=torch.where(bits<0,~bits,bits+2147483648)
            keys=(ordered<<21)+(len(x)-torch.arange(lo,lo+block.shape[1],device='cuda'))
            key,i=torch.topk(keys,k=min(k,block.shape[1]),dim=1,largest=True,sorted=True);v=block.gather(1,i);i=i+lo
            allv=torch.cat((bestv,v),1);alli=torch.cat((besti,i),1);allkey=torch.cat((bestkey,key),1)
            bestkey,sel=torch.topk(allkey,k=k,dim=1,largest=True,sorted=True);bestv=allv.gather(1,sel);besti=alli.gather(1,sel)
        hi=first+len(a);pos[first:hi]=besti[:,ranks-1].cpu().numpy();sims[first:hi]=bestv[:,ranks-1].cpu().numpy();cutoff[first:hi]=bestv[:,-1].cpu().numpy()
        pending=np.arange(len(a));chosen=np.empty(len(a),np.int64);chosen_sim=np.empty(len(a),np.float32)
        for attempt in range(16):
            candidates=rng.integers(0,len(x),size=(len(pending),16),dtype=np.int64)
            blocked=(candidates==a[pending,None])|np.any(candidates[:,:,None]==pos[first:hi][pending,None,:],axis=2)
            cs=(q[pending,None,:]*x[torch.as_tensor(candidates,device='cuda')]).sum(2)
            cs.masked_fill_(torch.as_tensor(blocked,device='cuda'),torch.inf)
            v,ix=cs.min(1);vals=v.cpu().numpy();idx=ix.cpu().numpy();okay=np.isfinite(vals)&(vals<cutoff[first:hi][pending])
            chosen[pending[okay]]=candidates[np.arange(len(pending))[okay],idx[okay]];chosen_sim[pending[okay]]=vals[okay];pending=pending[~okay]
            if not len(pending):break
        assert not len(pending),'No strictly more distant sampled negative'
        neg[first:hi]=chosen;negative_sim[first:hi]=chosen_sim
        write(out/'progress.json',dict(anchors=hi,total=len(anchors),seconds=time.monotonic()-tick))
    for name,value in [('anchors',anchors),('positives',pos),('negatives',neg),('positive_cosines',sims),('negative_cosines',negative_sim),('rank2000_cosines',cutoff)]:np.save(out/(name+'.npy'),value)
    torch.cuda.synchronize();write(out/'manifest.json',dict(dataset=ds,spec=spec,seconds=time.monotonic()-tick,files={p.stem:bind(p) for p in out.glob('*.npy')},scope='A-only FP32 normalized cosine search against all2M support; sampled anchor set, selected approximate source ranks, fixed distant negative chosen as minimum cosine among16 uniform candidates and required below the2000th cutoff. No query/reference labels.'))

def fit(root,roster,spec):
    root=Path(root);ds=spec['dataset'];arm=spec['arm'];data=roster['data'][ds]
    target_path=checked(spec['target_manifest_binding']) if spec.get('target_manifest_binding') else Path(spec['target_manifest'])
    assert target_path.resolve()==Path(spec['target_manifest']).resolve()
    target=read(target_path);out=root/'models'/ds/arm;out.mkdir(parents=True,exist_ok=True)
    x=torch.as_tensor(np.array(load(data['source_train']),copy=True),device='cuda');assert x.shape==(2000000,768)
    y=torch.as_tensor(np.array(load(checked(target['normalized_training'])),copy=True),device='cuda')
    config={k:spec[k] for k in ['width','dimension','mode']};router_state=torch.load(checked(data['router']),map_location='cpu',weights_only=False)['model'] if spec['mode']=='gated' else None
    if 'architecture' in spec:config['architecture']=spec['architecture']
    torch.manual_seed(spec['model_seed']);model=CoarseStudent(**config,router_state=router_state,device='cuda')
    if spec.get('start_model'):model.load_state_dict(torch.load(spec['start_model'],map_location='cpu',weights_only=False)['model'])
    torch.save(state_cpu(model),out/'initialization.pt')
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=spec['lrmax'],betas=(.9,.999),eps=1e-8,weight_decay=0)
    perm=np.random.Generator(np.random.PCG64(spec['anchor_seed'])).permutation(len(x));perm=torch.as_tensor(perm,device='cuda');batch=spec['batch'];sequence=torch.arange(batch,device='cuda')
    pair=None
    if spec['loss']=='rank':
        graph_path=root/'targets'/ds/'source-pairs/manifest.json'
        if spec.get('pair_graph_binding'):assert checked(spec['pair_graph_binding']).resolve()==graph_path.resolve()
        graph=read(graph_path)
        pair={k:torch.as_tensor(np.array(load(checked(graph['files'][k])),copy=True),device='cuda') for k in ['anchors','positives','negatives']}
        gen=torch.Generator(device='cuda').manual_seed(spec['pair_seed'])
    total=spec['updates'];warmup=spec['rank_warmup_updates'];coefficient=None;calibration=[];trace=[];acc=[];tick=time.monotonic();calibration_seconds=0.;clipped_updates=0
    parameters=[p for p in model.parameters() if p.requires_grad]
    def losses(count,calibrate=False):
        idx=perm[(sequence+count*batch)%len(x)]
        if pair is None or count<warmup:
            pred=model(x[idx]);return (pred-y[idx]).square().mean(),None
        picks=torch.randint(len(pair['anchors']),(spec['pair_batch'],),generator=gen,device='cuda');choice=torch.randint(pair['positives'].shape[1],(len(picks),),generator=gen,device='cuda')
        ai=pair['anchors'][picks];pi=pair['positives'][picks,choice];ni=pair['negatives'][picks]
        pred=model(x[torch.cat((idx,ai,pi,ni))]);coordinate=(pred[:batch]-y[idx]).square().mean();a,p,n=pred[batch:].chunk(3)
        positive=(a-p).square().sum(1)+spec['rank_epsilon'];negative=(a-n).square().sum(1)+spec['rank_epsilon']
        ranking=torch.nn.functional.softplus(torch.log(positive/negative)+math.log(spec['rank_margin_ratio'])).mean()
        return coordinate,ranking
    for count in range(total):
        if pair is not None and count==warmup:
            ct=time.monotonic();saved=gen.get_state()
            for j in range(spec['calibration_batches']):
                coordinate,ranking=losses(count+j,True)
                a=torch.autograd.grad(coordinate,parameters,retain_graph=True);b=torch.autograd.grad(ranking,parameters)
                an=float(torch.sqrt(sum(g.square().sum() for g in a)));bn=float(torch.sqrt(sum(g.square().sum() for g in b)))
                assert an>0 and bn>0 and math.isfinite(an/bn);calibration.append(dict(coordinate_norm=an,ranking_norm=bn,ratio=an/bn))
            gen.set_state(saved);raw=float(np.median([z['ratio'] for z in calibration]));coefficient=float(np.clip(raw,*spec['coefficient_bounds']));torch.cuda.synchronize();calibration_seconds=time.monotonic()-ct
            for z in calibration:z['weighted_ratio']=coefficient*z['ranking_norm']/z['coordinate_norm']
            write(out/'calibration.json',dict(raw_median=raw,coefficient=coefficient,clipped=coefficient!=raw,records=calibration,seconds=calibration_seconds,scope='A-only post-warmup gradient norms; no query outcomes. Gradient calls do not update model or advance pair RNG.'))
        lr=spec['lrmin']+(spec['lrmax']-spec['lrmin'])*.5*(1+math.cos(math.pi*count/(total-1)))
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True);coordinate,ranking=losses(count)
        ramp=min(1.,max(0.,(count-warmup+1)/spec['rank_ramp_updates']))
        loss=coordinate+(coefficient*ramp*ranking if ranking is not None else 0.)
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(parameters,5.,error_if_nonfinite=True);clipped_updates+=int(norm>5.);opt.step()
        acc.append((float(coordinate),float(ranking) if ranking is not None else 0.,float(norm)))
        if (count+1)%1024==0 or count+1==total:
            mean=np.mean(acc,axis=0);acc=[];row=dict(updates=count+1,coordinate_loss=float(mean[0]),ranking_loss=float(mean[1]),preclip_norm=float(mean[2]),lr=lr,coefficient=coefficient,elapsed_seconds=time.monotonic()-tick);trace.append(row);write(out/'progress.json',row)
        if (count+1)%32768==0 or count+1==total:
            torch.save(dict(model=state_cpu(model),optimizer=opt.state_dict(),updates=count+1,pair_rng=gen.get_state() if pair is not None else None,coefficient=coefficient,spec=spec),out/'restart.tmp');(out/'restart.tmp').replace(out/'restart.pt')
    torch.cuda.synchronize();seconds=time.monotonic()-tick;state=state_cpu(model);frame=target['frame']
    final_gradient_audit=[];audit_tick=time.monotonic()
    if pair is not None:
        gen.manual_seed(spec['pair_seed'])
        for j in range(spec['calibration_batches']):
            coordinate,ranking=losses(warmup+j,True)
            cg=torch.autograd.grad(coordinate,parameters,retain_graph=True);rg=torch.autograd.grad(ranking,parameters)
            cn=float(torch.sqrt(sum(g.square().sum() for g in cg)));rn=float(torch.sqrt(sum(g.square().sum() for g in rg)))
            assert cn>0 and rn>0 and math.isfinite(cn+rn)
            final_gradient_audit.append(dict(coordinate_norm=cn,ranking_norm=rn,weighted_ratio=coefficient*rn/cn))
    torch.cuda.synchronize();audit_seconds=time.monotonic()-audit_tick
    torch.save(dict(model=state,config=config,frame=frame,updates=total,spec=spec),out/'model.pt');torch.save(dict(head=state_cpu(model.head),dimension=config['dimension'],mode=config['mode'],frame=frame),out/'heads.pt')
    torch.save(dict(model=state,config=config,frame=frame,inference_batch=256),out/'package.pt')
    write(out/'fit.json',dict(dataset=ds,arm=arm,spec=spec,config=config,updates=total,coordinate_anchor_occurrences=total*batch,coordinate_support_coverage=min(len(x),total*batch),parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in parameters),optimizer_and_checkpoint_seconds=seconds,calibration_seconds=calibration_seconds,coefficient=coefficient,calibration=calibration,final_gradient_audit=final_gradient_audit,final_gradient_audit_seconds=audit_seconds,clipped_updates=clipped_updates,trace=trace,model=bind(out/'model.pt'),heads=bind(out/'heads.pt'),package=bind(out/'package.pt'),target=bind(spec['target_manifest']),pair_graph=bind(root/'targets'/ds/'source-pairs/manifest.json') if pair is not None else None))
