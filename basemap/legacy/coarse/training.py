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
    """Training-only FP32 cosine ranks, optionally extending a frozen bank."""
    root=Path(root);ds=spec['dataset'];data=roster['data'][ds];out=root/'targets'/ds/spec.get('graph_name','source-pairs');out.mkdir(parents=True,exist_ok=True)
    raw=load(data['source_train']);assert raw.shape==(2000000,768)
    ids=load(data['training_ids']);assert len(np.unique(ids))==len(raw)
    x=torch.as_tensor(np.array(raw,copy=True),device='cuda');x=x/torch.linalg.vector_norm(x,dim=1,keepdim=True)
    rng=np.random.Generator(np.random.PCG64(spec['seed']));prefix=None;prefix_count=0
    if spec.get('prefix_graph_binding'):
        source=read(checked(spec['prefix_graph_binding']))
        assert source['spec']['positive_ranks']==spec['positive_ranks'] and spec['anchors']==len(x)
        prefix={k:np.array(load(checked(v)),copy=True) for k,v in source['files'].items()}
        prefix_count=len(prefix['anchors']);mask=np.ones(len(x),bool);mask[prefix['anchors']]=False
        anchors=np.concatenate((prefix['anchors'],rng.permutation(np.flatnonzero(mask))))
    else:anchors=rng.choice(len(x),spec['anchors'],replace=False).astype(np.int64)
    ranks=np.array(spec['positive_ranks'],np.int64);k=int(ranks.max());pos=np.empty((len(anchors),len(ranks)),np.int64);sims=np.empty(pos.shape,np.float32);neg=np.empty(len(anchors),np.int64);negative_sim=np.empty(len(anchors),np.float32);cutoff=np.empty(len(anchors),np.float32)
    if prefix is not None:
        for key,value in [('positives',pos),('positive_cosines',sims),('negatives',neg),('negative_cosines',negative_sim),('rank2000_cosines',cutoff)]:value[:prefix_count]=prefix[key]
    tick=time.monotonic()
    for first in range(prefix_count,len(anchors),256):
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
    torch.cuda.synchronize();write(out/'manifest.json',dict(dataset=ds,spec=spec,seconds=time.monotonic()-tick,anchor_count=len(anchors),frozen_prefix_count=prefix_count,files={p.stem:bind(p) for p in out.glob('*.npy')},scope='A-only FP32 normalized cosine search against all2M support; registered anchor bank, selected approximate source ranks, fixed distant negative chosen as minimum cosine among16 uniform candidates and required below the2000th cutoff. No query/reference labels.'))

def fit(root,roster,spec):
    root=Path(root);ds=spec['dataset'];arm=spec['arm'];data=roster['data'][ds]
    target_path=checked(spec['target_manifest_binding']) if spec.get('target_manifest_binding') else Path(spec['target_manifest'])
    assert target_path.resolve()==Path(spec['target_manifest']).resolve()
    target=read(target_path);out=root/'models'/ds/arm;out.mkdir(parents=True,exist_ok=True)
    x=torch.as_tensor(np.array(load(data['source_train']),copy=True),device='cuda');assert x.shape==(2000000,768)
    coordinate_anchor=None
    if spec.get('coordinate_anchor_binding') or spec.get('coordinate_anchor_manifest'):
        coordinate_anchor=checked(spec['coordinate_anchor_binding']) if spec.get('coordinate_anchor_binding') else Path(spec['coordinate_anchor_manifest'])
        anchor_record=read(coordinate_anchor)
        if spec.get('coordinate_anchor_producer'):
            producer=next(t for t in roster['cpu_tasks'] if t['id']==spec['coordinate_anchor_producer'])
            assert producer['operation']=='prepare_anchor'
            assert all(anchor_record['spec'][key]==value for key,value in producer.items())
        assert checked(anchor_record['target'])==target_path
        assert anchor_record['alignment']==spec['loss_transform_binding']
        assert anchor_record['source_model']==spec['start_model_binding']
        labels=anchor_record['normalized_training']
    else:labels=target['normalized_training']
    y=torch.as_tensor(np.array(load(checked(labels)),copy=True),device='cuda')
    config={k:spec[k] for k in ['width','dimension','mode']};router_state=torch.load(checked(data['router']),map_location='cpu',weights_only=False)['model'] if spec['mode']=='gated' else None
    if 'architecture' in spec:config['architecture']=spec['architecture']
    torch.manual_seed(spec['model_seed']);model=CoarseStudent(**config,router_state=router_state,device='cuda')
    frame=target['frame'];initialization_source=None;inherited_updates=0;loss_scale=None;loss_shift=None;loss_matrix=None;loss_transform=None
    if spec.get('start_model_binding'):
        initialization_source=checked(spec['start_model_binding'])
        inherited=torch.load(initialization_source,map_location='cpu',weights_only=False)
        assert inherited['config']==config and spec['loss_frame_policy'] in ['preserve_request_frame','fixed_source_alignment']
        model.load_state_dict(inherited['model']);frame=inherited['frame'];inherited_updates=inherited['updates']
        if spec['loss_frame_policy']=='fixed_source_alignment':
            loss_transform=checked(spec['loss_transform_binding']);alignment=read(loss_transform)
            assert checked(alignment['spec']['source_model'])==initialization_source
            assert checked(alignment['target'])==target_path and alignment['source_request_frame']==frame
            loss_matrix=torch.tensor(alignment['matrix_fp32'],device='cuda',dtype=torch.float32)
            loss_shift=torch.tensor(alignment['shift_fp32'],device='cuda',dtype=torch.float32)
        else:
            loss_scale=torch.tensor(frame['scale']/target['frame']['scale'],device='cuda',dtype=torch.float32)
            loss_shift=torch.tensor((np.asarray(frame['mean'],np.float64)-np.asarray(target['frame']['mean'],np.float64))/target['frame']['scale'],device='cuda',dtype=torch.float32)
    elif spec.get('start_model'):
        raise ValueError('Warm initialization requires a bound model and explicit loss-frame policy')
    torch.save(state_cpu(model),out/'initialization.pt')
    if initialization_source:
        torch.save(dict(model=state_cpu(model),config=config,frame=frame,inference_batch=256),out/'initial-package.pt')
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=spec['lrmax'],betas=(.9,.999),eps=1e-8,weight_decay=0)
    perm=np.random.Generator(np.random.PCG64(spec['anchor_seed'])).permutation(len(x));perm=torch.as_tensor(perm,device='cuda');batch=spec['batch'];sequence=torch.arange(batch,device='cuda')
    pair=None;calibration_pair=None;graph_path=None;calibration_graph_path=None;positive_columns=None
    if spec['loss']=='rank':
        graph_path=Path(spec.get('pair_graph_manifest',root/'targets'/ds/'source-pairs/manifest.json'))
        if spec.get('pair_graph_binding'):assert checked(spec['pair_graph_binding']).resolve()==graph_path.resolve()
        graph=read(graph_path)
        if spec.get('pair_graph_producer'):
            producer=next(t for t in roster['tasks'] if t['id']==spec['pair_graph_producer'])
            assert producer['operation']=='prepare_pairs'
            assert all(graph['spec'][key]==value for key,value in producer.items())
        pair={k:torch.as_tensor(np.array(load(checked(graph['files'][k])),copy=True),device='cuda') for k in ['anchors','positives','negatives']}
        calibration_pair=pair
        if spec.get('pair_positive_columns') is not None:
            columns=spec['pair_positive_columns']
            assert columns and len(set(columns))==len(columns)
            assert all(isinstance(v,int) and 0<=v<pair['positives'].shape[1] for v in columns)
            assert [graph['spec']['positive_ranks'][v] for v in columns]==spec['pair_positive_ranks']
            positive_columns=torch.tensor(columns,dtype=torch.int64,device='cuda')
        if spec.get('pair_calibration_graph_binding'):
            calibration_graph_path=checked(spec['pair_calibration_graph_binding']);calibration_graph=read(calibration_graph_path)
            calibration_pair={k:torch.as_tensor(np.array(load(checked(calibration_graph['files'][k])),copy=True),device='cuda') for k in ['anchors','positives','negatives']}
        gen=torch.Generator(device='cuda').manual_seed(spec['pair_seed'])
    total=spec['updates'];warmup=spec['rank_warmup_updates'];coefficient=None;calibration=[];trace=[];acc=[];tick=time.monotonic();calibration_seconds=0.;clipped_updates=0
    parameters=[p for p in model.parameters() if p.requires_grad];first_pair_event=None
    def prediction(inputs):
        value=model(inputs)
        if loss_matrix is not None:return value@loss_matrix+loss_shift
        return value if loss_scale is None else value*loss_scale+loss_shift
    def losses(count,calibrate=False):
        nonlocal first_pair_event
        idx=perm[(sequence+count*batch)%len(x)]
        if pair is None or count<warmup:
            pred=prediction(x[idx]);return (pred-y[idx]).square().mean(),None
        bank=calibration_pair if calibrate else pair
        picks=torch.randint(len(bank['anchors']),(spec['pair_batch'],),generator=gen,device='cuda');choice=torch.randint(bank['positives'].shape[1] if positive_columns is None else len(positive_columns),(len(picks),),generator=gen,device='cuda')
        if positive_columns is not None:choice=positive_columns[choice]
        ai=bank['anchors'][picks];pi=bank['positives'][picks,choice];ni=bank['negatives'][picks]
        witness_count=spec.get('pair_sampling_witness_count',0)
        if witness_count and not calibrate and first_pair_event is None:
            assert 0<witness_count<=len(picks)
            first_pair_event=dict(update=count,picks=picks[:witness_count].cpu().tolist(),columns=choice[:witness_count].cpu().tolist(),anchors=ai[:witness_count].cpu().tolist(),positives=pi[:witness_count].cpu().tolist(),negatives=ni[:witness_count].cpu().tolist())
        pred=prediction(x[torch.cat((idx,ai,pi,ni))]);coordinate=(pred[:batch]-y[idx]).square().mean();a,p,n=pred[batch:].chunk(3)
        positive=(a-p).square().sum(1)+spec['rank_epsilon'];negative=(a-n).square().sum(1)+spec['rank_epsilon']
        ranking=torch.nn.functional.softplus(torch.log(positive/negative)+math.log(spec['rank_margin_ratio'])).mean()
        return coordinate,ranking
    for count in range(total):
        if pair is not None and count==warmup:
            # Retain the coordinate-only endpoint for later matched-bank audits.
            torch.save(state_cpu(model),out/'warmup.pt')
            ct=time.monotonic();saved=gen.get_state()
            if spec.get('fixed_coefficient_binding'):
                reference=read(checked(spec['fixed_coefficient_binding']))
                coefficient=reference['coefficient']*spec.get('fixed_coefficient_multiplier',1.)
                assert math.isfinite(coefficient) and coefficient>0
                coefficient_record=dict(policy='fixed_reference',reference=spec['fixed_coefficient_binding'],reference_multiplier=spec.get('fixed_coefficient_multiplier',1.),coefficient=coefficient,records=[],scope='Fixed registered coefficient from a completed A-only calibration; no fresh gradient balancing, clamping or pair-RNG draws.')
            else:
                for j in range(spec['calibration_batches']):
                    coordinate,ranking=losses(count+j,True)
                    a=torch.autograd.grad(coordinate,parameters,retain_graph=True);b=torch.autograd.grad(ranking,parameters)
                    an=float(torch.sqrt(sum(g.square().sum() for g in a)));bn=float(torch.sqrt(sum(g.square().sum() for g in b)))
                    assert an>0 and bn>0 and math.isfinite(an/bn);calibration.append(dict(coordinate_norm=an,ranking_norm=bn,ratio=an/bn))
                raw=float(np.median([z['ratio'] for z in calibration]));base_coefficient=float(np.clip(raw,*spec['coefficient_bounds']));coefficient=base_coefficient*spec.get('rank_weight_multiplier',1.)
                for z in calibration:z['weighted_ratio']=coefficient*z['ranking_norm']/z['coordinate_norm']
                coefficient_record=dict(raw_median=raw,base_coefficient=base_coefficient,weight_multiplier=spec.get('rank_weight_multiplier',1.),coefficient=coefficient,clipped=base_coefficient!=raw,records=calibration,scope='A-only post-warmup gradient norms; no query outcomes. Gradient calls do not update model or advance pair RNG.')
            gen.set_state(saved);torch.cuda.synchronize();calibration_seconds=time.monotonic()-ct
            write(out/'calibration.json',dict(coefficient_record,seconds=calibration_seconds))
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
    torch.cuda.synchronize();seconds=time.monotonic()-tick;state=state_cpu(model)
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
    write(out/'fit.json',dict(dataset=ds,arm=arm,spec=spec,config=config,updates=total,coordinate_anchor_occurrences=total*batch,coordinate_support_coverage=min(len(x),total*batch),parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in parameters),optimizer_and_checkpoint_seconds=seconds,calibration_seconds=calibration_seconds,coefficient=coefficient,calibration=calibration,first_pair_event=first_pair_event,final_gradient_audit=final_gradient_audit,final_gradient_audit_seconds=audit_seconds,clipped_updates=clipped_updates,trace=trace,model=bind(out/'model.pt'),heads=bind(out/'heads.pt'),package=bind(out/'package.pt'),target=bind(spec['target_manifest']),coordinate_anchor=bind(coordinate_anchor) if coordinate_anchor else None,fixed_coefficient_reference=spec.get('fixed_coefficient_binding'),pair_graph=bind(graph_path) if pair is not None else None,pair_calibration_graph=bind(calibration_graph_path) if calibration_graph_path else None,pair_anchor_count=len(pair['anchors']) if pair is not None else 0,initialization_source=bind(initialization_source) if initialization_source else None,inherited_updates=inherited_updates,inherited_support=spec.get('initialization_support',0),loss_frame=target['frame'],request_frame=frame,loss_transform=bind(loss_transform) if loss_transform else None))
