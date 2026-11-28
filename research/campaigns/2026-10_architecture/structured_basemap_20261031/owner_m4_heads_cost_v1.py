"""Remaining168 M4 training-only pilot updates and full teacher-panel timing.

All pilot heads/coordinates are retained. No fitted development outcome or
pilot-to-production state transfer is permitted.
"""
from pathlib import Path
import copy
import hashlib
import struct
import sys
import time
import traceback
from .durable_common import bind,checked,read,write
from .owner_m4_cost_v1 import draw,word


def cycle_rows(rows,role,count,np):
    selected=[];cycle=0
    while sum(len(v) for v in selected)<count:
        seed=int.from_bytes(hashlib.sha256(b'M4-R2-cycle-v1\0'+role.encode()+struct.pack('<QQ',2026103042,cycle)).digest()[:16],'little')
        selected.append(rows[np.random.Generator(np.random.PCG64(seed)).permutation(len(rows))]);cycle+=1
    return np.concatenate(selected)[:count]


def head_events(update,anchors,targets,weights,owners,postings,keys,np):
    n=len(owners);aa=[];bb=[];ww=[];slots=[];positive=[];counts=[]
    for slot,a in enumerate(anchors[update*32:(update+1)*32]):
        kept=np.flatnonzero((targets[a]>=0)&(owners[np.maximum(targets[a],0)]==owners[a]));counts.append(len(kept))
        for neighbor in kept:
            aa.append(a);bb.append(targets[a,neighbor]);ww.append(weights[a,neighbor]);slots.append(slot);positive.append(True)
            for negslot in range(3):
                attempt=0
                while True:
                    choice,attempt=draw(len(postings[owners[a]]),'pilot/geometry/negative',update,slot*45+int(neighbor)*3+negslot,1,attempt)
                    b=postings[owners[a]][choice];key=int(a)*n+int(b);position=np.searchsorted(keys,key)
                    if b!=a and (position==len(keys) or keys[position]!=key):break
                aa.append(a);bb.append(b);ww.append(0.);slots.append(slot);positive.append(False)
    return dict(a=np.asarray(aa,np.int64),b=np.asarray(bb,np.int64),target=np.asarray(ww,np.float32),slots=np.asarray(slots,np.int64),positive=np.asarray(positive,bool),counts=np.asarray(counts,np.int64))


def tensors(pack,features,owners,np,torch):
    keys=np.r_[pack['a'],pack['b']];unique,inverse=np.unique(keys,return_inverse=True);n=len(pack['a'])
    return dict(features=features[torch.as_tensor(unique,device='cuda:0')],owners=torch.as_tensor(owners[unique],dtype=torch.int64,device='cuda:0'),
        left=torch.as_tensor(inverse[:n],device='cuda:0'),right=torch.as_tensor(inverse[n:],device='cuda:0'),targets=torch.as_tensor(pack['target'],device='cuda:0'),
        anchor_slots=torch.as_tensor(pack['slots'],device='cuda:0'),positive_kind=torch.as_tensor(pack['positive'],device='cuda:0'),positive_counts=torch.as_tensor(pack['counts'],device='cuda:0'))


def cost(spec,out,np,torch):
    from . import m4_components_v1 as components
    from .owner_p1_training_v1 import atomic_torch_save
    from .owner_r4_assets_v1 import save_array
    from .owner_r4_profiles_v1 import unbundle
    from .architecture_profiles_v1 import point_window_rank,score_from_rank
    data=read(checked(spec['source_result']))['result'];h=read(spec['h_result'])['result'];pilot=read(checked(spec['truth_result']))['result'];roles=data['roles']
    if h['successful_updates']!=32 or pilot['queries']!=128:raise ValueError('Exact registered pilot inputs required')
    def array(b):return np.load(checked(b),allow_pickle=False)
    feature_arrays={role:array(b) for role,b in h['features'].items()};features=torch.as_tensor(feature_arrays['G'],device='cuda:0')
    owners=array(roles['G']['owners']);targets=array(data['graph']['targets_by_original_slot']);weights=array(data['graph']['weights_by_original_slot']);n=len(owners)
    a,s=np.nonzero(targets>=0);b=targets[a,s];keys=np.unique(np.r_[a*n+b,b*n+a]);postings=[np.flatnonzero(owners==owner) for owner in range(16)]
    eligible=np.flatnonzero(array(data['graph']['same_owner_degree'])>0);anchors=cycle_rows(eligible,'pilot/geometry/anchors',48*32,np)
    models=dict(W0=components.CoordinateBank('wide').to('cuda:0'),I=components.CoordinateBank('bank').to('cuda:0'));models['D']=copy.deepcopy(models['I'])
    opts={name:components.optimizer(model,'geometry') for name,model in models.items()};initials={name:{k:v.detach().cpu().clone() for k,v in model.state_dict().items()} for name,model in models.items()}
    atomic_torch_save(out/'retained/initial-heads.pt',dict(models=initials,mode='pilot'));timing={};logs={};updates=0;event_tapes={}
    for name,mode,start,count in [('W0','mean',0,24),('I','mean',0,24),('D','mean',0,24),('D','specialized',24,24)]:
        label=name+'-'+mode;model=models[name];opt=opts[name];records=[];chain=hashlib.sha256();phase=time.monotonic()
        for u in range(start,start+count):
            begun=time.monotonic();pack=head_events(u,anchors,targets,weights,owners,postings,keys,np);chain.update(pack['a'].tobytes()+pack['b'].tobytes()+pack['target'].tobytes());args=tensors(pack,features,owners,np,torch)
            for group in opt.param_groups:group['lr']=components.learning_rate(u,'geometry')
            opt.zero_grad(set_to_none=True);coordinates=model(args.pop('features'),args.pop('owners'));losses=components.anchor_losses(coordinates,**args)
            loss=components.bank_objective(losses,diversified=mode=='specialized')[0] if name!='W0' else losses.mean()
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True);opt.step();torch.cuda.synchronize();updates+=1
            records.append(dict(update=u+1,seconds=time.monotonic()-begun,loss=float(loss),gradient_norm=float(norm),positive_events=int(pack['counts'].sum())))
        timing[label]=time.monotonic()-phase;logs[label]=records;event_tapes[label]=chain.hexdigest()
        if name=='D' and mode=='mean':
            if not all(torch.equal(v,models['I'].state_dict()[k]) for k,v in model.state_dict().items()):raise ValueError('Common I/D pilot mean-loss path diverged')
            atomic_torch_save(out/'retained/common-pilot-u24.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),successful_updates=24,mode='pilot',not_the_registered8192_production_fork=True))
    if event_tapes['W0-mean']!=event_tapes['I-mean'] or event_tapes['I-mean']!=event_tapes['D-mean']:raise ValueError('Pilot geometry event tapes differ')
    # Complete128-query source labels, all65536Rs references; actual named-view
    # recall utility timing, not a hypothetical GEMM-only throughput estimate.
    positions=array(pilot['roles']['query_positions_in_S']);sf=feature_arrays['S'][positions];rf=feature_arrays['R_s'];so=array(roles['S']['owners'])[positions];ro=array(roles['R_s']['owners'])
    truth=unbundle(pilot['truth']);qi=array(pilot['roles']['query_ids']);ri=array(pilot['roles']['reference_ids']);qfam=array(pilot['roles']['query_families']);rfam=array(pilot['roles']['reference_families'])
    utility={};coordinates={};label_started=time.monotonic();score_seconds={};projection_seconds={}
    with torch.no_grad():
        for name,model in models.items():
            model.eval();maps={};t=time.monotonic()
            for label,xx,oo in [('query',sf,so),('reference',rf,ro)]:
                yy=np.empty((len(xx),model.views,3),np.float32)
                for first in range(0,len(xx),4096):yy[first:first+4096]=model(torch.as_tensor(xx[first:first+4096],device='cuda:0'),torch.as_tensor(oo[first:first+4096],dtype=torch.int64,device='cuda:0')).cpu().numpy()
                maps[label]=yy
            projection_seconds[name]=time.monotonic()-t;coordinates[name]={label:save_array(out/'retained'/f'{name}-{label}.npy',v) for label,v in maps.items()}
            values=[];t=time.monotonic()
            for view in range(model.views):
                rank=point_window_rank(maps['query'][:,view],maps['reference'][:,view],qi,ri,truth,query_families=qfam,reference_families=rfam,query_charts=so,reference_charts=ro)
                profile=score_from_rank(qi,ri,truth,rank,query_families=qfam,reference_families=rfam,query_charts=so,reference_charts=ro,budget_rounding_rule='ceil')
                values.append(profile['recall'][:,:3]@np.asarray([.5,.3,.2]))
            score_seconds[name]=time.monotonic()-t;utility[name]=np.stack(values,axis=1).astype(np.float32)
    label_seconds=time.monotonic()-label_started
    # W+ gets the complete owner-filtered positive support and all exclusions.
    teacher={};order=np.argsort(ri);eligible=[]
    for row in range(128):
        lo,hi=truth['offsets'][row:row+2];ids=truth['ids'][lo:hi];pos=order[np.searchsorted(ri[order],ids)];mass=truth['weights'][lo:hi];keep=ro[pos]==so[row]
        if keep.any():
            selected=pos[keep];w=mass[keep];sort=np.argsort(ri[selected]);selected=selected[sort];w=w[sort];cdf=np.cumsum(w,dtype=np.float64)/w.sum();cdf[-1]=1.;teacher[row]=(selected,cdf,set(pos.tolist()));eligible.append(row)
    if not eligible:raise ValueError('Pilot has no eligible W teacher anchors')
    wide=copy.deepcopy(models['W0']);wide.train();opt=components.optimizer(wide,'refinement');combined=torch.as_tensor(np.r_[sf,rf],device='cuda:0');combined_owner=np.r_[so,ro];anchor_cycle=cycle_rows(np.asarray(eligible),'pilot/W_refine/anchors',16*32,np);records=[];phase=time.monotonic()
    for update in range(16):
        begun=time.monotonic();aa=[];bb=[];ww=[];ss=[];pk=[]
        for slot,a in enumerate(anchor_cycle[update*32:(update+1)*32]):
            positive,cdf,excluded=teacher[a];posting=np.flatnonzero(ro==so[a])
            for event in range(15):
                value=(word('pilot/W_refine/positive',update,slot*15+event,1,0)>>11)/(1<<53);b=positive[np.searchsorted(cdf,value,side='right')]
                aa.append(a);bb.append(128+b);ww.append(1.);ss.append(slot);pk.append(True)
                for neg in range(3):
                    attempt=0
                    while True:
                        index,attempt=draw(len(posting),'pilot/W_refine/negative',update,slot*45+event*3+neg,1,attempt);other=posting[index]
                        if other not in excluded and ri[other]!=qi[a] and rfam[other]!=qfam[a]:break
                    aa.append(a);bb.append(128+other);ww.append(0.);ss.append(slot);pk.append(False)
        pack=dict(a=np.asarray(aa,np.int64),b=np.asarray(bb,np.int64),target=np.asarray(ww,np.float32),slots=np.asarray(ss,np.int64),positive=np.asarray(pk,bool),counts=np.full(32,15,np.int64));args=tensors(pack,combined,combined_owner,np,torch)
        for group in opt.param_groups:group['lr']=components.learning_rate(update,'refinement')
        opt.zero_grad(set_to_none=True);yy=wide(args.pop('features'),args.pop('owners'));loss=components.anchor_losses(yy,**args,refinement=True).mean();loss.backward();torch.nn.utils.clip_grad_norm_(wide.parameters(),10,error_if_nonfinite=True);opt.step();torch.cuda.synchronize();updates+=1;records.append(dict(seconds=time.monotonic()-begun,loss=float(loss)))
    timing['W+']=time.monotonic()-phase;logs['W+']=records;models['W+']=wide
    selectors=components.paired_selectors();selector_tape=cycle_rows(np.arange(128),'pilot/selector/queries',16*128,np);sf_gpu=torch.as_tensor(sf,device='cuda:0');so_gpu=torch.as_tensor(so,dtype=torch.int64,device='cuda:0')
    for name,model in selectors.items():
        model=model.to('cuda:0');opt=components.optimizer(model,'selector');count=16 if name.endswith('mlp') else 12;labels=torch.as_tensor(utility[name.split('_')[0]],device='cuda:0');phase=time.monotonic();records=[]
        for update in range(count):
            begun=time.monotonic();indices=torch.as_tensor(selector_tape[update*128:(update+1)*128],device='cuda:0')
            for group in opt.param_groups:group['lr']=components.learning_rate(update,'selector')
            opt.zero_grad(set_to_none=True);loss=components.selector_loss(model(sf_gpu[indices],so_gpu[indices]),labels[indices]);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True);opt.step();torch.cuda.synchronize();updates+=1;records.append(dict(seconds=time.monotonic()-begun,loss=float(loss)))
        timing[name]=time.monotonic()-phase;logs[name]=records;atomic_torch_save(out/'retained'/f'{name}.pt',dict(model=model.state_dict(),mode='pilot',successful_updates=count))
    with torch.no_grad():
        for name,model in models.items():
            atomic_torch_save(out/'retained'/f'{name}-model.pt',dict(model=model.state_dict(),mode='pilot'))
            if name=='W+':coordinates[name]=dict(query=save_array(out/'retained/W+-query.npy',model(sf_gpu,so_gpu).cpu().numpy()),reference=save_array(out/'retained/W+-reference.npy',np.concatenate([model(torch.as_tensor(rf[i:i+4096],device='cuda:0'),torch.as_tensor(ro[i:i+4096],dtype=torch.int64,device='cuda:0')).cpu().numpy() for i in range(0,len(rf),4096)])))
    if updates!=168:raise ValueError('Pilot update-equivalent accounting differs')
    return dict(mode='training-only-pilot',successful_update_equivalents=updates,total_with_h=200,timing=timing,records=logs,coordinates=coordinates,
        utility_labels={k:save_array(out/'retained'/f'{k}-utilities.npy',v) for k,v in utility.items()},utility_label_seconds=label_seconds,
        projection_seconds=projection_seconds,scoring_seconds=score_seconds,common_I_D_mean_model_parity=True,geometry_event_tapes=event_tapes,
        h=bind(spec['h_result']),source=spec['source_result'],truth=spec['truth_result'],scientific=spec['scientific'],peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        scientific_comparison_complete=False,scope='Exactly remaining168pilot updates. Utility labels only128training-only queries against allRs. No development outcomes or state promotion. Full horizon forecast must include all mandatory roles, scoring and serving.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=cost(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
