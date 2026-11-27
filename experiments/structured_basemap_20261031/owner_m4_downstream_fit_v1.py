"""Full registered M4 teacher-informed W refinement and four utility selectors."""
from pathlib import Path
import copy
import hashlib
import json
import signal
import sys
import time
import traceback
from .durable_common import bind,checked,read,write


def run(spec,out,np,torch):
    from . import m4_components_v1 as components
    from .owner_m4_events_v1 import cycle_rows,word,draw,tensors
    from .owner_r4_profiles_v1 import unbundle
    from .owner_p1_training_v1 import atomic_torch_save
    from .owner_r4_assets_v1 import save_array
    data=read(checked(spec['source_result']))['result'];roles=data['roles'];h=read(spec['h_result'])['result'];stop=[False]
    signal.signal(signal.SIGTERM,lambda *args:stop.__setitem__(0,True))
    def array(b):return np.load(checked(b),allow_pickle=False)
    if h['successful_updates']!=32768:raise ValueError('Complete frozen production h required')
    sf=array(h['features']['S']);so=array(roles['S']['owners']);fit_positions=array(roles['S']['fit_positions']);histories={};exports={};times={};exposures={}
    def train(name,model,opt,stage,step):
        folder=out/'retained'/name;folder.mkdir();records=[];begun=time.monotonic();done=0;chain='0'*64;clip=0
        def save(label,full):
            state=dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},successful_updates=done,required_updates=4096,stage=stage,arm=name,scientific=spec['scientific'],source=spec['source_result'],next_event_update=done,event_hash_chain=chain,numerical=components.numerical_configuration(),mode='production')
            if full:state['optimizer']=copy.deepcopy(opt.state_dict())
            atomic_torch_save(folder/(label+'.pt'),state)
            write(out/'progress.json',dict(arm=name,successful_updates=done,required_updates=4096,elapsed_seconds=time.monotonic()-begun,last=records[-1] if records else None))
        save('initial',False)
        with (folder/'accepted-events.sha256').open('xb',buffering=0) as tape:
            for update in range(4096):
                if stop[0]:save('latest',True);raise InterruptedError('Safely checkpointed full M4 downstream fit')
                started=time.monotonic()
                for group in opt.param_groups:group['lr']=components.learning_rate(update,stage)
                opt.zero_grad(set_to_none=True);loss,event=step(update,model)
                if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite M4 downstream loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True);opt.step();torch.cuda.synchronize()
                done=update+1;clip+=int(float(norm)>10);chain=hashlib.sha256(bytes.fromhex(chain)+event).hexdigest();tape.write(event)
                if done<=16 or done%256==0:records.append(dict(update=done,loss=float(loss),gradient_norm=float(norm),seconds=time.monotonic()-started,lr=opt.param_groups[0]['lr']))
                if done%1024==0:save('latest',True)
        save('model',False);exports[name]=bind(folder/'model.pt');histories[name]=records;times[name]=time.monotonic()-begun
        exposures[name]=dict(successful_updates=4096,clipped_updates=clip,event_hash_chain=chain,accepted_tape=bind(folder/'accepted-events.sha256'))

    if spec['fit_stage']=='wide':
        geometry=read(spec['geometry_result'])['result'];truth_result=read(spec['truth_result'])['result'];truth=unbundle(truth_result['truth'])
        if geometry['successful_updates']['W0']!=32768 or truth_result['queries']!=16384:raise ValueError('Full W0 and all S source truth required')
        qi=array(roles['S']['ids']);qf=array(roles['S']['families']);ri=array(roles['R_s']['ids']);rfam=array(roles['R_s']['families']);ro=array(roles['R_s']['owners']);rf=array(h['features']['R_s'])
        order=np.argsort(ri);teacher={};eligible=[];coverage=np.zeros(len(qi),np.float64);postings=[np.flatnonzero(ro==o) for o in range(16)]
        for row in fit_positions:
            lo,hi=truth['offsets'][row:row+2];ids=truth['ids'][lo:hi];pos=order[np.searchsorted(ri[order],ids)];mass=truth['weights'][lo:hi];keep=ro[pos]==so[row];coverage[row]=mass[keep].sum()/15
            if keep.any():
                selected=pos[keep];w=mass[keep];sort=np.argsort(ri[selected]);selected=selected[sort];w=w[sort];cdf=np.cumsum(w,dtype=np.float64)/w.sum();cdf[-1]=1.;teacher[int(row)]=(selected,cdf,set(pos.tolist()));eligible.append(row)
        if not eligible:raise ValueError('No registered W refinement anchor has eligible positive mass')
        anchors=cycle_rows(np.asarray(eligible,np.int64),'W_refine/anchors',4096*32,np)
        combined=torch.as_tensor(np.r_[sf,rf],device='cuda:0');combined_owner=np.r_[so,ro];ns=len(sf);owner_exposure=np.zeros(16,np.int64);anchor_exposure=np.zeros(ns,np.int64)
        model=components.CoordinateBank('wide').to('cuda:0');saved=torch.load(checked(geometry['exports']['W0']),map_location='cpu',weights_only=False);model.load_state_dict(saved['model']);model.train();opt=components.optimizer(model,'refinement')
        def step(update,model):
            aa=[];bb=[];ww=[];ss=[];pk=[]
            for slot,a in enumerate(anchors[update*32:(update+1)*32]):
                positive,cdf,excluded=teacher[int(a)];posting=postings[so[a]];owner_exposure[so[a]]+=1;anchor_exposure[a]+=1
                for event in range(15):
                    value=(word('W_refine/positive',update,slot*15+event,1,0)>>11)/(1<<53);b=positive[np.searchsorted(cdf,value,side='right')]
                    aa.append(a);bb.append(ns+b);ww.append(1.);ss.append(slot);pk.append(True)
                    for neg in range(3):
                        attempt=0
                        while True:
                            index,attempt=draw(len(posting),'W_refine/negative',update,slot*45+event*3+neg,1,attempt);other=posting[index]
                            if other not in excluded and ri[other]!=qi[a] and rfam[other]!=qf[a]:break
                        aa.append(a);bb.append(ns+other);ww.append(0.);ss.append(slot);pk.append(False)
            pack=dict(a=np.asarray(aa,np.int64),b=np.asarray(bb,np.int64),target=np.asarray(ww,np.float32),slots=np.asarray(ss,np.int64),positive=np.asarray(pk,bool),counts=np.full(32,15,np.int64))
            event=hashlib.sha256(pack['a'].tobytes()+pack['b'].tobytes()+pack['target'].tobytes()).digest();args=tensors(pack,combined,combined_owner,np,torch)
            coordinates=model(args.pop('features'),args.pop('owners'));return components.anchor_losses(coordinates,**args,refinement=True).mean(),event
        train('W+',model,opt,'refinement',step)
        from .owner_m4_projection_v1 import canonical_bank
        coords=save_array(out/'retained/W+-S-first128.npy',canonical_bank(model.eval(),sf[:128],so[:128],np,torch))
        return dict(fit_stage='wide',successful_updates=4096,model=exports['W+'],coordinates=coords,histories=histories,timing=times,exposures=exposures,teacher_truth=truth_result['truth'],eligible_fit_anchors=len(eligible),zero_positive_fit_anchors=int(len(fit_positions)-len(eligible)),owner_anchor_bundles=owner_exposure.tolist(),anchor_exposure=save_array(out/'retained/anchor-exposure.npy',anchor_exposure),coverage=save_array(out/'retained/fit-coverage.npy',coverage),positive_events=4096*32*15,negative_events=4096*32*45,scientific=spec['scientific'],scope='W0 weights only; new AdamW and4096 schedule; complete S-fit teacher source mass. No h, routing or geometry-bank gradient.')

    utility=read(spec['utility_result'])['result'];selectors=components.paired_selectors();cycle=cycle_rows(fit_positions,'selector/queries',4096*128,np);xx=torch.as_tensor(sf,device='cuda:0');oo=torch.as_tensor(so,dtype=torch.int64,device='cuda:0');coordinates={}
    from .owner_m4_projection_v1 import canonical_selector
    for name,model in selectors.items():
        model=model.to('cuda:0');opt=components.optimizer(model,'selector');labels=torch.as_tensor(array(utility['utility'][name.split('_')[0]]).astype(np.float32),device='cuda:0')
        def step(update,model):
            batch=cycle[update*128:(update+1)*128];indices=torch.as_tensor(batch,device='cuda:0');return components.selector_loss(model(xx[indices],oo[indices]),labels[indices]),hashlib.sha256(batch.tobytes()).digest()
        train(name,model,opt,'selector',step);coordinates[name]=save_array(out/'retained'/f'{name}-S-predicted-utilities.npy',canonical_selector(model.eval(),sf,so,np,torch))
    chains=[v['event_hash_chain'] for v in exposures.values()]
    if len(set(chains))!=1:raise ValueError('Four selector event tapes differ')
    return dict(fit_stage='selectors',successful_updates={name:4096 for name in selectors},models=exports,predicted_utilities=coordinates,histories=histories,timing=times,exposures=exposures,shared_query_tape=True,utility=bind(spec['utility_result']),scientific=spec['scientific'],scope='All four full4096-update production selectors, shared S-fit order; utility labels FP32 for loss, exact FP64 retained for fixed choice. Calibration never enters selector fitting.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=run(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
