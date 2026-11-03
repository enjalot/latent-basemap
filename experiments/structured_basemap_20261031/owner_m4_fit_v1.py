"""Registered complete M4 h and geometry fits, with durable recovery state."""
from pathlib import Path
import copy
import hashlib
import json
import os
import signal
import sys
import time
import traceback
from .durable_common import bind,checked,read,write


def run(spec,out,np,torch):
    from . import m4_components_v1 as components
    from .owner_m4_events_v1 import h_pack,head_events,cycle_rows,tensors
    from .owner_m4_truth_v1 import Rows
    from .owner_p1_training_v1 import atomic_torch_save
    from .owner_r4_assets_v1 import save_array
    scientific=read(checked(spec['scientific']));data=read(checked(spec['source_result']))['result'];roles=data['roles'];stop=[False]
    signal.signal(signal.SIGTERM,lambda *args:stop.__setitem__(0,True))
    def array(binding):return np.load(checked(binding),allow_pickle=False)
    targets=array(data['graph']['targets_by_original_slot']);weights=array(data['graph']['weights_by_original_slot']);n=len(targets)
    left,slots=np.nonzero(targets>=0);right=targets[left,slots].astype(np.int64);weight=weights[left,slots];keys=np.unique(np.r_[left*n+right,right*n+left])
    owners=array(roles['G']['owners']);timing={};exports={};histories={};exposures={}

    def fit(name,model,opt,stage,start,horizon,pack_for,features,chart_owners,*,diversified=False,event_prefix=None):
        folder=out/'retained'/name;folder.mkdir(parents=True,exist_ok=True);records=[];chain='0'*64 if event_prefix is None else event_prefix
        executed=start;begun=time.monotonic();anchor_hits=np.zeros(n,np.int64);positive_total=negative_total=clipped=0
        graph_keys=np.sort(left*n+right);edge_hits=np.zeros(len(graph_keys),np.int64);positive_vertices=np.zeros(n,np.int64)
        owner_bundles=np.zeros(16,np.int64);effective=np.zeros((16,3),np.float64)
        tape=folder/'accepted-packs.sha256';tape_stream=tape.open('xb',buffering=0)
        def checkpoint(label,full=True):
            state=dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},stage=stage,arm=name,successful_updates=executed,required_updates=horizon,mode='production',scientific=spec['scientific'],source=spec['source_result'],event_hash_chain=chain,next_event_update=executed,numerical=components.numerical_configuration())
            if full:state['optimizer']=copy.deepcopy(opt.state_dict())
            atomic_torch_save(folder/(label+'.pt'),state)
            progress=dict(arm=name,successful_updates=executed,required_updates=horizon,elapsed_seconds=time.monotonic()-begun,pid=os.getpid(),last=records[-1] if records else None)
            write(folder/'progress.json',progress);write(out/'progress.json',progress);print(json.dumps(progress),flush=True)
        checkpoint('initial',False)
        try:
            for update in range(start,horizon):
                if stop[0]:checkpoint('latest');raise InterruptedError('Safely checkpointed M4 fit before required horizon')
                t=time.monotonic();pack=pack_for(update)
                if stage=='features':
                    a,b,w=pack;event=hashlib.sha256(a.tobytes()+b.tobytes()+w.tobytes()).digest();unique,inverse=np.unique(np.r_[a,b],return_inverse=True)
                    ids=torch.as_tensor(unique,dtype=torch.int64,device='cuda:0');ia=torch.as_tensor(inverse[:len(a)],device='cuda:0');ib=torch.as_tensor(inverse[len(a):],device='cuda:0');labels=torch.as_tensor(w,device='cuda:0')
                else:
                    event=hashlib.sha256(pack['a'].tobytes()+pack['b'].tobytes()+pack['target'].tobytes()).digest();args=tensors(pack,features,chart_owners,np,torch)
                for group in opt.param_groups:group['lr']=components.learning_rate(update,stage)
                opt.zero_grad(set_to_none=True)
                if stage=='features':
                    values=model(features[ids]);loss=components.pair_bce(values,ia,ib,labels).mean()
                else:
                    values=model(args.pop('features'),args.pop('owners'));losses=components.anchor_losses(values,**args)
                    loss,gradient_weight=components.bank_objective(losses,diversified=diversified) if model.kind=='bank' else (losses.mean(),None)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite registered M4 loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True);opt.step();torch.cuda.synchronize()
                executed=update+1;clipped+=int(float(norm)>10);chain=hashlib.sha256(bytes.fromhex(chain)+event).hexdigest();tape_stream.write(event)
                if stage=='features':
                    pa,pb=a[:512],b[:512];np.add.at(anchor_hits,pa,1);positive_total+=512;negative_total+=1536
                else:
                    pa,pb=pack['a'][pack['positive']],pack['b'][pack['positive']];np.add.at(anchor_hits,pa,1);positive_total+=int(pack['positive'].sum());negative_total+=int((~pack['positive']).sum())
                    _,first=np.unique(pack['slots'],return_index=True);bundle_owners=chart_owners[pack['a'][first]];np.add.at(owner_bundles,bundle_owners,1)
                    if gradient_weight is not None:np.add.at(effective,bundle_owners,gradient_weight.detach().double().cpu().numpy()*pack['counts'][:,None])
                np.add.at(positive_vertices,pa,1);np.add.at(positive_vertices,pb,1);np.add.at(edge_hits,np.searchsorted(graph_keys,pa*n+pb),1)
                if executed<=16 or executed%1024==0:records.append(dict(update=executed,loss=float(loss),gradient_norm=float(norm),step_seconds=time.monotonic()-t,lr=opt.param_groups[0]['lr']))
                if executed%2048==0 or executed==horizon:
                    if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):raise FloatingPointError('Nonfinite M4 saved state')
                    checkpoint('latest')
            checkpoint('model',False);exports[name]=bind(folder/'model.pt');histories[name]=records;timing[name]=time.monotonic()-begun
            exposures[name]=dict(new_updates=horizon-start,inherited_updates=start,positive_events=positive_total,negative_events=negative_total,gradient_clipped_updates=clipped,
                anchor_event_counts=save_array(folder/'anchor-counts.npy',anchor_hits),positive_vertex_counts=save_array(folder/'positive-vertex-counts.npy',positive_vertices),
                edge_event_counts=save_array(folder/'edge-counts.npy',edge_hits),edge_order='Ascending localGsource*n+localGtarget',distinct_positive_vertices=int((positive_vertices>0).sum()),distinct_positive_edges=int((edge_hits>0).sum()),
                owner_bundles=owner_bundles.tolist(),head_effective_positive_exposure=effective.tolist(),effective_scope='Per-owner sum of objective head coefficient times original positive event count; not a lower bound on coordinate gradients. Shared common exposure inherited separately.',
                event_hash_chain=chain,accepted_tape=bind(tape))
            return chain
        finally:tape_stream.close()

    if spec['fit_stage']=='features':
        source=Rows(roles['G']);resident=torch.empty((n,768),dtype=torch.float32,device='cuda:0');begin=time.monotonic()
        try:
            for first in range(0,n,4096):
                last=min(first+4096,n);resident[first:last].copy_(torch.as_tensor(source[np.arange(first,last)],device='cuda:0'))
        finally:source.close()
        torch.cuda.synchronize();timing['source_load']=time.monotonic()-begin;model=components.feature_body().to('cuda:0');opt=components.optimizer(model,'features')
        fit('h64',model,opt,'features',0,32768,lambda u:h_pack(u,left,right,weight,keys,n,np),resident,None)
        model.eval().requires_grad_(False);features={};coordinates={};parity={}
        with torch.no_grad():
            for name in ('G','S','R_s','query','reference'):
                source=Rows(roles[name]);path=out/'scratch'/f'{name}-h64.npy';output=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(source),64));begin=time.monotonic()
                def emit(x):
                    padded=torch.zeros((4096,768),dtype=torch.float32,device='cuda:0');padded[:len(x)]=torch.as_tensor(x,device='cuda:0');return model(padded)[:len(x)].cpu().numpy()
                try:
                    for first in range(0,len(source),4096):
                        last=min(first+4096,len(source));output[first:last]=emit(source[np.arange(first,last)])
                    sample=source[np.arange(16)];expected=np.array(output[:16],copy=True)
                    checks=dict(singleton=np.array_equal(np.concatenate([emit(sample[i:i+1]) for i in range(16)]),expected),reverse=np.array_equal(emit(sample[::-1].copy())[::-1],expected))
                    if not all(checks.values()):raise ValueError('Canonical h placement differs')
                    output.flush();features[name]=dict(**bind(path),shape=list(output.shape),dtype='float32',logical_bytes=output.nbytes);parity[name]=checks;coordinates[name]=save_array(out/'retained'/f'{name}-h64-first128.npy',np.array(output[:128],copy=True));timing[name+'-projection']=time.monotonic()-begin
                finally:source.close();output._mmap.close()
        return dict(fit_stage='features',successful_updates=32768,exports=exports,features=features,coordinates=coordinates,parity=parity,timing=timing,histories=histories,exposures=exposures,scientific=spec['scientific'],source=spec['source_result'],mode='production',next='Full W0/sharedbank/I/D geometry plus all teacher/refinement/selector/scoring consumers.')

    h=read(spec['h_result'])['result']
    if h['successful_updates']!=32768 or h['mode']!='production':raise ValueError('Complete production h required, never pilot')
    features=torch.as_tensor(array(h['features']['G']),device='cuda:0');postings=[np.flatnonzero(owners==i) for i in range(16)];eligible=np.flatnonzero(array(data['graph']['same_owner_degree'])>0);anchors=cycle_rows(eligible,'geometry/anchors',32768*32,np)
    event=lambda u:head_events(u,anchors,targets,weights,owners,postings,keys,np)
    wide=components.CoordinateBank('wide').to('cuda:0');opt=components.optimizer(wide,'geometry');fit('W0',wide,opt,'geometry',0,32768,event,features,owners);del wide,opt
    common=components.CoordinateBank('bank').to('cuda:0');opt=components.optimizer(common,'geometry');common_chain=fit('common',common,opt,'geometry',0,8192,event,features,owners)
    fork=dict(model=copy.deepcopy(common.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),committed_updates=8192,horizon=32768,next_event_update=8192,numerical=components.numerical_configuration(),event_hash_chain=common_chain,mode='production',scientific=spec['scientific'])
    atomic_torch_save(out/'retained/common-fork-u8192.pt',fork)
    for name in ('I','D'):
        model=components.CoordinateBank('bank').to('cuda:0');model.load_state_dict(copy.deepcopy(fork['model']));opt=components.optimizer(model,'geometry');opt.load_state_dict(copy.deepcopy(fork['optimizer']))
        fit(name,model,opt,'geometry',8192,32768,event,features,owners,diversified=name=='D',event_prefix=common_chain)
        del model,opt
    # Saved states and small original training-role coordinates suffice to
    # repair later projections/serving without repeating any registered fit.
    coordinates={}
    with torch.no_grad():
        for name in ('W0','I','D'):
            saved=torch.load(checked(exports[name]),map_location='cpu',weights_only=False);model=components.CoordinateBank('wide' if name=='W0' else 'bank').to('cuda:0');model.load_state_dict(saved['model']);model.eval()
            coordinates[name]=save_array(out/'retained'/f'{name}-G-first128.npy',model(features[:128],torch.as_tensor(owners[:128],dtype=torch.int64,device='cuda:0')).cpu().numpy());del model,saved
    return dict(fit_stage='geometry',successful_updates=dict(W0=32768,common=8192,I=32768,D=32768),physical_geometry_updates=90112,exports=exports,coordinates=coordinates,
        common_fork=bind(out/'retained/common-fork-u8192.pt'),h=bind(spec['h_result']),timing=timing,histories=histories,exposures=exposures,scientific=spec['scientific'],source=spec['source_result'],mode='production',
        next='Full S utility labels, W+4096, four selectors4096, all22base profiles plus mandatory diagnostics and independent claims review. Checkpoints alone are not a complete comparison.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=run(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
