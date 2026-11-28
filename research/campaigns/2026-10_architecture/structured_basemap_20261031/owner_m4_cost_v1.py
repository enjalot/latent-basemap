"""M4 training-only h32 cost slice and shared frozen-feature preparation.

This consumes32 of the registered200 total pilot optimizer-update equivalents.
Pilot weights/features are labeled and cannot be promoted into scientific fits.
"""
from pathlib import Path
import hashlib
import struct
import sys
import time
import traceback
from .durable_common import bind,checked,read,write


def word(role,update,event,endpoint,attempt):
    tag=role.encode();payload=b'M4-R2-counter-v1\0'+struct.pack('<H',len(tag))+tag+struct.pack('<5Q',2026103042,update,event,endpoint,attempt)
    return int.from_bytes(hashlib.sha256(payload).digest()[:8],'little')


def draw(n,role,update,event,endpoint,attempt=0):
    limit=(1<<64)-((1<<64)%n)
    while True:
        value=word(role,update,event,endpoint,attempt);attempt+=1
        if value<limit:return value%n,attempt


def h_pack(update,left,right,weight,keys,n,np):
    selected=np.asarray([draw(len(left),'pilot/h/positive',update,event,0)[0] for event in range(512)],np.int64)
    a=left[selected];b=right[selected];negative=np.empty((512,3),np.int64)
    for i in range(512):
        for slot in range(3):
            attempt=0
            while True:
                target,attempt=draw(n,'pilot/h/negative',update,3*i+slot,1,attempt);key=int(a[i])*n+target;pos=np.searchsorted(keys,key)
                if target!=a[i] and (pos==len(keys) or keys[pos]!=key):negative[i,slot]=target;break
    return np.r_[a,np.repeat(a,3)],np.r_[b,negative.reshape(-1)],np.r_[weight[selected],np.zeros(1536,np.float32)]


def cost(spec,out,np,torch):
    from . import m4_components_v1 as components
    from .owner_m4_truth_v1 import Rows
    from .owner_r4_assets_v1 import save_array
    from .owner_p1_training_v1 import atomic_torch_save
    science=read(checked(spec['scientific']));data=read(checked(spec['source_result']))['result'];roles=data['roles']
    targets=np.load(checked(data['graph']['targets_by_original_slot']),allow_pickle=False);weights=np.load(checked(data['graph']['weights_by_original_slot']),allow_pickle=False)
    anchor,slots=np.nonzero(targets>=0);target=targets[anchor,slots].astype(np.int64);weight=weights[anchor,slots];n=len(targets)
    keys=np.unique(np.r_[anchor*n+target,target*n+anchor]);del targets,weights
    source=Rows(roles['G']);resident=torch.empty((n,768),dtype=torch.float32,device='cuda:0');start=time.monotonic()
    try:
        for first in range(0,n,4096):
            last=min(first+4096,n);resident[first:last].copy_(torch.as_tensor(source[np.arange(first,last)],device='cuda:0'))
    finally:source.close()
    torch.cuda.synchronize();load_seconds=time.monotonic()-start
    model=components.feature_body().to('cuda:0');opt=components.optimizer(model,'features');initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    atomic_torch_save(out/'retained/h-initial.pt',dict(model=initial,mode='pilot',successful_updates=0,scientific=spec['scientific']))
    records=[];event_chain=hashlib.sha256();started=time.monotonic()
    for update in range(32):
        step=time.monotonic();t=time.monotonic();a,b,w=h_pack(update,anchor,target,weight,keys,n,np);event_seconds=time.monotonic()-t
        event_chain.update(a.tobytes()+b.tobytes()+w.tobytes());both=np.r_[a,b];unique,inverse=np.unique(both,return_inverse=True)
        ids=torch.as_tensor(unique,dtype=torch.int64,device='cuda:0');ia=torch.as_tensor(inverse[:len(a)],device='cuda:0');ib=torch.as_tensor(inverse[len(a):],device='cuda:0');labels=torch.as_tensor(w,device='cuda:0')
        for group in opt.param_groups:group['lr']=components.learning_rate(update,'features')
        opt.zero_grad(set_to_none=True);values=model(resident[ids]);loss=components.pair_bce(values,ia,ib,labels).mean()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite M4 h pilot loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True);opt.step();torch.cuda.synchronize()
        records.append(dict(update=update+1,seconds=time.monotonic()-step,event_seconds=event_seconds,loss=float(loss),gradient_norm=float(norm),unique_forward_keys=len(unique)))
    training_seconds=time.monotonic()-started
    atomic_torch_save(out/'retained/h-u32.pt',dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=opt.state_dict(),successful_updates=32,mode='pilot',scientific=spec['scientific'],event_sha256=event_chain.hexdigest()))
    model.eval().requires_grad_(False);exports={};timing={}
    with torch.no_grad():
        for name in ('G','S','R_s'):
            reader=Rows(roles[name]);path=out/'scratch'/f'{name}-h64.npy';features=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(reader),64));start=time.monotonic()
            try:
                for first in range(0,len(reader),4096):
                    last=min(first+4096,len(reader));x=torch.zeros((4096,768),dtype=torch.float32,device='cuda:0');x[:last-first]=torch.as_tensor(reader[np.arange(first,last)],device='cuda:0');features[first:last]=model(x)[:last-first].cpu().numpy()
                features.flush();torch.cuda.synchronize();timing[name]=time.monotonic()-start;exports[name]=dict(**bind(path),shape=list(features.shape),dtype='float32',logical_bytes=features.nbytes)
            finally:reader.close();features._mmap.close()
        # Retain every pilot head's explicit coordinates; h itself outputs64D.
        coordinates=save_array(out/'retained/h-G-first128.npy',model(resident[:128]).cpu().numpy())
    torch.cuda.synchronize()
    return dict(status='complete',mode='training-only-pilot',successful_updates=32,remaining_pilot_update_equivalents=168,fit_records=records,
        load_seconds=load_seconds,training_seconds=training_seconds,mean_step_seconds=sum(v['seconds'] for v in records)/32,
        projected_h32768_variable_seconds_with_1p25=sum(v['seconds'] for v in records)/32*32768*1.25,
        model=bind(out/'retained/h-u32.pt'),initial=bind(out/'retained/h-initial.pt'),coordinates=coordinates,features=exports,feature_generation_seconds=timing,
        event_chain_sha256=event_chain.hexdigest(),source=spec['source_result'],scientific=spec['scientific'],peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        scientific_comparison_complete=False,scope='Cost/finite-update evidence only, first32registered h pilot updates. No development quality, no fullfit, no promoted pilot state. Remaining W/I/D/refinement/selector pilots and complete scorer forecast still required.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=cost(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
