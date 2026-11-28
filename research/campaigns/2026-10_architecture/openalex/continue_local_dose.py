"""Continue the frozen 2M checkpoint at unchanged settings to isolate training dose."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['NVIDIA_TF32_OVERRIDE']='0'
import numpy as np
import torch

from common import ROOT, GIB, disk_guard, sha256, write_json
from gpu import GpuLease
import native
from train import normalized, save_checkpoint


def run(root, dimension, name, extra=15000, stop_after=None):
    if dimension not in [2,3] or not name.replace('-','').isalnum() or extra not in [128,15000]:
        raise ValueError('Unexpected continuation configuration')
    parent=root/f'training/uniform-2000000/native-{dimension}d'
    fit=json.loads((parent/'complete.json').read_text())
    if fit['status']!='complete' or fit['successful_updates']!=15000:
        raise ValueError('Need completed2M15000 parent')
    if sha256(parent/'checkpoint.pt')!=fit['files']['checkpoint.pt']['sha256']:
        raise ValueError('Parent checkpoint changed')
    graph=root/'training/uniform-2000000/graph'
    graph_receipt=json.loads((graph/'complete.json').read_text())
    for filename in ['store_rows.u32.npy','neighbors.u32.npy']:
        if sha256(graph/filename)!=graph_receipt['files'][filename]['sha256']:
            raise ValueError('Graph changed')
    for filename in ['train.py','native.py']:
        if sha256(Path(__file__).with_name(filename))!=fit['code_sha256'][filename]:
            raise ValueError('Parent runtime changed')
    gathered=json.loads((root/'candidate-pool/complete.json').read_text())
    source_path=root/'candidate-pool/embeddings.f16.npy'
    if sha256(source_path)!=gathered['files']['embeddings.f16.npy']['sha256']:
        raise ValueError('Source vectors changed')
    out=root/'research/local-fidelity-v1/dose'/name
    out.mkdir(parents=True,exist_ok=True)
    binding={'dimension':dimension,'support_rows':2000000,'extra_updates':extra,'total_updates':15000+extra,
        'parent_checkpoint_sha256':sha256(parent/'checkpoint.pt'), 'parent_fit_sha256':sha256(parent/'complete.json'),
        'graph_sha256':sha256(graph/'complete.json'),'code_sha256':sha256(Path(__file__)),
        'native_sha256':sha256(Path(native.__file__)),'recipe':native.CONFIG,
        'optimizer':'preserve optimizer, scaler, pair generator, CPU/CUDA RNG; constant original LR',
        'scope':'fixed-data continuation; no additional support or altered loss'}
    if (out/'contract.json').exists() and json.loads((out/'contract.json').read_text())!=binding:
        raise ValueError('Changed continuation binding')
    write_json(out/'contract.json',binding)
    if (out/'complete.json').exists():
        return
    disk_guard(root,GIB)
    checkpoint_path=out/'checkpoint.pt'
    requested=False
    def stop(*args):
        nonlocal requested
        requested=True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    x=np.load(source_path,mmap_mode='r')
    ids=np.load(graph/'store_rows.u32.npy')
    started=time.monotonic()
    with GpuLease(f'openalex-local-dose-{name}',root) as lease:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(.8)
        vectors=torch.empty((2000000,768),dtype=torch.float16,device='cuda')
        for begin in range(0,len(ids),32768):
            end=min(begin+32768,len(ids))
            vectors[begin:end]=torch.from_numpy(normalized(x[ids[begin:end]])).cuda()
        neighbors=torch.from_numpy(np.array(np.load(graph/'neighbors.u32.npy',mmap_mode='r'),dtype=np.int32)).cuda()
        model=native.make_model(dimension)
        optimizer=native.optimizer_for(model)
        scaler=torch.amp.GradScaler('cuda',init_scale=1024)
        generator=torch.Generator(device='cuda')
        own=checkpoint_path.exists()
        saved=torch.load(checkpoint_path if own else parent/'checkpoint.pt',map_location='cpu',weights_only=False)
        if own and saved['binding']!=binding:
            raise ValueError('Checkpoint binding changed')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        generator.set_state(saved['generator'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        completed=saved['completed_extra'] if own else 0
        overflows=saved['overflow_retries'] if own else 0
        def save():
            torch.cuda.synchronize()
            save_checkpoint(checkpoint_path,{'binding':binding,'model':model.state_dict(),
                'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),'generator':generator.get_state(),
                'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                'completed_extra':completed,'overflow_retries':overflows})
        last=time.monotonic()
        while completed<extra:
            if requested or (stop_after is not None and completed>=stop_after):
                save()
                write_json(out/'progress.json',{'status':'checkpointed','completed_extra':completed})
                return
            stats=native.step(model,optimizer,scaler,vectors,native.sample(neighbors,generator))
            completed+=1
            overflows+=stats['overflow_retries']
            if completed%1000==0:
                save()
            if time.monotonic()-last>=10:
                progress={'status':'training','completed_extra':completed,'target_extra':extra,
                          'seconds':time.monotonic()-started,'overflow_retries':overflows,**stats}
                write_json(out/'progress.json',progress); print(json.dumps(progress),flush=True)
                last=time.monotonic()
            lease.check()
        save()
        save_checkpoint(out/'model.pt',{'binding':binding,'model':{k:v.cpu() for k,v in model.state_dict().items()}})
        # Canary compares optimizer/sampler/RNG and does not project evaluation data.
        if extra==15000:
            model.eval()
            values=np.empty((255000,dimension),dtype=np.float32)
            with torch.inference_mode():
                for begin in range(0,len(values),16384):
                    end=min(begin+16384,len(values))
                    inputs=normalized(x[begin:end]).astype(np.float32)
                    values[begin:end]=model(torch.from_numpy(inputs).cuda()).cpu().numpy()
                    lease.check()
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite validation coordinates')
            np.save(out/'evaluation.f32.npy',values)
        lease.check(force=True)
    write_json(out/'complete.json',{**binding,'status':'complete','completed_extra':completed,
        'overflow_retries':overflows,'seconds':time.monotonic()-started,'peak_device_bytes':lease.peak_bytes,
        'completed_utc':datetime.now(timezone.utc).isoformat(),'final_test_queries_used':False,
        'files':{p.name:sha256(p) for p in out.iterdir() if p.suffix in ['.pt','.npy']}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--dimension',type=int,choices=[2,3],required=True)
    p.add_argument('--name',required=True)
    p.add_argument('--extra',type=int,default=15000)
    p.add_argument('--stop-after',type=int)
    a=p.parse_args()
    run(a.root,a.dimension,a.name,a.extra,a.stop_after)
