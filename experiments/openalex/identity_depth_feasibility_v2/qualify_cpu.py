"""CPU arithmetic and trainability qualification only; no new map-quality measurements."""
from datetime import datetime,timezone
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import traceback
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from depth import deepen

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY=C/'identity-depth-feasibility-v2'
CODE=C/'identity-depth-feasibility-code-v2'
SOURCE=C/'nce-kernel-noise-cuda-code-v1'
sys.path.insert(0,str(SOURCE))
import native
from objective import nce_loss


def read(p):return json.loads(Path(p).read_text())
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    p=Path(p);q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)


def guard(started):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
    assert time.monotonic()-started<600 and time.time()<1792283067
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=4*2**30
    available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
    assert available>=16*2**30 and shutil.disk_usage(C).free>=150*2**30


def run():
    started=time.monotonic();guard(started)
    plan=read(STUDY/'contract.json')
    for folder,digest in plan['manifests_sha256'].items():
        p=Path(folder);assert sha(p/'manifest.json')==digest
        for name,value in read(p/'manifest.json').items():assert sha(p/name)==value
    for p,value in plan['input_sha256'].items():guard(started);assert sha(p)==value
    ids=np.load(C/'nce-kernel-noise-cuda-v1/preprocessing-witness-ids.u32.npy')
    features=np.array(np.load(C/'large-tsne-2m-v1/graph/anchor-vectors.f32.npy',mmap_mode='r')[ids],copy=True)
    x=torch.from_numpy(features.astype(np.float16).astype(np.float32))
    assert x.shape==(1026,768)
    records={}
    for d in [2,3]:
        guard(started)
        raw=torch.load(C/f'dose/constant-{d}d/u0300000/checkpoint.pt',map_location='cpu',weights_only=False)
        base=native.make_model(d,device='cpu').eval();base.load_state_dict(raw['model']);del raw
        deep=copy.deepcopy(base)
        before=torch.get_rng_state().clone()
        old,extra=deepen(deep)
        assert torch.equal(before,torch.get_rng_state())
        with torch.no_grad():
            y,z=[],[]
            for begin in range(0,len(x),64):
                guard(started);y.append(base(x[begin:begin+64]));z.append(deep(x[begin:begin+64]))
            y,z=torch.cat(y),torch.cat(z)
        assert torch.equal(y,z), 'FP32 CPU identity insertion changed forward outputs'
        extra_count=sum(p.numel() for p in extra)
        parameter_counts={'original':sum(p.numel() for p in base.parameters()),
                          'deepened':sum(p.numel() for p in deep.parameters()),'added':extra_count}
        assert extra_count==2048*2048+2048
        base.double();deep.double();xx=x[:96].double()
        gradients={}
        for kernel in ['native','student']:
            for ratio,m in [('low',14746/1638),('high',500.)]:
                guard(started);base.zero_grad(set_to_none=True);deep.zero_grad(set_to_none=True)
                eta_value=read(C/f'nce-kernel-noise-cuda-v1/normalizer-{d}d.json')[kernel]['log_mean_kernel']
                eta=torch.tensor(eta_value,dtype=torch.float64,requires_grad=True)
                deep_eta=eta.detach().clone().requires_grad_(True)
                by,dy=base(xx),deep(xx)
                torch.testing.assert_close(by,dy,atol=1e-12,rtol=0)
                heads=torch.arange(32);tails=torch.arange(16,48)
                def loss(z,e):return nce_loss(z[:16],z[16:32],z[32:64],z[64:96],heads,tails,2000000,e,kernel,m)
                bl,dl=loss(by,eta),loss(dy,deep_eta)
                bl.backward();dl.backward()
                assert torch.isfinite(bl) and torch.isfinite(dl)
                torch.testing.assert_close(bl,dl,atol=1e-12,rtol=0)
                maximum=0.
                for bp,dp in zip(base.parameters(),old):
                    assert bp.grad is not None and dp.grad is not None
                    torch.testing.assert_close(bp.grad,dp.grad,atol=1e-11,rtol=1e-9)
                    maximum=max(maximum,float((bp.grad-dp.grad).abs().max()))
                torch.testing.assert_close(eta.grad,deep_eta.grad,atol=1e-12,rtol=0)
                norms=[float(torch.linalg.vector_norm(p.grad)) for p in extra]
                assert all(np.isfinite(norms)) and min(norms)>0, 'Added stage has dead gradients'
                gradients[f'{kernel}-{ratio}']={'loss_difference':float(abs(bl.detach()-dl.detach())),
                    'maximum_old_parameter_gradient_difference':maximum,
                    'new_weight_and_bias_gradient_norms':norms,'normalizer_gradient_equal':True}
                del by,dy,bl,dl,eta,deep_eta
        records[str(d)]={'FP32_all1026_training_witness_outputs_bit_exact':True,
            'FP32_maximum_output_difference':float((y-z).abs().max()),'CPU_RNG_preserved':True,
            'all_original_parameter_objects_preserved_by_insertion':True,
            'parameter_counts':parameter_counts,'FP64_objective_and_gradient_checks':gradients}
        write(STUDY/f'{d}d.json',records[str(d)])
        del base,deep,old,extra,y,z,xx
        gc.collect()
    guard(started)
    write(STUDY/'complete.json',{'status':'passed','utc':now(),'contract_sha256':sha(STUDY/'contract.json'),
        'records':records,'seconds':time.monotonic()-started,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'interpretation':'Identity/ReLU insertion after existing ReLU preserves these CPU outputs and original loss gradients; added parameters have nonzero gradients. This is not a quality or CUDA/runtime qualification.',
        'CUDA_used':False,'new_training_or_quality_evaluation':False,'production_admitted':False,'final_test_queries_used':False})


if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    try:
        with threadpool_limits(limits=2):run()
    except BaseException:
        write(STUDY/'error.json',{'status':'failed','utc':now(),'traceback':traceback.format_exc(),
            'CUDA_used':False,'production_admitted':False,'final_test_queries_used':False})
        raise
