"""Matched additional-work common-recipe flat continuation reference."""
from __future__ import annotations
import os
os.environ.setdefault('NVIDIA_TF32_OVERRIDE','0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys
import math
import time
import numpy as np
from .common import *
from .sources import Source
from .project import parent_path,load_parent_network

def run(dataset,n,seed=42):
    from basemap.run_controller import require_active_lease
    require_active_lease();start=time.monotonic()
    import torch
    from experiments.benchmark_20261019.parametric_fit import model_state_sha
    n,seed=int(n),int(seed);assert n in (65536,262144)
    reg=read(ROOT/'registrations/residual-mechanism-v1.json');steps=reg['steps'][str(n)]
    pp=parent_path(dataset,n);parent=read(pp)
    wrapper=load_parent_network(dataset,parent['model_path']);cls=type(wrapper);del wrapper
    kwargs=dict(parent['binding']['constructor'])
    fuzzy=read(ROOT/'data'/dataset/str(n)/'fuzzy/fuzzy_receipt.json')
    kwargs.update(total_steps_estimate=steps,n_epochs=math.ceil(steps*1638/fuzzy['edge_count']))
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    support=read(ROOT/'data'/dataset/str(n)/'support.json');xp=Path(support['vectors']['path'])
    assert bind(xp)==support['vectors'];x=np.load(xp,mmap_mode='r')
    ep=Path(fuzzy['edges']['path']);assert sha(ep)==fuzzy['edges']['sha256']
    key=f'{dataset}-{n}-N2-flat-s{seed}';out=ROOT/'fits'/key;assert not out.exists();out.mkdir()
    initial=torch.load(parent['model_path'],map_location='cpu',weights_only=False)['model_state_dict']
    trainer=cls(**kwargs);begin=time.monotonic()
    trainer.fit(x,precomputed_edges_path=str(ep),random_state=seed,warm_start_state=initial,verbose=False)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-begin
    assert trainer._train_stats['positive_lr_optimizer_steps']==steps
    mp=out/'model.pt';trainer.save(str(mp));loaded=cls.load(str(mp),device='cuda');loaded.model.eval()
    assert model_state_sha(trainer.model)==model_state_sha(loaded.model)
    with torch.inference_mode():
        xx=torch.from_numpy(np.array(x[:32])).cuda();assert torch.equal(trainer.model(xx),loaded.model(xx))
    source=Source(dataset);roles={}
    for role,count in [('train_2m',n),('dev_queries',4096),('ref_heldout',262144)]:
        cp=out/f'{role}.coords.npy';coords=np.lib.format.open_memmap(cp,mode='w+',dtype='<f4',shape=(count,2))
        with torch.inference_mode():
            for begin in range(0,count,8192):
                xx=source.vectors(role,slice(begin,min(begin+8192,count)),normalize=True)
                coords[begin:begin+len(xx)]=loaded.model(torch.from_numpy(xx).cuda()).float().cpu().numpy()
        coords.flush();assert np.isfinite(coords).all()
        roles[role]=dict(coordinates=bind(cp),rows=count,stable_ids_prefix_of=bind(source.arrays(role)[3]))
    write(out/'fit_receipt.json',dict(status='complete',binding=dict(train_rows=n,dimension=2,seed=seed,
        arm='flat_continuation',parent=bind(pp),constructor=kwargs,edges=bind(ep),updates=steps,
        comparison_scope='same optimizer-update and pair counts; full common parent network and original rank-window sampler'),
        model_path=str(mp),model_sha256=sha(mp),inference_roles=roles,actual_updates=steps,
        root_frozen=False,saved_model_reload_bitwise=True,fit_seconds=fit_seconds,
        elapsed_seconds=time.monotonic()-start,completed_utc=now(),sealed_test_opened=False))
    source.close();print('flat continuation complete',dataset,n,fit_seconds)

if __name__=='__main__':run(*sys.argv[1:])
