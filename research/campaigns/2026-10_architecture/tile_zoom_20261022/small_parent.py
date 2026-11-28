"""Common champion recipe fitted on the actual registered small support."""
from __future__ import annotations
import os
os.environ.setdefault('NVIDIA_TF32_OVERRIDE','0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys
import time
import numpy as np
from .common import *
from .sources import catalog,Source

def run(dataset,n,dimension,seed):
    from basemap.run_controller import require_active_lease
    require_active_lease();started=time.monotonic()
    n,dimension,seed=map(int,(n,dimension,seed))
    assert n in (65536,262144) and dimension in (2,3)
    out=ROOT/'fits'/f'{dataset}-{n}-N{dimension}-s{seed}-parent'
    assert not out.exists();out.mkdir()
    source=Source(dataset);base=read(catalog()[dataset]['parent_spec']['path'])
    from experiments.benchmark_20261019.parametric_fit import directory_sha,champion_config,model_state_sha
    assert directory_sha(Path(base['umap_vendor_site']))==base['umap_vendor_site_sha256']
    sys.path.insert(0,base['umap_vendor_site'])
    import torch
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.8)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    dp=ROOT/'data'/dataset/str(n);support=read(dp/'support.json');xp=Path(support['vectors']['path'])
    assert bind(xp)==support['vectors'];x=np.load(xp,mmap_mode='r')
    fuzzy=read(dp/'fuzzy/fuzzy_receipt.json');assert fuzzy['status']=='complete' and fuzzy['rows']==n
    edges=Path(fuzzy['edges']['path']);assert sha(edges)==fuzzy['edges']['sha256']
    recipe=champion_config(n,fuzzy['edge_count'],dimension,x.shape[1],seed=seed)
    kwargs=dict(recipe['kwargs']);kwargs.update(gpu_resident_data=True,gpu_resident_vram_budget_gb=10.)
    binding=dict(recipe=recipe,constructor=kwargs,train_rows=n,dimension=dimension,
        role_manifest=source.record['role_manifest'],support=bind(dp/'support.json'),
        fuzzy=bind(dp/'fuzzy/fuzzy_receipt.json'),edges=bind(edges),seed=seed,
        core_source=bind(REPO/'basemap/pumap/parametric_umap/core.py'),runner_source=bind(Path(__file__)))
    write(out/'fit_binding.json',binding)
    trainer=ParametricUMAP(**kwargs);fit_start=time.monotonic()
    trainer.fit(x,precomputed_edges_path=str(edges),random_state=seed,verbose=False)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-fit_start
    stats=trainer._train_stats
    assert stats['positive_lr_optimizer_steps']==recipe['horizon_updates']
    mp=out/'model.pt';trainer.save(str(mp));loaded=ParametricUMAP.load(str(mp),device='cuda')
    loaded.model.eval();assert model_state_sha(trainer.model)==model_state_sha(loaded.model)
    with torch.inference_mode():
        z=torch.from_numpy(np.array(x[:32])).cuda()
        assert torch.equal(trainer.model(z),loaded.model(z))
    roles={}
    for role,count in [('train_2m',n),('dev_queries',4096),('ref_heldout',262144)]:
        cp=out/f'{role}.coords.npy';coords=np.lib.format.open_memmap(cp,mode='w+',dtype='<f4',shape=(count,dimension))
        with torch.inference_mode():
            for start in range(0,count,8192):
                xx=source.vectors(role,slice(start,min(start+8192,count)),normalize=True)
                coords[start:start+len(xx)]=loaded.model(torch.from_numpy(xx).cuda()).float().cpu().numpy()
        coords.flush();assert np.isfinite(coords).all()
        roles[role]=dict(coordinates=bind(cp),rows=count,stable_ids_prefix_of=bind(source.arrays(role)[3]))
    result=dict(status='complete',binding=binding,model_path=str(mp),model_sha256=sha(mp),
        trained_state_sha256=model_state_sha(loaded.model),realized_updates=stats['positive_lr_optimizer_steps'],
        train_stats=stats,fit_seconds=fit_seconds,inference_roles=roles,saved_model_reload_bitwise=True,
        elapsed_seconds=time.monotonic()-started,completed_utc=now(),sealed_test_opened=False)
    write(out/'fit_receipt.json',result);source.close();print('small parent complete',dataset,n,fit_seconds,flush=True)

if __name__=='__main__':run(*sys.argv[1:])
