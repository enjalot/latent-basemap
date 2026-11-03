"""Frozen parent bundles and deterministic, bounded public-role projection."""
from __future__ import annotations
import os
os.environ.setdefault('NVIDIA_TF32_OVERRIDE','0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys
import time
import numpy as np
from .common import *
from .sources import Source,catalog

def parent_key(dataset,n,dimension=2,seed=42):
    return f'{dataset}-{n}-N{dimension}-s{seed}-parent'

def parent_path(dataset,n,dimension=2,seed=42):
    return ROOT/'fits'/parent_key(dataset,n,dimension,seed)/'fit_receipt.json'

def load_parent_network(dataset,path):
    from experiments.benchmark_20261019.parametric_fit import directory_sha
    b=read(catalog()[dataset]['parent_spec']['path'])
    assert directory_sha(Path(b['umap_vendor_site']))==b['umap_vendor_site_sha256']
    sys.path.insert(0,b['umap_vendor_site'])
    import torch
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    m=ParametricUMAP.load(str(path),device='cuda');m.model.eval()
    return m

def array(record):
    assert bind(record['path'])=={k:record[k] for k in ('path','sha256')}
    return np.load(record['path'],mmap_mode='r',allow_pickle=False)

def coordinates(fit,role,level=0):
    rec=fit['inference_roles'][role]
    return array(rec['coordinates'] if 'coordinates' in rec else rec['levels'][str(level)])

def prepare_large(dataset,dimension=2):
    from basemap.run_controller import require_active_lease
    require_active_lease();t=time.monotonic()
    import torch
    from .tiles import grid_from_training
    dimension=int(dimension);assert dimension in (2,3)
    source=Source(dataset);c=source.record
    if dimension==3:
        assert dataset=='openalex-denseon'
        registered=read(ROOT/'registrations/voxel-parent-v1.json')
        c={**c,'parent_fit':registered['parent_fit'],'parent_review':registered['parent_review']}
        assert bind(c['parent_fit']['path'])==c['parent_fit']
        assert bind(c['parent_review']['path'])==c['parent_review']
        assert read(c['parent_review']['path'])['status']=='passed'
    old=read(c['parent_fit']['path'])
    assert old['status']=='complete' and old['binding']['dimension']==dimension
    assert sha(old['model_path'])==old['model_sha256']
    model=load_parent_network(dataset,old['model_path'])
    out=parent_path(dataset,2000000,dimension).parent;assert not out.exists();out.mkdir()
    roles={}
    for role,alias in [('train_2m','train'),('dev_queries','dev_queries'),('ref_heldout','ref_heldout')]:
        rec=old['inference_roles'][alias]
        ids=source.arrays(role)[1];assert sha(rec['ids_path'])==rec['ids_sha256']
        np.testing.assert_array_equal(np.load(rec['ids_path']),ids)
        coords=array(rec['coordinates']);assert coords.shape==(len(ids),dimension)
        roles[role]=dict(coordinates=bind(rec['coordinates']['path']),rows=len(ids),stable_ids_prefix_of=bind(source.arrays(role)[3]))
    role='proj_8m';rows,ids,*_=source.arrays(role);order=np.argsort(rows,kind='stable')
    cp=out/'proj_8m.coords.npy';coords=np.lib.format.open_memmap(cp,mode='w+',dtype='<f4',shape=(len(rows),dimension))
    with torch.inference_mode():
        for start in range(0,len(order),8192):
            selected=order[start:start+8192];x=source.vectors(role,selected,normalize=True)
            coords[selected]=model.model(torch.from_numpy(x).cuda()).float().cpu().numpy()
            if start%(8192*128)==0:print('projected',dataset,start,flush=True)
    coords.flush();assert np.isfinite(coords).all()
    roles[role]=dict(coordinates=bind(cp),rows=len(rows),stable_ids_prefix_of=bind(source.arrays(role)[3]))
    grid=grid_from_training(coordinates(dict(inference_roles=roles),'train_2m'))
    result=dict(status='complete',binding=dict(train_rows=2000000,dimension=dimension,seed=42,
        role_manifest=c['role_manifest'],parent_fit=c['parent_fit'],parent_review=c['parent_review']),
        model_path=old['model_path'],model_sha256=old['model_sha256'],inference_roles=roles,grid=grid,
        parent_training_reused=True,new_fit_seconds=0,elapsed_seconds=time.monotonic()-t,sealed_test_opened=False)
    write(out/'fit_receipt.json',result);source.close()
    print('large parent prepared',dataset,time.monotonic()-t,flush=True)

if __name__=='__main__':prepare_large(*sys.argv[1:])
