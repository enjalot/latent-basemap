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
