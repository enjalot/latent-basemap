"""Small artifact and numerical-environment helpers; no campaign paths."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import numpy as np

def now(): return datetime.now(timezone.utc).isoformat()
def read(path): return json.loads(Path(path).read_text())
def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()
def bind(path):
    path=Path(path);return dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size)
def load(item):return np.load(item['path'] if isinstance(item,dict) else item,allow_pickle=False,mmap_mode='r')
def checked(item):
    assert sha(item['path'])==item['sha256'],item['path'];return Path(item['path'])
def clean(value):
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return 'undefined' if np.isnan(value) else ('+infinity' if value>0 else '-infinity')
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    return value
def setup(gpu=False):
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1);torch.set_num_interop_threads(1);threadpool_limits(1)
    torch.manual_seed(42);np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    if gpu:
        from basemap.run_controller import require_active_lease
        require_active_lease();torch.cuda.set_per_process_memory_fraction(29*1024**3/torch.cuda.get_device_properties(0).total_memory)
    return torch
