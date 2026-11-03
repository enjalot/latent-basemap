"""Training-only bounded teacher-displacement regression feasibility."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
ROOT = C.parent.parent
STUDY = C/'residual-teacher-preflight-v1'
CODE = C/'residual-teacher-preflight-code-v1'
GRAPH = C/'large-tsne-2m-v1/graph'
N = 2000000

def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def sha256(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_json(p,o):
    p=Path(p);q=p.with_suffix('.tmp');q.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');q.replace(p)
def memory_available():
    return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
def disk_guard(root=ROOT,*unused):
    assert shutil.disk_usage(root).free>150*2**30,'disk floor'
def guard():
    disk_guard();assert memory_available()>=16*2**30,'host floor'
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=16*2**30,'RSS limit'
    deadline=read(STUDY/'window.json')['deadline_timestamp'] if (STUDY/'window.json').exists() else 1792283127
    assert time.time()<min(deadline,1792283127),'deadline'
def qualify(inputs=True):
    e=read(STUDY/'execution.json');p=read(STUDY/'contract.json')
    assert sha256(STUDY/'contract.json')==e['contract_sha256']
    assert sha256(CODE/'manifest.json')==e['manifest_sha256']
    for name,h in read(CODE/'manifest.json').items():assert sha256(CODE/name)==h,name
    if inputs:
        for name,h in p['input_sha256'].items():guard();assert sha256(name)==h,name
    return p

def teacher_paths(d):
    prior=C/('native-refinement-transport-v1' if d==2 else 'native-refinement-3d-v2')
    snapshot=prior/'fit'/('i00050' if d==2 else 'i00200')
    return {'native':C/f'training-generalization-v1/native-{d}d-training.f32.npy',
        'initial':prior/'initialization.f64.npy','refined':snapshot/'anchors.f64.npy',
        'receipt':snapshot/'complete.json','contract':prior/'contract.json'}

def teacher(d):
    paths=teacher_paths(d);native=np.load(paths['native']);initial=np.load(paths['initial']);final=np.load(paths['refined'])
    assert native.shape==initial.shape==final.shape==(N,d)
    motion=(final-initial)/read(paths['contract'])['scale']
    assert np.isfinite(motion).all()
    return native,motion
