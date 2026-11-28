"""Four training-only depth-expansion CUDA canaries; no map-quality admission."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time
import numpy as np

ROOT=Path('/data/openalex-denseon/20261012T073823Z')
C=ROOT/'research/fidelity-20261017'
STUDY=C/'identity-depth-cuda-v1'
CODE=C/'identity-depth-cuda-code-v1'
ORIGINAL=C/'nce-kernel-noise-cuda-v1'
GRAPH=C/'large-tsne-2m-v1/graph'
CDF=C/'affinity-sampler-prep-v2/conditional-cdf.f64.npy'
N=2000000
POS=1638
POOL=1024
DEADLINE=1792283067

def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def sha256(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_json(p,value):
    p=Path(p);q=p.with_suffix('.tmp');q.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');q.replace(p)
def memory_available():
    return int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
def disk_guard(root=ROOT,*unused):
    assert shutil.disk_usage(root).free>=150*2**30,'Disk floor'
def guard():
    disk_guard()
    assert memory_available()>=16*2**30,'Host available floor'
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=16*2**30,'Own RSS cap'
    deadline=read(STUDY/'window.json')['deadline_timestamp'] if (STUDY/'window.json').exists() else DEADLINE
    assert time.time()<min(deadline,DEADLINE),'Qualification or campaign deadline'
def cases():
    return [{'name':f'{d}d-{kernel}-high-depth','dimension':d,'kernel':kernel,'ratio':'high','m':500.}
            for d in [2,3] for kernel in ['native','student']]
def qualify(inputs=True):
    plan,execution=read(STUDY/'contract.json'),read(STUDY/'execution.json')
    assert sha256(STUDY/'contract.json')==execution['contract_sha256']
    assert sha256(CODE/'manifest.json')==execution['manifest_sha256']
    for fn,expected in read(CODE/'manifest.json').items():assert sha256(CODE/fn)==expected,fn
    if inputs:
        for p,expected in plan['input_sha256'].items():guard();assert sha256(p)==expected,p
    assert plan['cases']==cases()
    return plan
def binding(case):
    return {'case':case,'contract_sha256':sha256(STUDY/'contract.json'),
            'parent_total_updates':300000,'positive_count':POS,'noise_pool_size':POOL,
            'sampler_seed':2026101822+case['dimension'],
            'architecture':'Native parent plus2048x2048 identity/ReLU before original readout',
            'normalizer_initialization':read(ORIGINAL/f'normalizer-{case["dimension"]}d.json')[case['kernel']]['log_mean_kernel']}
