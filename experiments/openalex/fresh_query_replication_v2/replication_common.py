"""Fixed inputs and guards for prospective query replication."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, resource, shutil, time
import numpy as np

ROOT=Path('/data/openalex-denseon/20261012T073823Z')
C=ROOT/'research/fidelity-20261017'
S=C/'fresh-query-replication-v2'
CODE=C/'fresh-query-replication-code-v2'
INTENT=C/'fresh-query-replication-intent-v2/intent.json'
FIT_DEADLINE=1792281867
DEADLINE=1792282827
METRICS=['original_B15','original_B250','original_B2000','original_continuity',
         'dense_B15','dense_B250','dense_B2000','dense_B16000','dense_continuity']

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def write(p,j):
    p=Path(p);temporary=p.with_suffix(p.suffix+'.tmp')
    temporary.write_text(json.dumps(j,indent=2,allow_nan=False)+'\n');temporary.replace(p)
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def guard(fit=False):
    assert time.time()<(FIT_DEADLINE if fit else DEADLINE)
    assert shutil.disk_usage(C).free>=150*2**30
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=48*2**30
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    assert available>=16*2**30
def qualify(inputs=False):
    guard();plan=read(S/'contract.json');ex=read(S/'execution.json')
    assert sha(S/'contract.json')==ex['contract_sha256']
    for directory,h in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
        p=Path(directory);assert sha(p/'manifest.json')==h
        for fn,value in read(p/'manifest.json').items():assert sha(p/fn)==value
    if inputs:
        for p,h in plan['input_sha256'].items():guard();assert sha(p)==h,p
    return plan
def normalize(x):
    a=np.array(x,dtype=np.float32);a/=np.linalg.norm(a,axis=1,keepdims=True)
    assert np.isfinite(a).all();return a
def parent_map(d,kind):
    if kind=='native':return C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy'
    if kind=='affine':return C/f'support4m-refinement-v2/maps/{d}d/affine/coordinates.f32.npy'
    if kind=='selected':return Path(read(INTENT)['selected_maps'][str(d)]['coordinates'])
    assert d==2 and kind=='provider';return C/'density-2m-v1/maps/provider/coordinates.f32.npy'
