"""Pinned native pair objective with independently optimized anchor coordinates."""
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY=C/'native-free-coordinate-v2';CODE=C/'native-free-coordinate-code-v2'
INTENT=C/'native-free-coordinate-intent-v1/intent.json'
PREDECESSOR=C/'matched-size-dose-recovery-v2'
SEARCH=C/'large-tsne-2m-v1/placement-search'
TRAINING=C/'training-generalization-v1'
DEPENDENCIES=[C/n for n in ['priority-code-v1','native-local-cap-code-v1',
    'native-init-tsne-code-v2','native-init-tsne-audit-code-v1',
    'native-refinement-transport-math-code-v1','affine-totalcap-3d200-code-v1']]
for p in DEPENDENCIES:sys.path.insert(0,str(p))
from common import ROOT,sha256,write_json,disk_guard
from campaign_priority import identity,alive
from totalcap import totalcap,scalar_cap
from refinement_transport import transport

GRAPH=ROOT/'training/uniform-2000000/graph'
MILESTONES=[10000,50000,100000]
METRICS=['original_B15','original_B250','original_B2000','original_continuity',
    'dense_B15','dense_B250','dense_B2000','dense_B16000','dense_continuity']
CONTROLS=['direct','incumbent','translation']
_MATH={}

def math_module(d):
    assert d in [2,3]
    if d not in _MATH:
        path=C/('affine-bounded-code-v1' if d==2 else 'affine-bounded-3d200-code-v1')/'affine_displacement.py'
        spec=importlib.util.spec_from_file_location(f'qualified_free_affine_{d}d',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);_MATH[d]=module
    return _MATH[d]

def paths(d):
    leader=C/('affine-bounded-v1' if d==2 else 'affine-totalcap-3d200-v1')
    case='ridge010-cap2' if d==2 else 'totalcap5'
    return {'direct':C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy',
        'native':TRAINING/f'native-{d}d-training.f32.npy','leader':leader,
        'incumbent_map':leader/f'maps/{case}/coordinates.f32.npy','incumbent_scores':leader/f'scores/{case}'}

def read(p):return json.loads(Path(p).read_text())
def now():return datetime.now(timezone.utc).isoformat()
def checked(p,digest):
    if sha256(Path(p))!=digest:raise ValueError('Changed free-coordinate input: '+str(p))

def guard(deadline=1792283127,rss_gib=12):
    disk_guard(ROOT,3*2**30)
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    if available<16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>rss_gib*2**30:
        raise MemoryError('Free-coordinate host limit')
    if time.time()>=min(deadline,1792283127):raise TimeoutError('Free-coordinate deadline')

def qualify(inputs=True):
    plan,ex=read(STUDY/'contract.json'),read(STUDY/'execution.json')
    checked(STUDY/'contract.json',ex['contract_sha256'])
    for folder,digest in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
        directory=Path(folder);checked(directory/'manifest.json',digest)
        for n,h in read(directory/'manifest.json').items():checked(directory/n,h)
    assert plan['family_size']==162 and plan['controls']==CONTROLS
    assert plan['optimization']['milestones']==MILESTONES and plan['dimensions']==[2,3]
    if inputs:
        for p,h in plan['input_sha256'].items():guard();checked(p,h)
    return plan

def require_decision():
    d=read(STUDY/'decision.json')
    checked(STUDY/'contract.json',d['contract_sha256']);checked(CODE/'manifest.json',d['manifest_sha256'])
    assert d['decision']=='run_fixed_native_free_coordinates' and not d['automatic_further_extension']
    for p in [STUDY/'preparation.json',STUDY/'cpu-qualification.json',INTENT]:assert str(p) in d['evidence_sha256']
    for p,h in d['evidence_sha256'].items():checked(p,h)
    return d

def predecessor_ready():
    checked(PREDECESSOR/'contract.json',read(STUDY/'contract.json')['input_sha256'][str(PREDECESSOR/'contract.json')])
    if not (PREDECESSOR/'gpu-terminal.json').exists():return False
    progress=read(PREDECESSOR/'gpu-terminal.json')
    assert progress['status']=='complete' and progress['all_children_exited']
    jobs=[j for j in progress['jobs'] if j['stage']=='fit-3d-300000']
    if not jobs:return False
    assert len(jobs)==1 and jobs[0]['returncode']==0
    return not Path('/proc',str(jobs[0]['pid'])).exists()

def window():
    w=read(STUDY/'window.json')
    checked(STUDY/'contract.json',w['contract_sha256']);checked(STUDY/'decision.json',w['decision_sha256'])
    return w

def geometry(d,checkpoint):
    native=np.asarray(np.load(paths(d)['native']),dtype=np.float64)
    final=np.asarray(np.load(checkpoint/'anchors.f32.npy'),dtype=np.float64)
    assert native.shape==final.shape==(2000000,d)
    assert np.isfinite(native).all() and np.isfinite(final).all()
    return native,final-native
