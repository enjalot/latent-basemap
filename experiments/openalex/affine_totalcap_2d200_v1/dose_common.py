"""A separate transfer-only comparison on the completed 2D200 snapshot."""
from datetime import datetime,timezone
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY=C/'affine-totalcap-2d200-v1';CODE=C/'affine-totalcap-2d200-code-v1'
INTENT=C/'affine-totalcap-2d200-intent-v1/intent.json'
PRIOR=C/'native-refinement-transport-v1'
SEARCH=C/'large-tsne-2m-v1/placement-search'
DEPENDENCIES=[C/n for n in ['priority-code-v1','native-local-cap-code-v1',
    'native-init-tsne-code-v2','native-init-tsne-audit-code-v1',
    'native-refinement-transport-math-code-v1','affine-totalcap-3d200-code-v1']]
for p in DEPENDENCIES:sys.path.insert(0,str(p))
from common import ROOT,sha256,write_json,disk_guard
from campaign_priority import identity,alive
from totalcap import totalcap,scalar_cap
from refinement_transport import transport

TARGET={2:200}
METRICS=['original_B15','original_B250','original_B2000','original_continuity',
    'dense_B15','dense_B250','dense_B2000','dense_B16000','dense_continuity']
CONTROLS=['direct','incumbent','translation']
_MATH={}

def math_module(d):
    assert d==2
    if d not in _MATH:
        spec=importlib.util.spec_from_file_location('qualified_affine_2d',C/'affine-bounded-code-v1/affine_displacement.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);_MATH[d]=module
    return _MATH[d]

def paths(d):
    assert d==2
    return {'prior':PRIOR,'snapshot':PRIOR/'fit/i00200',
        'direct':C/'density-300k-v1/maps/2m-constant-2d-300000/coordinates.f32.npy',
        'native':C/'training-generalization-v1/native-2d-training.f32.npy',
        'leader':C/'affine-bounded-v1',
        'incumbent_map':C/'affine-bounded-v1/maps/ridge010-cap2/coordinates.f32.npy',
        'incumbent_scores':C/'affine-bounded-v1/scores/ridge010-cap2'}

def read(p):return json.loads(Path(p).read_text())
def now():return datetime.now(timezone.utc).isoformat()
def checked(p,digest):
    if sha256(Path(p))!=digest:raise ValueError('Changed 2D200 transfer input: '+str(p))

def guard(deadline=1792283127,rss_gib=8):
    disk_guard(ROOT,2**30)
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    if available<16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>rss_gib*2**30:
        raise MemoryError('2D200 transfer host limit')
    if time.time()>=min(deadline,1792283127):raise TimeoutError('2D200 transfer deadline')

def qualify(inputs=True):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan,ex=read(STUDY/'contract.json'),read(STUDY/'execution.json')
    checked(STUDY/'contract.json',ex['contract_sha256'])
    for folder,digest in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
        directory=Path(folder);checked(directory/'manifest.json',digest)
        for n,h in read(directory/'manifest.json').items():checked(directory/n,h)
    assert plan['family_size']==27 and plan['controls']==CONTROLS
    assert plan['dimension']==2 and plan['normal_updates']==200 and not plan['new_coordinate_training']
    if inputs:
        for p,h in plan['input_sha256'].items():guard();checked(p,h)
    return plan

def require_decision():
    d=read(STUDY/'decision.json')
    checked(STUDY/'contract.json',d['contract_sha256']);checked(CODE/'manifest.json',d['manifest_sha256'])
    assert d['decision']=='run_fixed_2d200_transfer_only' and not d['automatic_further_extension']
    for p in [STUDY/'preparation.json',INTENT]:assert str(p) in d['evidence_sha256']
    for p,h in d['evidence_sha256'].items():checked(p,h)
    for parent in [PRIOR,paths(2)['leader']]:
        assert read(parent/'terminal.json')['all_children_exited']
        assert not alive(read(parent/'window.json')['controller'])
    return d

def window():
    w=read(STUDY/'window.json')
    checked(STUDY/'contract.json',w['contract_sha256']);checked(STUDY/'decision.json',w['decision_sha256'])
    return w

def geometry(d,checkpoint=None):
    p=paths(d);snapshot=p['snapshot'] if checkpoint is None else checkpoint
    initial=np.load(PRIOR/'initialization.f64.npy');final=np.load(snapshot/'anchors.f64.npy')
    native=np.asarray(np.load(p['native']),dtype=np.float64)
    assert initial.shape==final.shape==native.shape==(2000000,d)
    assert all(np.isfinite(a).all() for a in [initial,final,native])
    return native,(final-initial)/read(PRIOR/'contract.json')['scale']
