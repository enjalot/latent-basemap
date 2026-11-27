"""Shared contracts for one bounded continuation of both coordinate trajectories."""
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
STUDY=C/'refinement-dose-v2';CODE=C/'refinement-dose-code-v2'
INTENT=C/'refinement-dose-intent-v1/intent.json'
AFFINITY_PARENT=C/'large-tsne-2m-v1/fits/p100-2d-s0'
SEARCH=C/'large-tsne-2m-v1/placement-search'
DEPENDENCIES=[C/n for n in ['priority-code-v1','native-local-cap-code-v1',
    'native-init-tsne-code-v2','native-init-tsne-audit-code-v1','native-refinement-transport-math-code-v1',
    'compact-tsne-state-code-v2','affine-totalcap-3d200-code-v1']]
for p in DEPENDENCIES:sys.path.insert(0,str(p))
from common import ROOT,sha256,write_json,disk_guard
from campaign_priority import identity,alive
from compact_tsne_state import capture,restore,same,save
from totalcap import totalcap,scalar_cap
from refinement_transport import transport

START={2:50,3:200};TARGET={2:100,3:500}
METRICS=['original_B15','original_B250','original_B2000','original_continuity',
    'dense_B15','dense_B250','dense_B2000','dense_B16000','dense_continuity']
CONTROLS=['direct','incumbent','translation']
MATH_PATHS={2:C/'affine-bounded-code-v1/affine_displacement.py',3:C/'affine-bounded-3d200-code-v1/affine_displacement.py'}
_MATH={}

def math_module(d):
    if d not in _MATH:
        spec=importlib.util.spec_from_file_location(f'qualified_affine_{d}d',MATH_PATHS[d])
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);_MATH[d]=module
    return _MATH[d]

def paths(d):
    prior=C/('native-refinement-transport-v1' if d==2 else 'native-refinement-3d-v2')
    snapshot=prior/f'fit/i{START[d]:05d}'
    direct=C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy'
    native=C/f'training-generalization-v1/native-{d}d-training.f32.npy'
    leader=C/('affine-bounded-v1' if d==2 else 'affine-totalcap-3d200-v1')
    case='ridge010-cap2' if d==2 else 'totalcap5'
    return {'prior':prior,'snapshot':snapshot,'direct':direct,'native':native,'leader':leader,
        'incumbent_map':leader/f'maps/{case}/coordinates.f32.npy','incumbent_scores':leader/f'scores/{case}'}

def read(p):return json.loads(Path(p).read_text())
def now():return datetime.now(timezone.utc).isoformat()
def checked(p,digest):
    if sha256(Path(p))!=digest:raise ValueError('Changed coordinate-dose input: '+str(p))

def array_sha(a):
    h=hashlib.sha256();data=memoryview(np.ascontiguousarray(a)).cast('B')
    for start in range(0,len(data),8*2**20):h.update(data[start:start+8*2**20])
    return h.hexdigest()

def guard(deadline=1792283127,rss_gib=48):
    disk_guard(ROOT,3*2**30)
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    if available<16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>rss_gib*2**30:
        raise MemoryError('Coordinate-dose host limit')
    if time.time()>=min(deadline,1792283127):raise TimeoutError('Coordinate-dose deadline')

def qualify(inputs=True):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan,ex=read(STUDY/'contract.json'),read(STUDY/'execution.json')
    checked(STUDY/'contract.json',ex['contract_sha256'])
    for folder,digest in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
        directory=Path(folder);checked(directory/'manifest.json',digest)
        for n,h in read(directory/'manifest.json').items():checked(directory/n,h)
    assert plan['family_size']==54 and plan['controls']==CONTROLS
    assert plan['start_updates']=={str(k):v for k,v in START.items()} and plan['target_updates']=={str(k):v for k,v in TARGET.items()}
    if inputs:
        for p,h in plan['input_sha256'].items():guard();checked(p,h)
    return plan

def require_decision():
    d=read(STUDY/'decision.json')
    checked(STUDY/'contract.json',d['contract_sha256']);checked(CODE/'manifest.json',d['manifest_sha256'])
    assert d['decision']=='run_fixed_coordinate_dose_followup' and not d['automatic_further_extension']
    for p in [STUDY/'preparation.json',STUDY/'preparation-checks/complete.json',INTENT]:
        assert str(p) in d['evidence_sha256']
    for p,h in d['evidence_sha256'].items():checked(p,h)
    for parent in [paths(2)['leader'],paths(3)['leader'],C/'source-lle-transfer-v1']:
        assert read(parent/'terminal.json')['all_children_exited']
        assert not alive(read(parent/'window.json')['controller'])
    return d

def window():
    w=read(STUDY/'window.json')
    checked(STUDY/'contract.json',w['contract_sha256']);checked(STUDY/'decision.json',w['decision_sha256'])
    return w

def geometry(d,checkpoint=None):
    p=paths(d);snapshot=p['snapshot'] if checkpoint is None else checkpoint
    initial=np.load(p['prior']/'initialization.f64.npy');final=np.load(snapshot/'anchors.f64.npy')
    native=np.asarray(np.load(p['native']),dtype=np.float64)
    assert initial.shape==final.shape==native.shape==(2000000,d)
    return native,(final-initial)/read(p['prior']/'contract.json')['scale']
