"""Fixed two-dimensional and three-dimensional source-transfer experiment."""
import os
import sys
import time
import json
import resource
from pathlib import Path
from datetime import datetime,timezone
import numpy as np

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY=C/'source-lle-transfer-v1';CODE=C/'source-lle-transfer-code-v1'
FEASIBILITY=C/'source-lle-feasibility-v1'
DEPENDENCIES=[C/n for n in ['priority-code-v1','native-local-cap-code-v1',
    'native-init-tsne-code-v2','native-init-tsne-audit-code-v1','affine-totalcap-3d200-code-v1']]
for p in DEPENDENCIES:sys.path.insert(0,str(p))
from common import ROOT,sha256,write_json,disk_guard
from campaign_priority import identity,alive
from totalcap import totalcap,scalar_cap

METRICS=['original_B15','original_B250','original_B2000','original_continuity',
    'dense_B15','dense_B250','dense_B2000','dense_B16000','dense_continuity']
CONTROLS=['direct','translation','affine']
GRAPH=C/'large-tsne-2m-v1/graph';SEARCH=C/'large-tsne-2m-v1/placement-search'
POOL=ROOT/'candidate-pool/embeddings.f16.npy'

def paths(d):
    direct=C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy'
    if d==2:
        prior=C/'native-refinement-transport-v1';snapshot=prior/'fit/i00050'
        translation=(prior/'scores/i00050-uncapped',prior/'maps/i00050-uncapped/coordinates.f32.npy')
        affine=(C/'affine-bounded-v1/scores/ridge010-cap2',C/'affine-bounded-v1/maps/ridge010-cap2/coordinates.f32.npy')
    else:
        prior=C/'native-refinement-3d-v2';snapshot=prior/'fit/i00200'
        translation=(C/'native-refinement-3d-score-v3/scores/i00200-uncapped',C/'native-refinement-3d-score-v3/maps/i00200-uncapped/coordinates.f32.npy')
        affine=(C/'affine-totalcap-3d200-v1/scores/totalcap5',C/'affine-totalcap-3d200-v1/maps/totalcap5/coordinates.f32.npy')
    return prior,snapshot,[(C/f'native-local-cap-v1/control-{d}d',direct),translation,affine]

def read(p):return json.loads(Path(p).read_text())
def now():return datetime.now(timezone.utc).isoformat()
def checked(p,digest):
    if sha256(Path(p))!=digest:raise ValueError('Changed source-transfer input: '+str(p))

def guard(deadline=1792283127,rss_gib=48):
    disk_guard(ROOT,2**30)
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    if available<16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>rss_gib*2**30:
        raise MemoryError('Source-transfer host bound')
    if time.time()>=min(deadline,1792283127):raise TimeoutError('Source-transfer deadline')

def qualify(inputs=True):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan,ex=read(STUDY/'contract.json'),read(STUDY/'execution.json')
    checked(STUDY/'contract.json',ex['contract_sha256'])
    for folder,digest in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
        directory=Path(folder);checked(directory/'manifest.json',digest)
        for name,h in read(directory/'manifest.json').items():checked(directory/name,h)
    assert plan['family_size']==54 and plan['source_delta']==.1 and plan['controls']==CONTROLS
    if inputs:
        for p,h in plan['input_sha256'].items():guard();checked(p,h)
    return plan

def require_decision():
    d=read(STUDY/'decision.json')
    checked(STUDY/'contract.json',d['contract_sha256']);checked(CODE/'manifest.json',d['manifest_sha256'])
    assert d['decision']=='run_fixed_source_reconstruction_transfer' and not d['automatic_further_extension']
    for p in [STUDY/'preparation.json',STUDY/'math-qualification.json',FEASIBILITY/'complete.json',C/'affine-bounded-v1/result-audit.json',C/'affine-totalcap-3d200-v1/result-audit.json']:
        assert str(p) in d['evidence_sha256']
    for p,h in d['evidence_sha256'].items():checked(p,h)
    for parent in [C/'affine-bounded-v1',C/'affine-totalcap-3d200-v1']:
        assert read(parent/'terminal.json')['all_children_exited'] and not alive(read(parent/'window.json')['controller'])
    return d

def window():
    w=read(STUDY/'window.json')
    checked(STUDY/'contract.json',w['contract_sha256']);checked(STUDY/'decision.json',w['decision_sha256'])
    return w

def movements(d):
    prior,snapshot,_=paths(d)
    initial=np.load(prior/'initialization.f64.npy');final=np.load(snapshot/'anchors.f64.npy')
    assert initial.shape==final.shape==(2000000,d)
    assert np.isfinite(initial).all() and np.isfinite(final).all()
    return (final-initial)/read(prior/'contract.json')['scale']
