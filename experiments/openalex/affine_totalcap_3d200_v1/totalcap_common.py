"""Frozen inputs and resource bounds for the final five-unit cap follow-up."""
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import json
import resource
import numpy as np

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY=C/'affine-totalcap-3d200-v1'
CODE=C/'affine-totalcap-3d200-code-v1'
PARENT=C/'affine-bounded-3d200-v1'
DEPENDENCIES=[C/n for n in ['priority-code-v1','native-local-cap-code-v1',
    'native-init-tsne-code-v2','native-init-tsne-audit-code-v1']]
for p in DEPENDENCIES:
    sys.path.insert(0,str(p))
from common import ROOT, sha256, write_json, disk_guard
from campaign_priority import identity, alive

METRICS=['original_B15','original_B250','original_B2000','original_continuity',
    'dense_B15','dense_B250','dense_B2000','dense_B16000','dense_continuity']
CONTROLS=['direct','translation','best','previous50','raw200']
CASE='totalcap5'
DIRECT=C/'density-300k-v1/maps/2m-constant-3d-300000/coordinates.f32.npy'
RAW=PARENT/'maps/ridge010-cap2/coordinates.f32.npy'
CONTROL_PATHS=[
    (C/'native-local-cap-v1/control-3d',DIRECT),
    (C/'native-refinement-3d-score-v3/scores/i00200-uncapped',C/'native-refinement-3d-score-v3/maps/i00200-uncapped/coordinates.f32.npy'),
    (C/'normalization-local-cap-v1/3d-learned-cap2',C/'normalization-local-cap-v1/3d-learned-cap2/coordinates.f32.npy'),
    (C/'affine-bounded-3d-v1/scores/ridge010-cap2',C/'affine-bounded-3d-v1/maps/ridge010-cap2/coordinates.f32.npy'),
    (PARENT/'scores/ridge010-cap2',RAW)]

def read(p):
    return json.loads(Path(p).read_text())

def now():
    return datetime.now(timezone.utc).isoformat()

def checked(path,digest):
    if sha256(Path(path)) != digest:
        raise ValueError('Changed total-cap input: '+str(path))

def guard(deadline=1792283127,rss_gib=8):
    disk_guard(ROOT,2**30)
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    if available < 16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > rss_gib*2**30:
        raise MemoryError('Total-cap host limit')
    if time.time() >= min(deadline,1792283127):
        raise TimeoutError('Total-cap deadline')

def qualify(inputs=True):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan,execution=read(STUDY/'contract.json'),read(STUDY/'execution.json')
    checked(STUDY/'contract.json',execution['contract_sha256'])
    for folder,digest in {str(CODE):execution['manifest_sha256'],**plan['dependencies']}.items():
        directory=Path(folder);checked(directory/'manifest.json',digest)
        for name,expected in read(directory/'manifest.json').items():checked(directory/name,expected)
    assert plan['family_size']==45 and plan['total_cap']==5 and plan['controls']==CONTROLS
    if inputs:
        for path,digest in plan['input_sha256'].items():guard();checked(path,digest)
    return plan

def require_decision():
    d=read(STUDY/'decision.json')
    checked(STUDY/'contract.json',d['contract_sha256']);checked(CODE/'manifest.json',d['manifest_sha256'])
    assert d['decision']=='run_final_totalcap5' and not d['automatic_further_extension']
    for p in [STUDY/'preparation.json',STUDY/'math-qualification.json',PARENT/'summary.json',PARENT/'result-audit.json',PARENT/'terminal.json',PARENT/'figures-v1/visual-review.json']:
        assert str(p) in d['evidence_sha256']
    for p,h in d['evidence_sha256'].items():checked(p,h)
    assert read(PARENT/'terminal.json')['all_children_exited']
    assert not alive(read(PARENT/'window.json')['controller'])
    return d

def window():
    w=read(STUDY/'window.json')
    checked(STUDY/'contract.json',w['contract_sha256']);checked(STUDY/'decision.json',w['decision_sha256'])
    return w
