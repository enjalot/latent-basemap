"""Fixed, prospective affine/mode blend; no fitted parameters or new neighbors."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C/'refined-mode-affine-blend-v1'
CODE = C/'refined-mode-affine-blend-code-v1'
INTENT = C/'refined-mode-affine-blend-intent-v1/intent.json'
DEPENDENCIES = [C/name for name in ['priority-code-v1','native-local-cap-code-v1',
    'native-init-tsne-audit-code-v1','native-init-tsne-code-v2','affine-totalcap-3d200-code-v1']]
for folder in DEPENDENCIES:
    sys.path.insert(0,str(folder))
from common import ROOT, sha256, write_json
from campaign_density_score import truth_arrays
from campaign_native_local_cap import BUDGETS, score
from audit_native_init_result import verify_metrics, explicit_bootstrap
from local_cap_geometry import paired_bootstrap
from totalcap import totalcap, scalar_cap

CASES = [(d,a) for d in [2,3] for a in [.05,.1,.2]]
CONTROLS = ['direct300K','support4M']
METRICS = ['original_B15','original_B250','original_B2000','original_continuity',
           'dense_B15','dense_B250','dense_B2000','dense_B16000','dense_continuity']


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def key(d,a):
    return f'{d}d-a{round(a*100):03d}'


def paths(d):
    return {'direct300K':C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy',
            'support4M':C/f'support4m-refinement-v2/maps/{d}d/affine/coordinates.f32.npy',
            'mode2M':C/f'refined-mode-v1/maps/{d}d/cap5/coordinates.f32.npy'}


def score_paths(d):
    return {'direct300K':C/f'native-local-cap-v1/control-{d}d',
            'support4M':C/f'support4m-refinement-v2/scores/{d}d/affine',
            'mode2M':C/f'refined-mode-v1/scores/{d}d/cap5'}


def guard():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert shutil.disk_usage(C).free >= 150*2**30
    available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                       if line.startswith('MemAvailable:')))*1024
    assert available>=16*2**30 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=8*2**30
    deadline=1792283067
    if (STUDY/'window.json').exists():
        deadline=min(deadline,read(STUDY/'window.json')['deadline_timestamp'])
    assert time.time()<deadline,'Fixed active or campaign deadline'


def blend(base,affine,mode,alpha):
    assert base.dtype==affine.dtype==mode.dtype==np.float32
    a=affine.astype(np.float64)
    proposal=(a+alpha*(mode.astype(np.float64)-a)).astype(np.float32)
    return totalcap(base,proposal)


def scalar_blend(base,affine,mode,alpha):
    proposal=np.array([[float(a)+alpha*(float(m)-float(a)) for a,m in zip(ar,mr)]
                      for ar,mr in zip(affine,mode)],dtype=np.float32)
    return scalar_cap(base,proposal)


def fixtures():
    checks=[]
    for d in [2,3]:
        b=np.array([[0]*d,[1]*d,[1e4]*d,[-1e4]*d],dtype=np.float32)
        a=b.copy();m=b.copy()
        a[:,0]+=np.array([0,5,4,12],dtype=np.float32)
        m[:,0]+=np.array([4,-5,-4,8],dtype=np.float32)
        for alpha in [.05,.1,.2]:
            actual,active=blend(b,a,m,alpha)
            expected=scalar_blend(b,a,m,alpha)
            np.testing.assert_array_equal(actual,expected)
            assert np.all(np.linalg.norm(actual.astype(np.float64)-b,axis=1)<=5)
            checks.append({'dimension':d,'alpha':alpha,'scalar_equal':True,'active_rows':int(active.sum())})
    return checks


def role_check():
    parents=[read(C/n/'contract.json') for n in ['support4m-refinement-v2','refined-mode-v1']]
    names=['reference_store_rows.u32.npy','query_store_rows.u32.npy','query_source_rows.u32.npy']
    for name in names:
        p=C/'density-2m-v1'/name
        assert all(j['input_sha256'][str(p)]==sha256(p) for j in parents)
    refs=np.load(C/'density-2m-v1'/names[0]);queries=np.load(C/'density-2m-v1'/names[1])
    assert refs.shape==(2000000,) and len(np.unique(refs))==2000000
    np.testing.assert_array_equal(refs[:250000],np.arange(250000))
    np.testing.assert_array_equal(queries,np.arange(250000,255000))
    assert not np.any((refs>=250000)&(refs<260000))
    for d in [2,3]:
        p=paths(d)['direct300K']
        assert all(j['input_sha256'][str(p)]==sha256(p) for j in parents)
    assert parents[1]['reference_frame']=='native + (refined - initial) / original scale, FP64'
    return {'parent_role_hashes_identical':True,'native_frame_bound_by_both_contracts':True,
            'all_reference_ids_unique_and_no_development_or_final_queries_in_references':True,
            'candidate_order':'2M references followed by the same5000 development queries'}


def macro_difference(candidate,control):
    return min(float(np.min(np.asarray(candidate[p][kind][f])-control[p][kind][f]))
               for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro']
               for f in ['field','decade','type'])


def qualify():
    guard()
    plan,ex=read(STUDY/'contract.json'),read(STUDY/'execution.json')
    assert sha256(STUDY/'contract.json')==ex['contract_sha256']
    for directory,digest in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
        folder=Path(directory)
        assert sha256(folder/'manifest.json')==digest
        for name,value in read(folder/'manifest.json').items():
            assert sha256(folder/name)==value
    for p,value in plan['input_sha256'].items():
        guard();assert sha256(p)==value,p
    assert plan['cases']==[[d,a] for d,a in CASES]
    intent=read(INTENT)
    assert plan['intent_sha256']==sha256(INTENT)
    assert intent['alphas']==[.05,.1,.2] and intent['dimensions']==[2,3]
    assert intent['family_size']==108 and intent['bootstrap_seed']==2026101836
    assert intent['bootstrap_draws']==100000
    role_check();fixtures()
    return plan
