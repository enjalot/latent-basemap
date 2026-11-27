"""Fixed-reference conditional t-SNE from the retained 4M affine map."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time
import numpy as np
from scipy import sparse
from openTSNE import TSNEEmbedding, PartialTSNEEmbedding, affinity
from openTSNE.tsne import gradient_descent, kl_divergence_bh

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
ROOT = C.parent.parent
STUDY = C/'partial-midpoint-v1'
PARENT = C/'affine-partial-tsne-v1'
PARENT_CODE = C/'affine-partial-tsne-code-v1'
PARENT_STUDIES = {2:C/'partial-dose-extension-v1',3:PARENT}
STARTS = {2:100,3:10}
TARGETS = {2:[125],3:[15]}
FIT_DEADLINE = 1792281867
CODE = C/'partial-midpoint-code-v1'
INTENT = C/'partial-midpoint-intent-v1/intent.json'
SEARCH = C/'support4m-graph-v1/placement-search'
DEPS = [C/n for n in ['priority-code-v1','native-local-cap-code-v1',
    'native-init-tsne-audit-code-v1','native-init-tsne-code-v2','affine-totalcap-3d200-code-v1']]
CASES = [(d,s) for d in [2,3] for s in TARGETS[d]]
DEADLINE = datetime.fromisoformat('2026-10-18T00:24:27+00:00').timestamp()

def read(p):
    return json.loads(Path(p).read_text())

def now():
    return datetime.now(timezone.utc).isoformat()

def write(p, obj):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); tmp.replace(p)

def sha(p):
    with Path(p).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def array_sha(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()

def guard(deadline=DEADLINE):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only'
    assert time.time()<min(deadline,DEADLINE),'deadline'
    assert shutil.disk_usage(C).free>=150*2**30,'disk floor'
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                       if x.startswith('MemAvailable:')))*1024
    assert available>=16*2**30,'host available floor'
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=12*2**30,'RSS cap'

def key(d,s):
    return f'{d}d-i{s:05d}'

def paths(d):
    return {'priorPartial':PARENT_STUDIES[d]/'maps'/key(d,STARTS[d])/'coordinates.f32.npy',
        'direct300K':C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy',
        'support4M':C/f'support4m-refinement-v2/maps/{d}d/affine/coordinates.f32.npy',
        'reference':C/f'support4m-refinement-v2/fits/{d}d/i{50 if d==2 else 200:05d}/anchors.f64.npy',
        'projection':C/f'support4m-projection-v1/complete-{d}d.json',
        'native':C/f'support4m-projection-v1/native-{d}d.f32.npy',
        'initial':C/f'support4m-projection-v1/initialization-{d}d.f64.npy'}

def score_paths(d):
    return {'priorPartial':PARENT_STUDIES[d]/'scores'/key(d,STARTS[d]),
        'direct300K':C/f'native-local-cap-v1/control-{d}d',
            'support4M':C/f'support4m-refinement-v2/scores/{d}d/affine'}

def check_binding(inputs=False):
    plan=read(STUDY/'contract.json'); ex=read(STUDY/'execution.json')
    assert sha(STUDY/'contract.json')==ex['contract_sha256']
    assert sha(INTENT)==plan['intent_sha256']
    for folder,digest in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
        folder=Path(folder); assert sha(folder/'manifest.json')==digest
        for name,value in read(folder/'manifest.json').items():
            assert sha(folder/name)==value,(folder,name)
    if inputs:
        for p,value in plan['input_sha256'].items():
            guard(); assert sha(p)==value,p
    return plan

def fixed_reference(anchors):
    original=np.asarray(anchors,dtype=np.float64)
    shift=(original.max(0)+original.min(0))/2
    reference=TSNEEmbedding(original-shift,
        affinity.PrecomputedAffinities(sparse.csr_matrix((len(original),len(original))),normalize=False),
        negative_gradient_method='fft' if original.shape[1]==2 else 'bh',
        theta=.5,dof=1,n_jobs=4,random_state=0)
    if original.shape[1]==2:
        before=np.array(reference); reference.prepare_interpolation_grid()
        grid_shift=before[0]-reference[0]
        np.testing.assert_allclose(before-reference,np.broadcast_to(grid_shift,before.shape),atol=1e-12,rtol=0)
        shift+=grid_shift
    np.testing.assert_allclose(reference+shift,original,atol=1e-12,rtol=0)
    return reference,shift

def frame(d, count=None):
    p=paths(d); receipt=read(p['projection'])
    center=np.asarray(receipt['mean_native_coordinates']); scale=receipt['scale']
    anchors=np.load(p['reference'],mmap_mode='r')
    assert anchors.shape==(4000000,d) and anchors.dtype==np.float64
    reference,shift=fixed_reference(anchors)
    initial=np.load(p['support4M'],mmap_mode='r')
    initial=np.asarray(initial if count is None else initial[:count],dtype=np.float64)
    transformed=(initial-center)*scale-shift
    np.testing.assert_allclose((transformed+shift)/scale+center,initial,atol=1e-12,rtol=0)
    return reference,shift,center,scale,transformed

def probabilities():
    folder=PARENT/'affinities'
    # Cython requires writable buffers; copy-on-write protects the stored arrays.
    arrays=[np.load(folder/f'{n}.npy',mmap_mode='c') for n in ['data','indices','indptr']]
    return sparse.csr_matrix(tuple(arrays),shape=(2005000,4000000),copy=False)

def new_partial(initial,reference,matrix,optimizer=None):
    return PartialTSNEEmbedding(np.array(initial,dtype=np.float64,order='C'),reference,matrix,
        optimizer=optimizer,negative_gradient_method='fft' if initial.shape[1]==2 else 'bh',
        theta=.5,dof=1,n_jobs=4,learning_rate=.1,momentum=.8,max_grad_norm=.25,max_step_norm=None)

def optimize(partial,steps):
    return partial.optimize(steps,exaggeration=1,learning_rate=.1,momentum=.8,
        max_grad_norm=.25,max_step_norm=None,inplace=True,propagate_exception=True)

def save_state(path,partial,steps):
    path=Path(path); tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream,coordinates=np.asarray(partial),gains=partial.optimizer.gains,
                 update=partial.optimizer.update,steps=np.array(steps,dtype=np.int64))
    tmp.replace(path)

def restore(path,reference,matrix):
    with np.load(path,allow_pickle=False) as state:
        opt=gradient_descent(); opt.gains=state['gains'].copy();opt.update=state['update'].copy()
        partial=new_partial(state['coordinates'],reference,matrix,opt)
        steps=int(state['steps'])
    return partial,steps

def same(a,b):
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(a.optimizer.gains,b.optimizer.gains)
    np.testing.assert_array_equal(a.optimizer.update,b.optimizer.update)

def scalar_force_fixture():
    """The native force is one half the true conditional KL derivative (dof=1)."""
    results=[]
    for d in [2,3]:
        rng=np.random.default_rng(2026101839+d)
        reference=rng.normal(size=(19,d)); y=rng.normal(size=(7,d))
        dense=np.zeros((7,19))
        for i in range(7):
            ids=rng.choice(19,6,replace=False); w=rng.uniform(.2,1,6); dense[i,ids]=w/w.sum()
        matrix=sparse.csr_matrix(dense)
        _,actual=kl_divergence_bh(y,matrix,1,{'theta':0},reference_embedding=reference,n_jobs=1)
        def scalar(points):
            loss=0.; force=np.zeros_like(points)
            for i in range(len(points)):
                weights=np.array([1/(1+sum((points[i]-r)**2)) for r in reference])
                q=weights/weights.sum()
                for j,r in enumerate(reference):
                    force[i]+=(dense[i,j]-q[j])*weights[j]*(points[i]-r)
                    if dense[i,j]>0:loss+=dense[i,j]*np.log(dense[i,j]/q[j])
            return loss,force
        _,expected=scalar(y)
        np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-12)
        fd=np.zeros_like(y); eps=1e-6
        for i in range(len(y)):
            for j in range(d):
                plus=y.copy();minus=y.copy();plus[i,j]+=eps;minus[i,j]-=eps
                fd[i,j]=(scalar(plus)[0]-scalar(minus)[0])/(2*eps)
        np.testing.assert_allclose(2*actual,fd,atol=5e-9,rtol=1e-6)
        results.append({'dimension':d,'maximum_force_error':float(np.max(abs(actual-expected))),
            'maximum_finite_difference_error':float(np.max(abs(2*actual-fd))),
            'native_force_to_conditional_KL_derivative_factor':2})
    return results
