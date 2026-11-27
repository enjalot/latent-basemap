"""Independent manager review of the isolated SciPy ILP64 build and execution."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8 << 20), b''):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def binding(path):
    return {'path': str(Path(path).absolute()), 'sha256': sha(path)}


SMOKE = r'''
import json, sys, pathlib, numpy as np, scipy, sklearn, umap
from scipy import sparse
from scipy.linalg import lapack
from scipy.sparse.linalg import eigsh
import scipy.sparse.linalg._eigen.arpack as arpack
from threadpoolctl import threadpool_info
n = 513
A = sparse.diags([np.full(n-1,-.5,np.float32), np.full(n,2,np.float32),
                  np.full(n-1,-.5,np.float32)], [-1,0,1], format='csr')
w,v = eigsh(A,k=3,ncv=64,which='LA',tol=1e-6,maxiter=20000,
            v0=np.random.default_rng(20261019).normal(size=n))
expected = 2-np.cos(np.arange(n-2,n+1)*np.pi/(n+1))
residual = np.linalg.norm(A @ v-v*w,axis=0)
orthogonality = float(np.max(np.abs(v.T @ v-np.eye(3))))
assert sys.executable == '/data/latent-basemap/umap06dev-env/bin/python'
assert sys.prefix == '/data/latent-basemap/umap06dev-env'
assert scipy.__version__ == '1.18.0' and lapack.HAS_ILP64
assert arpack._int_dtype == np.dtype('int64')
assert A.dtype == np.dtype('float32')
assert np.max(np.abs(w-expected)) < 1e-4, (w,expected)
assert np.max(residual) < 1e-4 and orthogonality < 1e-4
print(json.dumps({'python':sys.executable,'prefix':sys.prefix,
 'scipy_file':scipy.__file__,'arpack_native_file':arpack._arpacklib.__file__,
 'arpack_integer_dtype':str(arpack._int_dtype),'has_ilp64':bool(lapack.HAS_ILP64),
 'numpy_file':np.__file__,'sklearn_file':sklearn.__file__,'umap_file':umap.__file__,
 'versions':{'numpy':np.__version__,'scipy':scipy.__version__,
             'sklearn':sklearn.__version__,'umap':umap.__version__},
 'matrix':'513 x 513 float32 symmetric tridiagonal; diag 2, off-diag -0.5',
 'eigenvalues':w.tolist(),'analytical_eigenvalues':expected.tolist(),
 'residual_norms':residual.tolist(),'max_orthogonality_error':orthogonality,
 'threadpools':threadpool_info()}))
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); root = a.root
    build_path = root/'native-runtime/scipy118-ilp64-mkl-v2/runs/scipy118-ilp64-mkl-v2-build-retry-v1/build-receipt.json'
    assert sha(build_path) == '479a44e6889f7d3d0d8aecac220ce02fcd1fda2ca69294ccfe25d8374d2f43c5'
    b = read(build_path)
    assert b['status'] == 'complete'
    for k in ('runner','scipy_sdist','build_requirements_lock','wheelhouse_manifest','compiler','ninja','pkg_config'):
        assert sha(b[k]['path']) == b[k]['sha256'], k
    for k in ('job_spec','scheduler_job_spec','mkl_pc'):
        assert sha(b[k+'_path']) == b[k+'_sha256'], k
    wheel_root = Path(b['wheelhouse_manifest']['path']).parent/'wheelhouse'
    for x in b['wheelhouse_manifest']['wheels']:
        assert sha(wheel_root/x['filename']) == x['sha256']
    assert b['build_options'] == ['setup-args=-Dbuildtype=release',
        'setup-args=-Dblas=mkl-dynamic-lp64-seq','setup-args=-Duse-ilp64=true',
        'setup-args=-Dcython-blas-abi=lp64','setup-args=-D_without-fortran=true','compile-args=-j4']
    assert b['base_python'] == '/data/latent-basemap/umap06dev-env/bin/python'
    original = b['original_runtime']
    assert original['hashes_unchanged'] is True
    assert original['module_file_hashes_before'] == original['module_file_hashes_after']
    for name,digest in original['module_file_hashes_after'].items():
        assert sha(name) == digest, name
    overlay = Path(b['overlay_path'])
    for name,digest in b['overlay_files'].items():
        assert sha(overlay/name) == digest, name
    extras = sorted(str(x.relative_to(overlay)) for x in overlay.rglob('*')
                    if x.is_file() and str(x.relative_to(overlay)) not in b['overlay_files'])
    assert all('__pycache__' in x and x.endswith('.pyc') for x in extras), extras
    for name,digest in b['mkl_libraries'].items():
        assert sha(Path(b['mkl_libdir'])/name) == digest, name
    job_path=root/'jobs/scipy118-ilp64-mkl-v2-build-retry-v1/receipt.json'
    job=read(job_path); spec=read(job_path.parent/'spec.json')
    assert job['status']=='complete' and job['returncode']==0
    assert spec == read(b['scheduler_job_spec_path'])
    assert job['spec_sha256']==hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    assert spec['gpu'] is False and spec['threads']==4 and spec['memory_gib']==8
    before,after=[read(job[k]['path'])['files'] for k in ('source_snapshot_before','source_snapshot_after')]
    repo=Path(__file__).resolve().parents[2]
    name=str(Path(b['runner']['path']).relative_to(repo))
    digest=b['runner']['sha256']
    assert before[name]==after[name]==digest
    assert sha(root/'code/objects'/digest)==digest
    # The build runner imports only the standard library. Other concurrent
    # repository edits cannot alter the isolated pinned-source build.
    assert job['source_files_changed_during_job']==['experiments/benchmark_20261019/review_ready_native.py']
    smoke=b['smoke']; lp,il=smoke['lp64'],smoke['ilp64']
    assert not lp['has_ilp64'] and il['has_ilp64']
    assert lp['arpack_int_dtype']=="<class 'numpy.int32'>" and il['arpack_int_dtype']=="<class 'numpy.int64'>"
    assert smoke['eigenvalues_close'] and smoke['sklearn_cython_blas_abi_exercised']
    for s in (lp,il):
        assert max(s['residual_norms'])<1e-3 and s['umap_finite'] and s['umap_shape']==[160,2]
        assert s['sklearn_cython_blas_dot']==s['expected_dot']
    env=os.environ.copy(); env.update(PYTHONPATH=str(overlay),LD_LIBRARY_PATH=b['mkl_libdir'],
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1',NUMBA_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    proc=subprocess.run([b['base_python'],'-c',SMOKE],env=env,capture_output=True,text=True,timeout=120)
    assert proc.returncode==0, proc.stderr
    independent=json.loads(proc.stdout.strip().splitlines()[-1])
    for key in ('scipy_file','arpack_native_file'):
        assert Path(independent[key]).resolve().is_relative_to(overlay.resolve())
    for key in ('numpy_file','sklearn_file','umap_file'):
        assert Path(independent[key]).is_relative_to('/data/latent-basemap/umap06dev-env')
    assert all(x['num_threads']==1 for x in independent['threadpools'])
    monitor_path=job_path.parent/'descendant-tree-monitor-receipt.json'
    out={'schema':'manager-scipy-ilp64-native-build-review-v1','status':'passed','failures':[],
         'issued_utc':datetime.now(timezone.utc).isoformat(),'reviewer':binding(__file__),
         'build_receipt':binding(build_path),'build_execution':binding(job_path),
         'build_spec':binding(b['scheduler_job_spec_path']),
         'all_bound_runtime_file_hashes_verified':True,'base_runtime_files':len(original['module_file_hashes_after']),
         'overlay_files':len(b['overlay_files']),'additional_bytecode_files':extras,
         'mkl_libraries_verified':list(b['mkl_libraries']),
         'pinned_build_inputs_and_executed_runner_verified':True,
         'independent_analytical_eigsh_check':independent,
         'upstream_smoke_checks_verified':True,
         'supplemental_descendant_monitor':binding(monitor_path),
         'resource_accounting':'Scheduler child rusage is total CPU; supplemental sampled descendant RSS covers Ninja child process groups. Sampled monitoring is not a kernel memory hard limit.',
         'large_fit_qualified':False,
         'scope':'Build correctness and import qualification; same-configuration 2M UMAP remains unproven until an independently reviewed fit succeeds.'}
    with a.output.open('x') as f: json.dump(out,f,indent=2)
    print(json.dumps({'status':'passed','output':str(a.output),'sha256':sha(a.output)}))


if __name__=='__main__':
    main()
