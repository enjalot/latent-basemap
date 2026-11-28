"""Build an isolated SciPy 1.18 dual-ABI MKL ILP64 overlay for eigsh qualification.

This does not modify the benchmark's existing UMAP environment.  It builds
from a pinned SciPy sdist into a fresh overlay under campaign native-runtime/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


REPO = Path('/home/enjalot/code/latent-basemap')
BASE_PYTHON = Path('/data/latent-basemap/umap06dev-env/bin/python')
UV = Path('/home/enjalot/.local/bin/uv')
GIB = 1024 ** 3

RUNTIME_FINGERPRINT_CODE = r'''
import hashlib, json, sys
from pathlib import Path
import scipy, sklearn, umap
from scipy.sparse.linalg import eigsh
from sklearn.utils import _cython_blas
import numpy as np
import scipy.sparse
import scipy.linalg.lapack
import scipy.sparse.linalg._eigen.arpack.arpack
r={}
for name,m in sorted(sys.modules.items()):
    if not name.startswith(("scipy", "sklearn", "umap")): continue
    f=getattr(m,"__file__",None)
    if not f: continue
    p=Path(f).resolve()
    if p.is_file():
        h=hashlib.sha256()
        with p.open("rb") as stream:
            for b in iter(lambda:stream.read(8*1024*1024),b""): h.update(b)
        r[str(p)]=h.hexdigest()
print(json.dumps(r,sort_keys=True))
'''


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temp, path)


def run(argv, *, env, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('wb') as log:
        result = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'command failed ({result.returncode}); see {log_path}: {argv!r}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('job_spec', type=Path)
    ap.add_argument('spec', type=Path)
    args = ap.parse_args()
    job_spec_path = args.job_spec.resolve()
    spec_path = args.spec.resolve()
    spec = json.loads(spec_path.read_text())
    runner_path = Path(__file__).resolve()
    if sha256(job_spec_path) != spec['scheduler_job_spec_sha256']:
        raise RuntimeError('scheduler job spec SHA256 mismatch')
    root = Path(spec['root']).resolve()
    run_root = Path(spec['run_root']).resolve()
    input_root = Path(spec['input_root']).resolve()
    sdist = input_root / 'scipy-1.18.0.tar.gz'
    requirements = root / 'build-requirements.lock'
    wheel_manifest = input_root / 'wheelhouse.sha256.json'
    wheelhouse = input_root / 'wheelhouse'
    preflight_path = Path(spec['staging_preflight_path']).resolve()
    mkl_pc_name = 'mkl-dynamic-lp64-seq.pc'
    run_root.parent.mkdir(parents=True, exist_ok=True)
    if run_root.exists():
        raise FileExistsError(f'run directory already exists: {run_root}')
    if sha256(sdist) != spec['scipy_sdist_sha256']:
        raise RuntimeError('SciPy source archive SHA256 mismatch')
    if sha256(requirements) != spec['build_requirements_lock_sha256']:
        raise RuntimeError('build requirements lock SHA256 mismatch')
    if sha256(runner_path) != spec['runner_sha256']:
        raise RuntimeError('build runner source SHA256 mismatch')
    if sha256(preflight_path) != spec['staging_preflight_sha256']:
        raise RuntimeError('staging preflight receipt SHA256 mismatch')
    if sha256(wheel_manifest) != spec['wheelhouse_manifest_sha256']:
        raise RuntimeError('wheelhouse manifest SHA256 mismatch')
    wheel_records = json.loads(wheel_manifest.read_text())
    if wheel_records.get('lock_sha256') != spec['build_requirements_lock_sha256']:
        raise RuntimeError('wheelhouse was not built from this lock')
    preflight = json.loads(preflight_path.read_text())
    if (preflight.get('status') != 'passed' or
            preflight.get('wheelhouse_manifest', {}).get('sha256') != spec['wheelhouse_manifest_sha256'] or
            preflight.get('requirements_lock', {}).get('sha256') != spec['build_requirements_lock_sha256']):
        raise RuntimeError('staging preflight does not bind the locked build inputs')
    for item in wheel_records['wheels']:
        wheel = wheelhouse / item['filename']
        if not wheel.is_file() or sha256(wheel) != item['sha256']:
            raise RuntimeError(f'staged build wheel mismatch: {wheel}')
    listed_wheels = {item['filename'] for item in wheel_records['wheels']}
    actual_wheels = {p.name for p in wheelhouse.glob('*.whl')}
    if actual_wheels != listed_wheels:
        raise RuntimeError('wheelhouse contains an unbound or missing wheel file')
    if not BASE_PYTHON.is_file() or not UV.is_file():
        raise RuntimeError('required Python or uv executable is missing')
    gcc_path = Path('/usr/bin/gcc')
    pkg_config_path = Path('/usr/bin/pkg-config')
    if not gcc_path.is_file() or not pkg_config_path.is_file():
        raise RuntimeError('required compiler or pkg-config executable is missing')

    paths = {name: run_root / name for name in
             ('venv', 'overlay', 'cache', 'tmp', 'logs')}
    run_root.mkdir()
    for path in paths.values():
        path.mkdir()
    runtime_env = os.environ.copy()
    runtime_env.update({
        'TMPDIR': str(paths['tmp']),
        'PIP_CACHE_DIR': str(paths['cache'] / 'pip'),
        'UV_CACHE_DIR': str(paths['cache'] / 'uv'),
        'UV_PYTHON_DOWNLOADS': 'never',
        'UV_LINK_MODE': 'copy',
        'OPENBLAS_NUM_THREADS': '1',
        'OMP_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1',
        'BLIS_NUM_THREADS': '1',
        'NUMEXPR_NUM_THREADS': '1',
        'NINJAFLAGS': '-j4',
    })
    started = time.time()
    subprocess.run([str(UV), 'venv', '--python', str(BASE_PYTHON), str(paths['venv'])],
                   env=runtime_env, check=True)
    py = paths['venv'] / 'bin' / 'python'
    ninja_path = paths['venv'] / 'bin' / 'ninja'
    env = runtime_env | {'PYTHONNOUSERSITE': '1'}
    original_runtime_before = json.loads(subprocess.check_output(
        [str(BASE_PYTHON), '-c', RUNTIME_FINGERPRINT_CODE], env=env, text=True))
    run([str(UV), 'pip', 'install', '--python', str(py), '--require-hashes',
         '--cache-dir', str(paths['cache'] / 'uv'), '--no-python-downloads',
         '--offline', '--no-index', '--find-links', str(wheelhouse),
         '-r', str(requirements)], env=env, log_path=paths['logs'] / 'build-dependencies.log')
    if not ninja_path.is_file():
        raise RuntimeError(f'pinned Ninja executable missing after dependency install: {ninja_path}')

    pc_candidates = list(paths['venv'].rglob(mkl_pc_name))
    if len(pc_candidates) != 1 or not pc_candidates[0].is_file():
        raise RuntimeError(f'expected one {mkl_pc_name}, found {pc_candidates}')
    mkl_pc_file = pc_candidates[0]
    mkl_pc = mkl_pc_file.parent
    build_env = env | {'PKG_CONFIG_PATH': str(mkl_pc),
                       'PATH': str(paths['venv'] / 'bin') + os.pathsep + env.get('PATH', '')}
    mkl_libdir = Path(subprocess.check_output(
        ['/usr/bin/pkg-config', '--variable=libdir', 'mkl-dynamic-lp64-seq'],
        env=build_env, text=True).strip())
    mkl_libs = subprocess.check_output(
        ['/usr/bin/pkg-config', '--libs', 'mkl-dynamic-lp64-seq'],
        env=build_env, text=True).strip()
    if 'mkl_intel_lp64' not in mkl_libs or 'mkl_core' not in mkl_libs:
        raise RuntimeError(f'unexpected MKL pkg-config link line: {mkl_libs}')
    for lib in ('libmkl_intel_lp64.so.3', 'libmkl_intel_ilp64.so.3',
                'libmkl_sequential.so.3', 'libmkl_core.so.3'):
        if not (mkl_libdir / lib).is_file():
            raise RuntimeError(f'MKL pkg-config library missing: {mkl_libdir / lib}')

    config = [
        'setup-args=-Dbuildtype=release',
        'setup-args=-Dblas=mkl-dynamic-lp64-seq',
        'setup-args=-Duse-ilp64=true',
        'setup-args=-Dcython-blas-abi=lp64',
        'setup-args=-D_without-fortran=true',
        'compile-args=-j4',
    ]
    command = [str(UV), 'pip', 'install', '--python', str(py), '--target',
               str(paths['overlay']), '--no-deps', '--no-build-isolation',
               '--cache-dir', str(paths['cache'] / 'uv'), '--offline']
    for setting in config:
        command += ['--config-setting', setting]
    command.append(str(sdist))
    run(command, env=build_env, log_path=paths['logs'] / 'scipy-build.log')

    smoke_code = r'''
import hashlib, json, importlib.metadata, numpy as np, scipy
from scipy import sparse
from scipy.linalg import lapack
from scipy.sparse.linalg import eigsh
from scipy.sparse.linalg._eigen.arpack import arpack
import sklearn, umap
from sklearn.utils import _cython_blas
n = 4096
diag = np.linspace(-2, 2, n, dtype=np.float32)
A = sparse.diags([diag], [0], format="csr", dtype=np.float32)
w, v = eigsh(A, k=3, which="LA", ncv=64, tol=1e-4,
             maxiter=20000, v0=np.ones(n, dtype=np.float64))
u = np.arange(128, dtype=np.float64)
dot = float(_cython_blas._dot_memview(u, u))
rng = np.random.RandomState(4812)
X = rng.normal(size=(160, 8)).astype(np.float32)
model = umap.UMAP(n_neighbors=12, n_components=2, metric="euclidean",
    init="spectral", random_state=41, transform_seed=41, n_jobs=1)
Y = model.fit_transform(X)
print(json.dumps({"scipy": scipy.__version__, "numpy": np.__version__,
    "sklearn": sklearn.__version__, "umap_learn": importlib.metadata.version("umap-learn"),
    "has_ilp64": bool(lapack.HAS_ILP64), "arpack_int_dtype": str(arpack._int_dtype),
    "matrix_dtype": str(A.dtype), "eigenvalues": [float(x) for x in w],
    "residual_norms": [float(np.linalg.norm(A @ v[:,i] - w[i] * v[:,i])) for i in range(3)],
    "sklearn_cython_blas_dot": dot, "expected_dot": float(np.dot(u,u)),
    "umap_shape": list(Y.shape), "umap_finite": bool(np.isfinite(Y).all())},
    sort_keys=True))
'''
    smoke_env = build_env | {
        'PYTHONPATH': str(paths['overlay']),
        'LD_LIBRARY_PATH': str(mkl_libdir),
    }
    lp64_env = env.copy()
    lp64_env.pop('PYTHONPATH', None)
    lp64_env.pop('LD_LIBRARY_PATH', None)
    lp64_smoke = subprocess.run([str(BASE_PYTHON), '-c', smoke_code], env=lp64_env,
                                text=True, capture_output=True, check=True)
    ilp64_smoke = subprocess.run([str(BASE_PYTHON), '-c', smoke_code], env=smoke_env,
                                 text=True, capture_output=True, check=True)
    original_runtime_after = json.loads(subprocess.check_output(
        [str(BASE_PYTHON), '-c', RUNTIME_FINGERPRINT_CODE], env=lp64_env, text=True))
    if original_runtime_before != original_runtime_after:
        raise RuntimeError('original SciPy/sklearn/UMAP runtime changed during isolated build')
    lp64 = json.loads(lp64_smoke.stdout.strip().splitlines()[-1])
    ilp64 = json.loads(ilp64_smoke.stdout.strip().splitlines()[-1])
    if (lp64['scipy'] != '1.18.0' or lp64['has_ilp64'] or
            lp64['arpack_int_dtype'] != "<class 'numpy.int32'>" or
            ilp64['scipy'] != '1.18.0' or not ilp64['has_ilp64'] or
            ilp64['arpack_int_dtype'] != "<class 'numpy.int64'>" or
            max(lp64['residual_norms'] + ilp64['residual_norms']) > 1e-3 or
            abs(lp64['sklearn_cython_blas_dot'] - lp64['expected_dot']) > 1e-8 or
            abs(ilp64['sklearn_cython_blas_dot'] - ilp64['expected_dot']) > 1e-8 or
            not lp64['umap_finite'] or not ilp64['umap_finite'] or
            lp64['umap_shape'] != [160, 2] or ilp64['umap_shape'] != [160, 2] or
            not all(abs(a - b) <= 1e-5 + 1e-4 * abs(a)
                    for a, b in zip(sorted(lp64['eigenvalues']),
                                    sorted(ilp64['eigenvalues'])))):
        raise RuntimeError(f'LP64/ILP64 eigsh smoke comparison failed: '
                           f'lp64={lp64}; ilp64={ilp64}')

    files = {}
    for path in sorted(paths['overlay'].rglob('*')):
        if path.is_file():
            files[str(path.relative_to(paths['overlay']))] = sha256(path)
    dependency_code = ("import importlib.metadata,json; print(json.dumps({n: "
                        "importlib.metadata.version(n) for n in "
                        "('numpy','meson-python','meson','ninja','Cython','pybind11',"
                        "'pythran','mkl','mkl-devel','mkl-include','intel-openmp')}))")
    build_dependencies = json.loads(subprocess.check_output(
        [str(py), '-c', dependency_code], env=env, text=True).strip())
    receipt = {
        'schema': 'scipy118-ilp64-mkl-native-build-v2',
        'status': 'complete',
        'scheduler_job_spec_path': str(job_spec_path),
        'scheduler_job_spec_sha256': sha256(job_spec_path),
        'job_spec_path': str(spec_path),
        'job_spec_sha256': sha256(spec_path),
        'scipy_sdist': {'path': str(sdist), 'sha256': sha256(sdist),
                        'url': 'https://files.pythonhosted.org/packages/a7/25/c2700dfaf6442b4effaa91af24ebce5dc9d31bb4a69706313aae70d72cd0/scipy-1.18.0.tar.gz'},
        'build_requirements_lock': {'path': str(requirements), 'sha256': sha256(requirements)},
        'wheelhouse_manifest': {'path': str(wheel_manifest),
                                'sha256': sha256(wheel_manifest),
                                'wheels': wheel_records['wheels']},
        'mkl_package': 'mkl-dynamic-lp64-seq from mkl-devel==2026.2.0',
        'mkl_pc_path': str(mkl_pc_file),
        'mkl_pc_sha256': sha256(mkl_pc_file),
        'mkl_libdir': str(mkl_libdir),
        'mkl_link_line': mkl_libs,
        'mkl_libraries': {name: sha256(mkl_libdir / name) for name in
                          ('libmkl_intel_lp64.so.3', 'libmkl_intel_ilp64.so.3',
                           'libmkl_sequential.so.3', 'libmkl_core.so.3')},
        'base_python': str(BASE_PYTHON),
        'build_python': str(py),
        'runner': {'path': str(runner_path), 'sha256': sha256(runner_path)},
        'compiler': {'path': str(gcc_path), 'sha256': sha256(gcc_path),
                     'version': subprocess.check_output([str(gcc_path), '--version'],
                                                        text=True).splitlines()[0]},
        'pkg_config': {'path': str(pkg_config_path), 'sha256': sha256(pkg_config_path),
                       'version': subprocess.check_output([str(pkg_config_path), '--version'],
                                                          text=True).strip()},
        'ninja': {'path': str(ninja_path), 'sha256': sha256(ninja_path),
                  'version': subprocess.check_output([str(ninja_path), '--version'],
                                                     text=True).strip()},
        'build_options': config,
        'build_thread_limits': {'ninja_jobs': 4, 'blas_threads': 1,
                                'omp_threads': 1, 'numexpr_threads': 1},
        'fortran_compiler_available': shutil.which('gfortran') is not None,
        'build_dependencies': build_dependencies,
        'original_runtime': {
            'base_python': str(BASE_PYTHON),
            'module_file_hashes_before': original_runtime_before,
            'module_file_hashes_after': original_runtime_after,
            'hashes_unchanged': True,
        },
        'smoke': {'lp64': lp64, 'ilp64': ilp64,
                  'eigenvalues_close': True,
                  'sklearn_cython_blas_abi_exercised': True,
                  'umap_tiny_spectral_fit_exercised': True},
        'overlay_path': str(paths['overlay']),
        'overlay_files': files,
        'wall_seconds': time.time() - started,
    }
    write(run_root / 'build-receipt.json', receipt)


if __name__ == '__main__':
    main()
