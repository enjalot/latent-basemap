"""Build an isolated SciPy 1.18 ILP64 overlay for eigsh qualification.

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
    root = Path(spec['root']).resolve()
    run_root = Path(spec['run_root']).resolve()
    input_root = Path(spec['input_root']).resolve()
    sdist = input_root / 'scipy-1.18.0.tar.gz'
    requirements = root / 'build-requirements.lock'
    openblas_file_manifest = input_root / 'scipy-openblas64-wheel-files.sha256'
    openblas_root = input_root / 'scipy-openblas64-0.3.34.237.2-wheel' / 'scipy_openblas64'
    openblas_pc = openblas_root / 'lib' / 'pkgconfig'
    run_root.parent.mkdir(parents=True, exist_ok=True)
    if run_root.exists():
        raise FileExistsError(f'run directory already exists: {run_root}')
    if sha256(sdist) != spec['scipy_sdist_sha256']:
        raise RuntimeError('SciPy source archive SHA256 mismatch')
    if sha256(requirements) != spec['build_requirements_lock_sha256']:
        raise RuntimeError('build requirements lock SHA256 mismatch')
    if sha256(openblas_file_manifest) != spec['openblas_files_manifest_sha256']:
        raise RuntimeError('scipy-openblas64 file manifest SHA256 mismatch')
    if sha256(Path(spec['openblas_wheel_path'])) != spec['openblas_wheel_sha256']:
        raise RuntimeError('scipy-openblas64 wheel SHA256 mismatch')
    for line in openblas_file_manifest.read_text().splitlines():
        digest, raw_path = line.split('  ', 1)
        path = Path(raw_path)
        if not path.is_file() or sha256(path) != digest:
            raise RuntimeError(f'scipy-openblas64 input file mismatch: {path}')
    if not BASE_PYTHON.is_file() or not UV.is_file() or not openblas_pc.is_file():
        raise RuntimeError('required Python, uv, or scipy-openblas64 pkg-config input is missing')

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
        'PKG_CONFIG_PATH': str(openblas_pc),
        'OPENBLAS_NUM_THREADS': '1',
        'OMP_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1',
        'BLIS_NUM_THREADS': '1',
        'NUMEXPR_NUM_THREADS': '1',
        'NINJAFLAGS': '-j4',
    })
    started = time.time()
    subprocess.run([str(BASE_PYTHON), '-m', 'venv', '--copies', str(paths['venv'])],
                   env=runtime_env, check=True)
    py = paths['venv'] / 'bin' / 'python'
    env = runtime_env | {
        'PYTHONNOUSERSITE': '1',
        'SCIPY_OPENBLAS64_ROOT': str(openblas_root),
    }
    run([str(UV), 'pip', 'install', '--python', str(py), '--require-hashes',
         '--cache-dir', str(paths['cache'] / 'uv'), '--no-python-downloads',
         '-r', str(requirements)], env=env, log_path=paths['logs'] / 'build-dependencies.log')

    config = [
        'setup-args=-Dbuildtype=release',
        'setup-args=-Dblas=openblas',
        'setup-args=-Dlapack=openblas',
        'setup-args=-Duse-ilp64=true',
        'setup-args=-Dcython-blas-abi=lp64',
        'setup-args=-D_without-fortran=true',
        'compile-args=-j4',
    ]
    command = [str(UV), 'pip', 'install', '--python', str(py), '--target',
               str(paths['overlay']), '--no-deps', '--no-build-isolation',
               '--cache-dir', str(paths['cache'] / 'uv')]
    for setting in config:
        command += ['--config-setting', setting]
    command.append(str(sdist))
    run(command, env=env, log_path=paths['logs'] / 'scipy-build.log')

    smoke_code = r'''
import json, numpy as np, scipy
from scipy import sparse
from scipy.linalg import lapack
from scipy.sparse.linalg import eigsh
from scipy.sparse.linalg._eigen.arpack import arpack
n = 4096
diag = np.linspace(-2, 2, n, dtype=np.float32)
A = sparse.diags([diag], [0], format="csr", dtype=np.float32)
w, v = eigsh(A, k=3, which="LA", ncv=64, tol=1e-4,
             maxiter=20000, v0=np.ones(n, dtype=np.float64))
print(json.dumps({"scipy": scipy.__version__, "numpy": np.__version__,
    "has_ilp64": bool(lapack.HAS_ILP64), "arpack_int_dtype": str(arpack._int_dtype),
    "matrix_dtype": str(A.dtype), "eigenvalues": [float(x) for x in w],
    "residual_norms": [float(np.linalg.norm(A @ v[:,i] - w[i] * v[:,i])) for i in range(3)]},
    sort_keys=True))
'''
    smoke_env = env | {
        'PYTHONPATH': str(paths['overlay']),
        'LD_LIBRARY_PATH': str(openblas_root / 'lib'),
    }
    lp64_env = env.copy()
    lp64_env.pop('PYTHONPATH', None)
    lp64_env.pop('LD_LIBRARY_PATH', None)
    lp64_smoke = subprocess.run([str(BASE_PYTHON), '-c', smoke_code], env=lp64_env,
                                text=True, capture_output=True, check=True)
    ilp64_smoke = subprocess.run([str(BASE_PYTHON), '-c', smoke_code], env=smoke_env,
                                 text=True, capture_output=True, check=True)
    lp64 = json.loads(lp64_smoke.stdout.strip().splitlines()[-1])
    ilp64 = json.loads(ilp64_smoke.stdout.strip().splitlines()[-1])
    if (lp64['scipy'] != '1.18.0' or lp64['has_ilp64'] or
            lp64['arpack_int_dtype'] != "<class 'numpy.int32'>" or
            ilp64['scipy'] != '1.18.0' or not ilp64['has_ilp64'] or
            ilp64['arpack_int_dtype'] != "<class 'numpy.int64'>" or
            max(lp64['residual_norms'] + ilp64['residual_norms']) > 1e-3 or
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
                        "('numpy','meson-python','meson','ninja','Cython','pybind11','pythran')}))")
    build_dependencies = json.loads(subprocess.check_output(
        [str(py), '-c', dependency_code], env=env, text=True).strip())
    receipt = {
        'schema': 'scipy118-ilp64-native-build-v1',
        'status': 'complete',
        'scheduler_job_spec_path': str(job_spec_path),
        'scheduler_job_spec_sha256': sha256(job_spec_path),
        'job_spec_path': str(spec_path),
        'job_spec_sha256': sha256(spec_path),
        'scipy_sdist': {'path': str(sdist), 'sha256': sha256(sdist)},
        'build_requirements_lock': {'path': str(requirements), 'sha256': sha256(requirements)},
        'openblas64_package_root': str(openblas_root),
        'openblas64_wheel_path': spec['openblas_wheel_path'],
        'openblas64_wheel_sha256': spec['openblas_wheel_sha256'],
        'openblas64_pc_path': str(openblas_pc / 'scipy-openblas.pc'),
        'openblas64_pc_sha256': sha256(openblas_pc / 'scipy-openblas.pc'),
        'openblas_files_manifest': {'path': str(openblas_file_manifest),
                                    'sha256': sha256(openblas_file_manifest)},
        'base_python': str(BASE_PYTHON),
        'build_python': str(py),
        'compiler': subprocess.check_output(['/usr/bin/gcc', '--version'], text=True).splitlines()[0],
        'build_options': config,
        'fortran_compiler_available': shutil.which('gfortran') is not None,
        'build_dependencies': build_dependencies,
        'smoke': {'lp64': lp64, 'ilp64': ilp64,
                  'eigenvalues_close': True},
        'overlay_path': str(paths['overlay']),
        'overlay_files': files,
        'wall_seconds': time.time() - started,
    }
    write(run_root / 'build-receipt.json', receipt)


if __name__ == '__main__':
    main()
