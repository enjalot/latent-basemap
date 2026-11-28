"""Run the frozen benchmark UMAP entrypoint with the qualified SciPy overlay.

Only SciPy is supplied by the isolated overlay. The base UMAP 0.6 runtime and
the benchmark's normal `run.py` recipe remain in effect.
"""
from __future__ import annotations

import hashlib
import json
import os
import runpy
import sys
import time
import traceback
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(tmp, path)


def verify_contract(contract_path: Path, fit_spec_path: Path):
    contract = json.loads(contract_path.read_text())
    if contract.get("schema") != "umap-scipy-ilp64-runtime-contract-v2":
        raise ValueError("unsupported runtime contract schema")
    if str(Path(sys.executable)) != contract["base_python"]:
        raise ValueError("runtime did not start with the exact frozen UMAP interpreter path")
    if Path(sys.prefix).resolve() != Path(contract["base_venv_root"]).resolve():
        raise ValueError("runtime sys.prefix is not the frozen UMAP environment")
    if sha256(Path(sys.executable).resolve()) != contract["base_python_binary_sha256"]:
        raise ValueError("base interpreter bytes changed")

    build_path = Path(contract["build_receipt_path"])
    if sha256(build_path) != contract["build_receipt_sha256"]:
        raise ValueError("qualified SciPy build receipt changed")
    build = json.loads(build_path.read_text())
    if build.get("schema") != "scipy118-ilp64-mkl-native-build-v2" or build.get("status") != "complete":
        raise ValueError("bound SciPy build receipt is not complete")

    # Recheck every file in the built SciPy overlay and the complete frozen
    # base-runtime module fingerprint before importing any numerical package.
    overlay = Path(build["overlay_path"])
    for rel, expected in build["overlay_files"].items():
        file = overlay / rel
        if not file.is_file() or sha256(file) != expected:
            raise ValueError(f"qualified SciPy overlay file changed: {rel}")
    base_files = build["original_runtime"]["module_file_hashes_after"]
    if not build["original_runtime"].get("hashes_unchanged"):
        raise ValueError("build receipt does not attest unchanged base runtime")
    if canonical_sha(base_files) != contract["baseline_runtime_fingerprint_sha256"]:
        raise ValueError("base runtime fingerprint differs from the build receipt")
    for name, expected in base_files.items():
        file = Path(name)
        if not file.is_file() or sha256(file) != expected:
            raise ValueError(f"frozen base runtime file changed: {name}")

    for name, expected in build["mkl_libraries"].items():
        file = Path(contract["mkl_library_directory"]) / name
        if not file.is_file() or sha256(file) != expected:
            raise ValueError(f"qualified MKL library changed or missing: {name}")
    if Path(contract["mkl_library_directory"]).resolve() != Path(build["mkl_libdir"]).resolve():
        raise ValueError("MKL library path differs from the qualified build")

    overlay_path = Path(contract["overlay_path"]).resolve()
    python_path = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if not python_path or Path(python_path[0]).resolve() != overlay_path:
        raise ValueError("qualified SciPy overlay must lead PYTHONPATH")
    if Path(os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)[0]).resolve() != Path(contract["mkl_library_directory"]).resolve():
        raise ValueError("qualified MKL directory must lead LD_LIBRARY_PATH")

    # The scheduler gives the process a 4-core affinity and sets every common
    # thread variable to four. Pin BLAS libraries to one thread before imports;
    # UMAP/Numba still receives its registered four-worker setting below.
    inherited = {k: os.environ.get(k) for k in
                 ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")}
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    os.environ["PYTHONFAULTHANDLER"] = "1"

    import numpy as np
    import scipy
    import scipy.sparse.linalg._eigen.arpack as arpack
    import sklearn
    import umap
    if scipy.__version__ != "1.18.0" or not Path(scipy.__file__).resolve().is_relative_to(overlay_path):
        raise ValueError("SciPy 1.18 overlay was not imported")
    if arpack._int_dtype != np.dtype(np.int64):
        raise ValueError("SciPy ARPACK does not use 64-bit integer arrays")
    if not Path(arpack._arpacklib.__file__).resolve().is_relative_to(overlay_path):
        raise ValueError("ARPACK native extension did not load from the overlay")
    if sklearn.__version__ != "1.9.0" or not Path(sklearn.__file__).resolve().is_relative_to(Path(contract["base_site_packages"])):
        raise ValueError("scikit-learn is not from the frozen UMAP runtime")
    if umap.__version__ != "0.6.0" or not Path(umap.__file__).resolve().is_relative_to(Path(contract["base_site_packages"])):
        raise ValueError("UMAP 0.6 is not from the frozen base runtime")

    fit_path = Path(contract["fit_spec_path"])
    if fit_spec_path.resolve() != fit_path.resolve() or sha256(fit_path) != contract["fit_spec_sha256"]:
        raise ValueError("frozen UMAP fit spec path or bytes changed")
    run_path = Path(contract["umap_run_path"])
    if sha256(run_path) != contract["umap_run_sha256"]:
        raise ValueError("benchmark UMAP entrypoint changed")
    for name, expected in contract["code_dependencies"].items():
        file = Path(name)
        if not file.is_file() or sha256(file) != expected:
            raise ValueError(f"UMAP fit dependency changed: {name}")
    spec = json.loads(fit_path.read_text())
    if Path(spec["output_dir"]).exists():
        raise FileExistsError(f"fresh fit output path already exists: {spec['output_dir']}")
    if int(spec.get("n_jobs", -1)) != 4 or int(spec.get("projection_threads", -1)) != 4:
        raise ValueError("frozen four-thread UMAP configuration changed")
    benchmark_dir = str(Path(contract["umap_run_path"]).resolve().parent)
    if benchmark_dir not in sys.path:
        sys.path.insert(0, benchmark_dir)
    from methods import recipe
    effective_recipe = recipe(spec["method"], dimension=int(spec["dimension"]),
                              seed=int(spec.get("seed", 42)), n_epochs=spec.get("n_epochs"))
    if effective_recipe != contract["effective_recipe"]:
        raise ValueError("effective UMAP recipe differs from the reviewed runtime contract")
    diagnostic_path = Path(contract["spectral_intercept_receipt_path"])
    if sha256(diagnostic_path) != contract["spectral_intercept_receipt_sha256"]:
        raise ValueError("exact frozen spectral-call diagnostic changed")
    diagnostic = json.loads(diagnostic_path.read_text())
    expected_eigsh = contract["expected_eigsh_call"]
    if diagnostic.get("native_solver_invoked") is not False or diagnostic.get("eigsh_call") != expected_eigsh:
        raise ValueError("spectral-call diagnostic does not match the reviewed large-matrix ARPACK call")
    if any(os.environ.get(k) != "1" for k in
           ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")):
        raise ValueError("effective BLAS/OpenMP thread cap is not one")
    if os.environ.get("NUMBA_NUM_THREADS") != "4":
        raise ValueError("effective UMAP/Numba thread count must remain four")
    if os.environ.get("PYTHONFAULTHANDLER") != "1":
        raise ValueError("faulthandler must be enabled")
    return contract, build, spec, inherited, {
        "python": str(Path(sys.executable)), "sys_prefix": str(Path(sys.prefix).resolve()),
        "numpy": {"version": np.__version__, "file": str(Path(np.__file__).resolve())},
        "scipy": {"version": scipy.__version__, "file": str(Path(scipy.__file__).resolve())},
        "arpack": {"int_dtype": str(arpack._int_dtype),
                   "native_file": str(Path(arpack._arpacklib.__file__).resolve())},
        "sklearn": {"version": sklearn.__version__, "file": str(Path(sklearn.__file__).resolve())},
        "umap": {"version": umap.__version__, "file": str(Path(umap.__file__).resolve())},
        "effective_recipe": effective_recipe,
        "spectral_intercept_receipt_path": str(diagnostic_path),
        "spectral_intercept_receipt_sha256": contract["spectral_intercept_receipt_sha256"],
        "expected_eigsh_call": expected_eigsh,
    }


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] != "--contract":
        print(f"usage: {sys.executable} {Path(__file__).name} --contract CONTRACT.json FIT_SPEC.json", file=sys.stderr)
        return 2
    contract_path, fit_spec_path = Path(sys.argv[2]), Path(sys.argv[3])
    contract_doc = json.loads(contract_path.read_text())
    receipt_path = Path(contract_doc["runtime_receipt_path"])
    if receipt_path.exists():
        raise FileExistsError(f"runtime receipt already exists: {receipt_path}")
    started = time.monotonic()
    record = {"schema": "umap-scipy-ilp64-runtime-execution-v2", "status": "preflight_started",
              "contract_path": str(contract_path.resolve()), "contract_sha256": sha256(contract_path),
              "fit_spec_path": str(fit_spec_path.resolve()), "started_monotonic": started,
              "wrapper_path": str(Path(__file__).resolve()), "wrapper_sha256": sha256(Path(__file__))}
    write_json(receipt_path, record)
    try:
        contract, build, spec, inherited, imported = verify_contract(contract_path, fit_spec_path)
        record.update({"status": "runtime_verified_fit_running", "inherited_thread_environment": inherited,
                       "effective_thread_environment": {k: os.environ.get(k) for k in
                           ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")},
                       "imported_runtime": imported,
                       "build_receipt_path": contract["build_receipt_path"],
                       "build_receipt_sha256": contract["build_receipt_sha256"],
                       "fit_spec_sha256": contract["fit_spec_sha256"],
                       "effective_recipe": imported["effective_recipe"],
                       "spectral_call_binding": imported["expected_eigsh_call"],
                       "output_dir": spec["output_dir"]})
        write_json(receipt_path, record)
        sys.path.insert(0, str(Path(contract["repository_root"]).resolve()))
        sys.argv = [contract["umap_run_path"], str(fit_spec_path.resolve())]
        try:
            runpy.run_path(contract["umap_run_path"], run_name="__main__")
            code = 0
        except SystemExit as exc:
            code = int(exc.code or 0) if isinstance(exc.code, (int, type(None))) else 1
        fit_receipt = Path(spec["output_dir"]) / "receipt.json"
        record.update({"status": "complete" if code == 0 else "failed", "fit_exit_code": code,
                       "fit_receipt_path": str(fit_receipt),
                       "fit_receipt_sha256": sha256(fit_receipt) if fit_receipt.is_file() else None,
                       "elapsed_seconds": time.monotonic() - started})
        write_json(receipt_path, record)
        return code
    except BaseException as exc:
        record.update({"status": "failed", "error": repr(exc),
                       "traceback": traceback.format_exc(), "elapsed_seconds": time.monotonic() - started})
        write_json(receipt_path, record)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
