"""Verified runtime overlay launcher for the unchanged native UMAP fitter.

The overlay supplies only SciPy 1.18 ILP64. Python, NumPy, scikit-learn,
UMAP, and the benchmark fitter remain from the frozen base environment.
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
    if contract.get("schema") != "umap-ilp64-runtime-contract-v1":
        raise ValueError("unsupported runtime contract schema")
    if Path(sys.executable).resolve() != Path(contract["base_python"]).resolve():
        raise ValueError("runtime did not start with the exact frozen base interpreter")
    if sha256(Path(sys.executable).resolve()) != contract["base_python_sha256"]:
        raise ValueError("base interpreter bytes changed")

    build_path = Path(contract["build_receipt_path"])
    if sha256(build_path) != contract["build_receipt_sha256"]:
        raise ValueError("qualified SciPy build receipt changed")
    build = json.loads(build_path.read_text())
    if build.get("schema") != "scipy118-ilp64-mkl-native-build-v2" or build.get("status") != "complete":
        raise ValueError("bound build receipt is not a complete qualified build")

    # Verify every installed file in the two immutable runtime trees. This
    # catches accidental overlay edits and changes to any base SciPy/sklearn/
    # UMAP dependency before importing the fitter.
    overlay = Path(build["overlay_path"])
    for rel, expected in build["overlay_files"].items():
        file = overlay / rel
        if not file.is_file() or sha256(file) != expected:
            raise ValueError(f"qualified SciPy overlay file changed: {rel}")
    base_files = build["original_runtime"]["module_file_hashes_after"]
    if not build["original_runtime"].get("hashes_unchanged"):
        raise ValueError("build receipt does not attest unchanged base runtime")
    if canonical_sha(base_files) != contract["baseline_runtime_fingerprint_sha256"]:
        raise ValueError("runtime contract baseline fingerprint differs from the build receipt")
    for name, expected in base_files.items():
        file = Path(name)
        if not file.is_file() or sha256(file) != expected:
            raise ValueError(f"frozen base runtime file changed: {name}")

    # Bind and verify every linked MKL library in the built SciPy runtime.
    for name, expected in build["mkl_libraries"].items():
        candidates = [Path(build["mkl_libdir"]) / name,
                      Path(build["mkl_libdir"]).resolve() / name]
        file = next((p for p in candidates if p.is_file()), None)
        if file is None or sha256(file) != expected:
            raise ValueError(f"bound MKL library changed or missing: {name}")

    overlay_s = str(overlay.resolve())
    py_path = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if not py_path or Path(py_path[0]).resolve() != overlay.resolve():
        raise ValueError("SciPy overlay must be first on PYTHONPATH")
    if Path(os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)[0]).resolve() != Path(contract["mkl_library_directory"]).resolve():
        raise ValueError("qualified MKL library directory must lead LD_LIBRARY_PATH")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(key) != "1":
            raise ValueError(f"{key} must remain fixed at one BLAS/OpenMP thread")
    if os.environ.get("PYTHONFAULTHANDLER") != "1":
        raise ValueError("faulthandler must be enabled")

    # Import only after tree fingerprints have been checked.
    import numpy as np
    import scipy
    import scipy.sparse.linalg._eigen.arpack as arpack
    import sklearn
    import umap
    # The frozen UMAP interpreter intentionally lacks torch. Add the existing
    # benchmark .venv only as the last lookup path, after its frozen site-packages,
    # so it supplies torch without shadowing NumPy/SciPy/sklearn/UMAP.
    torch_site = Path(contract["torch_site_packages"]).resolve()
    if str(torch_site) not in sys.path:
        sys.path.append(str(torch_site))
    import torch

    if scipy.__version__ != "1.18.0" or not Path(scipy.__file__).resolve().is_relative_to(overlay.resolve()):
        raise ValueError("qualified SciPy overlay was not imported")
    if arpack._int_dtype != np.dtype(np.int64):
        raise ValueError("SciPy ARPACK is not using 64-bit integer arrays")
    if not Path(arpack._arpacklib.__file__).resolve().is_relative_to(overlay.resolve()):
        raise ValueError("ARPACK native extension did not load from the overlay")
    if sklearn.__version__ != "1.9.0" or not str(sklearn.__file__).startswith("/data/latent-basemap/umap06dev-env/"):
        raise ValueError("scikit-learn must remain from the frozen base runtime")
    if umap.__version__ != "0.6.0" or not str(umap.__file__).startswith("/data/latent-basemap/umap06dev-env/"):
        raise ValueError("UMAP 0.6 must remain from the frozen base runtime")
    if torch.__version__ != contract["torch_version"] or not Path(torch.__file__).resolve().is_relative_to(torch_site):
        raise ValueError("torch must come from the frozen benchmark .venv fallback")
    if str(torch_site) in sys.path[:-1]:
        raise ValueError("torch supplement must remain the final sys.path entry")
    for name, expected in contract["torch_native_libraries"].items():
        file = torch_site / "torch" / "lib" / name
        if not file.is_file() or sha256(file) != expected:
            raise ValueError(f"frozen torch native library changed or missing: {name}")

    fit_path = Path(contract["fit_spec_path"])
    if fit_spec_path.resolve() != fit_path.resolve():
        raise ValueError("fit spec path differs from the runtime contract")
    if sha256(fit_path) != contract["fit_spec_sha256"]:
        raise ValueError("frozen fit spec changed")
    fitter = Path(contract["native_fit_path"])
    if sha256(fitter) != contract["native_fit_sha256"]:
        raise ValueError("frozen native fitter changed")
    wrapper_path = Path(contract["wrapper_path"])
    if wrapper_path.resolve() != Path(__file__).resolve() or sha256(wrapper_path) != contract["wrapper_sha256"]:
        raise ValueError("runtime wrapper differs from its reviewed hash")
    spec = json.loads(fit_path.read_text())
    out_dir = Path(spec["output_dir"])
    if out_dir.exists():
        raise FileExistsError(f"fresh fit output path already exists: {out_dir}")

    imported = {
        "python": str(Path(sys.executable).resolve()),
        "numpy": {"version": np.__version__, "file": str(Path(np.__file__).resolve())},
        "scipy": {"version": scipy.__version__, "file": str(Path(scipy.__file__).resolve())},
        "arpack": {"int_dtype": str(arpack._int_dtype),
                   "native_file": str(Path(arpack._arpacklib.__file__).resolve())},
        "sklearn": {"version": sklearn.__version__, "file": str(Path(sklearn.__file__).resolve())},
        "umap": {"version": umap.__version__, "file": str(Path(umap.__file__).resolve())},
        "torch": {"version": torch.__version__, "file": str(Path(torch.__file__).resolve()),
                  "supplement_site_packages": str(torch_site),
                  "native_libraries": contract["torch_native_libraries"]},
    }
    return contract, build, imported, spec


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] != "--contract":
        print(f"usage: {sys.executable} {Path(__file__).name} --contract CONTRACT.json FIT_SPEC.json", file=sys.stderr)
        return 2
    contract_path, fit_spec_path = Path(sys.argv[2]), Path(sys.argv[3])
    contract = json.loads(contract_path.read_text())
    receipt_path = Path(contract["runtime_receipt_path"])
    if receipt_path.exists():
        raise FileExistsError(f"runtime receipt already exists: {receipt_path}")
    started = time.monotonic()
    record = {"schema": "umap-ilp64-runtime-execution-v1", "status": "preflight_started",
              "contract_path": str(contract_path.resolve()), "contract_sha256": sha256(contract_path),
              "fit_spec_path": str(fit_spec_path.resolve()), "started_monotonic": started,
              "wrapper_path": str(Path(__file__).resolve()), "wrapper_sha256": sha256(Path(__file__))}
    write_json(receipt_path, record)
    try:
        contract, build, imported, spec = verify_contract(contract_path, fit_spec_path)
        record.update({"status": "runtime_verified_fit_running", "imported_runtime": imported,
                       "build_receipt_path": contract["build_receipt_path"],
                       "build_receipt_sha256": contract["build_receipt_sha256"],
                       "fit_spec_sha256": contract["fit_spec_sha256"],
                       "output_dir": spec["output_dir"],
                       "thread_environment": {k: os.environ.get(k) for k in
                           ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}})
        write_json(receipt_path, record)
        sys.path.insert(0, str(Path(contract["repository_root"]).resolve()))
        sys.argv = [contract["native_fit_path"], str(fit_spec_path.resolve())]
        try:
            runpy.run_path(contract["native_fit_path"], run_name="__main__")
            code = 0
        except SystemExit as exc:
            code = int(exc.code or 0) if isinstance(exc.code, (int, type(None))) else 1
        fit_receipt = Path(spec["output_dir"]) / "receipt.json"
        record.update({"status": "complete" if code == 0 else "failed",
                       "fit_exit_code": code, "fit_receipt_path": str(fit_receipt),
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
