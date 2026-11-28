"""Diagnostic wrapper for a frozen UMAP fit with BLAS capped through threadpoolctl.

This does not alter the fit configuration beyond its output directory. It records
runtime threadpool and source identities around the existing benchmark run.py.
"""
from __future__ import annotations

import faulthandler
import hashlib
import json
import os
from pathlib import Path
import sys
import time

faulthandler.enable()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: umap_blas_limited_runner.py CONFIG.json DIAGNOSTIC_RECEIPT.json")
    config_path = Path(sys.argv[1]).resolve()
    diagnostic_path = Path(sys.argv[2]).resolve()

    # Load BLAS-bearing libraries before applying threadpoolctl; scheduler env is
    # pinned to four threads, while this diagnostic changes only BLAS to one.
    import numpy
    import scipy
    import umap
    import threadpoolctl

    pools_before = threadpoolctl.threadpool_info()
    limiter = threadpoolctl.threadpool_limits(limits=1, user_api="blas")
    pools_limited = threadpoolctl.threadpool_info()
    if any(pool.get("user_api") == "blas" and pool.get("num_threads") != 1
           for pool in pools_limited):
        raise RuntimeError(f"threadpoolctl did not limit all BLAS pools: {pools_limited}")

    repo = Path("/home/enjalot/code/latent-basemap")
    run_path = repo / "experiments/benchmark_20261019/run.py"
    methods_path = repo / "experiments/benchmark_20261019/methods.py"
    umap_module_path = Path(umap.__file__).resolve().parent / "umap_.py"
    cfg = json.loads(config_path.read_text())
    output_dir = Path(cfg["output_dir"]).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"diagnostic output directory is not empty: {output_dir}")

    receipt = {
        "schema": "umap-blas-limited-diagnostic-v1",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config_path": str(config_path),
        "config_sha256": sha(config_path),
        "failed_job_receipt_path": "/data2/latent-basemap-research/benchmark-20261019/jobs/openalex-denseon-2m-09c1a61a-U2-d/receipt.json",
        "failed_job_receipt_sha256": "",
        "failed_job_spec_path": "/data2/latent-basemap-research/benchmark-20261019/jobs/openalex-denseon-2m-09c1a61a-U2-d/spec.json",
        "failed_job_spec_sha256": "",
        "wrapper_path": str(Path(__file__).resolve()),
        "wrapper_sha256": sha(Path(__file__).resolve()),
        "run_py_path": str(run_path),
        "run_py_sha256": sha(run_path),
        "methods_py_path": str(methods_path),
        "methods_py_sha256": sha(methods_path),
        "umap_module_path": str(umap_module_path),
        "umap_module_sha256": sha(umap_module_path),
        "versions": {"numpy": numpy.__version__, "scipy": scipy.__version__,
                      "umap": umap.__version__},
        "scheduler_environment": {k: os.environ.get(k) for k in
                                   ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                    "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")},
        "blas_threadpools_limited_to": 1,
        "threadpools_after_import_before_limit": pools_before,
        "threadpools_during_run": pools_limited,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "output_dir": str(output_dir),
        "fit_config_diff_policy": "output_dir and verbose logging only; all recipe/input/role fields frozen",
    }
    failed = Path(receipt["failed_job_receipt_path"])
    if not failed.is_file():
        raise FileNotFoundError(failed)
    receipt["failed_job_receipt_sha256"] = sha(failed)
    failed_spec = Path(receipt["failed_job_spec_path"])
    if not failed_spec.is_file():
        raise FileNotFoundError(failed_spec)
    receipt["failed_job_spec_sha256"] = sha(failed_spec)
    write(diagnostic_path, receipt)

    sys.path.insert(0, str(repo))
    from experiments.benchmark_20261019.run import run, _write_json

    started = time.monotonic()
    result = run(str(config_path))
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "receipt.json", result)
    receipt.update({
        "status": result.get("status", "unknown"),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wrapper_elapsed_seconds": time.monotonic() - started,
        "fit_elapsed_seconds": result.get("fit_seconds"),
        "run_elapsed_seconds": result.get("elapsed_seconds"),
        "fit_receipt_path": str(output_dir / "receipt.json"),
        "fit_receipt_sha256": sha(output_dir / "receipt.json"),
        "error": result.get("error"),
        "threadpools_after_run": threadpoolctl.threadpool_info(),
    })
    write(diagnostic_path, receipt)
    print(json.dumps({k: receipt.get(k) for k in
                      ("status", "wrapper_elapsed_seconds", "fit_elapsed_seconds", "error")},
                     sort_keys=True), flush=True)
    limiter.unregister()
    return 0 if receipt["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
