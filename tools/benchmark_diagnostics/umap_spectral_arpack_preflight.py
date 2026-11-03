"""Stop immediately before UMAP's SciPy eigsh call and record dimensions.

This is a diagnostics-only run of the already frozen fit configuration. It
patches the eigsh entry point only to inspect the exact call produced by the
normal benchmark runner, then raises a private sentinel before any native
ARPACK solve or embedding is attempted.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time


class InterceptedEigsh(RuntimeError):
    pass


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: umap_spectral_arpack_preflight.py CONFIG.json RECEIPT.json")
    config_path = Path(sys.argv[1]).resolve()
    output_path = Path(sys.argv[2]).resolve()

    import numpy as np
    import scipy
    from scipy.sparse.linalg import eigsh as original_eigsh

    evidence: dict = {
        "schema": "umap-spectral-arpack-call-preflight-v1",
        "status": "starting",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config_path": str(config_path),
        "config_sha256": sha(config_path),
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "native_solver_invoked": False,
    }

    def intercept(A, k, **kwargs):
        shape = tuple(int(x) for x in A.shape)
        ncv = int(kwargs["ncv"])
        evidence["eigsh_call"] = {
            "matrix_shape": list(shape),
            "matrix_dtype": str(A.dtype),
            "matrix_format": getattr(A, "format", type(A).__name__),
            "matrix_nnz": int(A.nnz) if scipy.sparse.issparse(A) else None,
            "k": int(k),
            "ncv": ncv,
            "which": kwargs.get("which"),
            "tol": float(kwargs.get("tol", 0.0)),
            "maxiter": int(kwargs.get("maxiter", 0)),
            "v0_shape": list(np.shape(kwargs.get("v0"))),
            "n_times_ncv_elements": int(shape[0]) * ncv,
            "n_times_ncv_float64_bytes": int(shape[0]) * ncv * 8,
            "n_times_ncv_exceeds_int32_max": int(shape[0]) * ncv > (2**31 - 1),
            "source": "exact call from frozen run.py -> UMAP 0.6 spectral initialization",
        }
        raise InterceptedEigsh("intentional stop before native eigsh/ARPACK execution")

    component_observations = []
    original_cc = scipy.sparse.csgraph.connected_components

    def observe_components(graph, *args, **kwargs):
        result = original_cc(graph, *args, **kwargs)
        labels = result[1]
        sizes = np.bincount(labels) if labels is not None else np.array([], dtype=np.int64)
        component_observations.append({
            "graph_shape": list(map(int, graph.shape)),
            "graph_nnz": int(graph.nnz) if scipy.sparse.issparse(graph) else None,
            "component_count": int(result[0]),
            "largest_component_rows": int(sizes.max()) if sizes.size else None,
            "component_sizes_top10": sorted(map(int, sizes), reverse=True)[:10],
        })
        return result

    scipy.sparse.linalg.eigsh = intercept
    scipy.sparse.csgraph.connected_components = observe_components
    sys.path.insert(0, "/home/enjalot/code/latent-basemap")
    from experiments.benchmark_20261019.run import run

    start = time.monotonic()
    result = run(str(config_path))
    evidence["elapsed_seconds"] = time.monotonic() - start
    evidence["component_observations"] = component_observations
    evidence["runner_result"] = {
        "status": result.get("status"),
        "error": result.get("error"),
        "traceback": result.get("traceback"),
    }
    if not any("intentional stop" in str(result.get("error")) for _ in (0,)):
        evidence["status"] = "failed_to_intercept"
        evidence["failure"] = "Frozen runner did not reach the expected eigsh interception."
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        return 2
    evidence["status"] = "intercepted_before_native_solver"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": evidence["status"],
                      "eigsh_call": evidence.get("eigsh_call"),
                      "components": component_observations[-1:]}, sort_keys=True), flush=True)
    # Keep reference to the original callable to make the intentional no-solve
    # property explicit in the code and prevent accidental fallback.
    assert original_eigsh is not intercept
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
