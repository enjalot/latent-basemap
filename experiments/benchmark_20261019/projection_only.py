"""Frozen UMAP insertion against an already-fitted, receipt-bound reducer.

This runner deliberately has no UMAP fit call.  It verifies the immutable fit
artifacts and role contract from a completed fit receipt, then runs only the
qualified frozen-reference insertion path used by :mod:`run`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from methods import umap_source_identity  # noqa: E402
from run import _array_digest, _project_roles, _sha_file, _write_json  # noqa: E402


def _json_sha(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def run(spec_path: str) -> dict[str, object]:
    spec_file = Path(spec_path).resolve()
    spec = json.loads(spec_file.read_text())
    output = Path(spec["output_dir"]).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "receipt.json"
    started = time.monotonic()
    try:
        identity = umap_source_identity()
        if identity.get("version") != "0.6.0":
            raise RuntimeError(f"expected umap-learn 0.6.0, got {identity.get('version')}")

        fit_receipt_path = Path(spec["fit_receipt_path"]).resolve()
        if _sha_file(fit_receipt_path) != spec["fit_receipt_sha256"]:
            raise ValueError("fit receipt SHA mismatch")
        fit_receipt = json.loads(fit_receipt_path.read_text())
        if fit_receipt.get("status") != "complete":
            raise ValueError("projection-only requires a completed fit receipt")
        fit_spec_path = Path(fit_receipt["config_path"]).resolve()
        if _sha_file(fit_spec_path) != spec["fit_spec_file_sha256"]:
            raise ValueError("fit specification file changed")
        fit_spec = json.loads(fit_spec_path.read_text())
        if _json_sha(fit_spec) != fit_receipt.get("config_sha256"):
            raise ValueError("fit receipt does not bind the current fit specification")
        if fit_receipt.get("config_path") != str(fit_spec_path):
            raise ValueError("fit receipt points at a different fit specification")

        # The projection spec carries the exact graph, role, and vector
        # references used by the original fit; validate them again before any
        # saved coordinates are loaded.
        from native_fit import audit_spec_contract, validate_graph_role_binding
        role_contract = audit_spec_contract(fit_spec)
        if (fit_receipt.get("role_manifest_id") != fit_spec.get("role_manifest_id")
                or fit_receipt.get("role_manifest_sha256") != fit_spec.get("role_manifest_sha256")
                or fit_receipt.get("source_manifest_id") != fit_spec.get("source_manifest_id")
                or fit_receipt.get("method") != fit_spec.get("method")):
            raise ValueError("fit receipt identities differ from the bound fit specification")
        graph_receipt_path = Path(fit_spec["graph_receipt_path"]).resolve()
        if (_sha_file(graph_receipt_path) != fit_receipt.get("graph_receipt_sha256")):
            raise ValueError("fit graph receipt changed after the original fit")
        graph_receipt = json.loads(graph_receipt_path.read_text())
        validate_graph_role_binding(
            graph_receipt, role_manifest_id=fit_spec["role_manifest_id"],
            train_ids_manifest_sha256=role_contract["role_id_manifest_sha256"]["train"],
            train_store_rows_manifest_sha256=role_contract["role_store_rows_manifest_sha256"]["train"])
        if fit_receipt.get("role_contract") != role_contract:
            raise ValueError("role contract changed after the original fit")
        if fit_receipt.get("graph_identity") != fit_spec.get("graph_identity"):
            raise ValueError("fit graph identity differs from its specification")

        # All source artifacts consumed by the fit must still be the exact
        # artifacts in its receipt. The optional gathered-vector receipt
        # handles source stores that were gathered into canonical train order.
        for key, filename in (("train_vectors", "train_vectors"),
                              ("knn_indices", "knn_indices"),
                              ("knn_distances", "knn_distances")):
            path_value = (fit_spec.get("inputs", {}).get("train_vectors") if key == "train_vectors"
                          else fit_spec.get("inputs", {}).get(key))
            if not path_value:
                raise ValueError(f"fit spec is missing {key}")
            path = Path(path_value).resolve()
            artifact = fit_receipt.get("input_artifacts", {}).get(filename, {})
            if artifact.get("path") != str(path) or artifact.get("sha256") != _sha_file(path):
                # train vectors can be a gathered matrix; the fit receipt
                # already binds that exact matrix, so no separate exemption is
                # needed here.
                raise ValueError(f"fit input artifact changed: {key}")

        train_meta = fit_receipt.get("coordinates", {}).get("train", {})
        train_path = Path(train_meta.get("path", "")).resolve()
        if (not train_path.is_file() or _sha_file(train_path) != train_meta.get("sha256")
                or train_meta.get("shape") != [int(fit_receipt["training_size"]),
                                                int(fit_receipt["parameters"]["dimension"])]
                or train_meta.get("dtype") != "float32"):
            raise ValueError("saved train coordinates do not match the completed fit receipt")
        saved_train_coords = np.load(train_path, mmap_mode="r", allow_pickle=False)
        if saved_train_coords.dtype != np.float32 or not np.isfinite(saved_train_coords).all():
            raise ValueError("saved train coordinates have invalid dtype or values")
        saved_digest = _array_digest(saved_train_coords)
        if saved_digest != spec.get("train_coordinate_content_sha256"):
            raise ValueError("saved train-coordinate content hash mismatch")
        # The insertion kernel intentionally updates working arrays in place
        # while checking that the frozen reference remains unchanged. Copy the
        # small coordinate matrix so a read-only mmap is not passed to Numba.
        train_coords = np.array(saved_train_coords, dtype=np.float32, copy=True, order="C")

        projections = spec.get("projections", {})
        projection_results = _project_roles(
            output, train_coords, projections,
            fit_negative_sample_rate=int(fit_receipt["parameters"]["negative_sample_rate"]),
            default_seed=int(fit_receipt["parameters"]["transform_seed"]),
            batch_size=int(spec.get("projection_batch_size", 128)),
            query_threads=int(spec.get("projection_threads", 4)),
            roles=fit_spec["roles"], role_manifest_id=fit_spec["role_manifest_id"],
            train_identity={"ids_path": str(Path(fit_spec["roles"]["train"]["ids"]).resolve()),
                            "ids_sha256": _sha_file(Path(fit_spec["roles"]["train"]["ids"]))})
        if _array_digest(train_coords) != saved_digest or _array_digest(saved_train_coords) != saved_digest:
            raise AssertionError("frozen insertion modified the saved training coordinates")
        receipt = {
            "status": "complete", "dataset": fit_receipt["dataset"],
            "method": fit_receipt["method"], "dimension": fit_receipt["parameters"]["dimension"],
            "training_size": fit_receipt["training_size"],
            "fit_receipt_path": str(fit_receipt_path),
            "fit_receipt_sha256": spec["fit_receipt_sha256"],
            "fit_spec_path": str(fit_spec_path),
            "fit_spec_file_sha256": spec["fit_spec_file_sha256"],
            "fit_config_sha256": fit_receipt["config_sha256"],
            "source_manifest_id": fit_receipt["source_manifest_id"],
            "role_manifest_id": fit_receipt["role_manifest_id"],
            "role_manifest_sha256": fit_receipt["role_manifest_sha256"],
            "graph_receipt_path": str(graph_receipt_path),
            "graph_receipt_sha256": fit_receipt["graph_receipt_sha256"],
            "saved_train_coordinates": {**train_meta,
                                        "content_sha256": saved_digest,
                                        "unchanged_after_insertion": True},
            "umap_source_identity": identity,
            "projection_roles": projection_results["roles"],
            "insertion_batch_permutation_qualification": projection_results["batch_permutation_qualification"],
            "projection_only": True,
            "elapsed_seconds": time.monotonic() - started,
            "resource": {"max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                         "cpu_seconds_user": resource.getrusage(resource.RUSAGE_SELF).ru_utime,
                         "cpu_seconds_system": resource.getrusage(resource.RUSAGE_SELF).ru_stime,
                         "cpu_threads_requested": int(spec.get("projection_threads", 4))},
        }
        _write_json(receipt_path, receipt)
        return receipt
    except BaseException as exc:
        result = {"status": "failed", "output_dir": str(output),
                  "error": repr(exc), "traceback": traceback.format_exc(),
                  "elapsed_seconds": time.monotonic() - started}
        _write_json(receipt_path, result)
        return result


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.executable} {Path(__file__).name} SPEC.json", file=sys.stderr)
        return 2
    result = run(sys.argv[1])
    print(json.dumps({k: result.get(k) for k in
                      ("status", "dataset", "method", "training_size", "elapsed_seconds", "error")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
