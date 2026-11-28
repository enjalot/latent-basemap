"""Frozen UMAP insertion for a test role after a distinct inference grant."""
from __future__ import annotations

import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from gated_test_inference import authorize_and_load_test_role  # noqa: E402
from methods import umap_source_identity  # noqa: E402
from run import _array_digest, _project_roles, _sha_file, _write_json  # noqa: E402


def _json_sha(value: object) -> str:
    return __import__("hashlib").sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _validate_frozen_umap_links(*, spec: dict, fit_receipt: dict, fit_spec: dict,
                                gate_receipt: dict, graph_receipt: dict,
                                graph_receipt_path: Path, search_receipt: dict,
                                search_receipt_path: Path,
                                selector_path: Path, ids_path: Path) -> None:
    """Prove fit, graph, search support, and insertion recipe are one frozen cell."""
    fit_spec_path = Path(spec["fit_spec_path"]).resolve()
    if fit_receipt.get("config_path") != str(fit_spec_path):
        raise ValueError("fit receipt points to a different fit specification")
    if _json_sha(fit_spec) != fit_receipt.get("config_sha256"):
        raise ValueError("fit specification does not match its immutable receipt hash")
    if (fit_spec.get("role_manifest_id") != spec.get("role_manifest_id")
            or fit_spec.get("role_manifest_sha256") != spec.get("role_manifest_sha256")
            or fit_receipt.get("role_manifest_id") != spec.get("role_manifest_id")
            or fit_receipt.get("role_manifest_sha256") != spec.get("role_manifest_sha256")
            or gate_receipt.get("role_manifest_sha256") != spec.get("role_manifest_sha256")):
        raise ValueError("UMAP fit and test grant do not bind the same role manifest")
    if (fit_receipt.get("graph_receipt_path") != str(graph_receipt_path.resolve())
            or fit_receipt.get("graph_receipt_sha256") != _sha_file(graph_receipt_path)):
        raise ValueError("UMAP fit used a different graph receipt")
    expected_graph_identity = graph_receipt.get("role_identity")
    if (not expected_graph_identity
            or fit_receipt.get("graph_identity") != expected_graph_identity
            or fit_spec.get("graph_identity") != expected_graph_identity):
        raise ValueError("UMAP fit graph identity differs from the qualified train graph")
    if graph_receipt.get("status") != "complete" or not graph_receipt.get("exact_sample_audit", {}).get("gate", {}).get("passed"):
        raise ValueError("sealed insertion requires the original qualified train graph")
    train_spec = fit_spec.get("roles", {}).get("train", {})
    train_ids = Path(train_spec.get("ids", "")).resolve()
    train_rows = int(fit_receipt.get("training_size", -1))
    if (not train_ids.is_file() or train_rows <= 0
            or int(train_spec.get("rows", -1)) != train_rows):
        raise ValueError("UMAP fit specification has no exact registered train identity")
    ref = search_receipt.get("reference_identity", {})
    if (search_receipt.get("status") != "complete"
            or search_receipt.get("role_manifest_id") != spec.get("role_manifest_id")
            or ref.get("name") != "train"
            or ref.get("ids_path") != str(train_ids)
            or ref.get("ids_sha256") != _sha_file(train_ids)
            or int(ref.get("rows", -1)) != train_rows):
        raise ValueError("source search reference does not match the fitted train IDs and size")
    train_selector = Path(train_spec.get("store_rows", "")).resolve()
    if (not train_selector.is_file()
            or ref.get("store_rows_sha256") != _sha_file(train_selector)):
        raise ValueError("source search reference does not match the fitted train source selectors")
    grouped = search_receipt.get("query_results", {}).get("test_queries", {})
    query_identity = grouped.get("query_identity", {})
    test_gate = search_receipt.get("test_gate", {})
    if (test_gate.get("purpose") != "source_search"
            or query_identity.get("ids_path") != str(ids_path.resolve())
            or query_identity.get("ids_sha256") != _sha_file(ids_path)
            or test_gate.get("test_query_selector_sha256") != gate_receipt.get("test_query_selector_sha256")
            or test_gate.get("test_query_ids_sha256") != gate_receipt.get("test_query_ids_sha256")):
        raise ValueError("source search does not bind the same authorized test IDs and selector")
    if not grouped.get("exact_sample_audit", {}).get("gate", {}).get("passed"):
        raise ValueError("test source search did not pass its exact-neighbor qualification gate")
    if (search_receipt.get("role_manifest_sha256") != spec.get("role_manifest_sha256")
            or _sha_file(search_receipt_path) != spec["search_receipt_sha256"]):
        raise ValueError("source-search receipt manifest or content hash mismatch")
    if int(spec.get("insertion_epochs", 100)) != 100:
        raise ValueError("registered frozen UMAP test insertion uses exactly 100 epochs")
    if int(spec.get("projection_batch_size", 128)) != 128:
        raise ValueError("registered frozen UMAP test insertion uses batch size 128")


def run(spec_path: str) -> dict:
    spec_file = Path(spec_path).resolve()
    spec = json.loads(spec_file.read_text())
    out = Path(spec["output_dir"]).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"sealed insertion output must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        fit_receipt_path = Path(spec["fit_receipt_path"]).resolve()
        fit_spec_path = Path(spec["fit_spec_path"]).resolve()
        train_coords_path = Path(spec["train_coordinates_path"]).resolve()
        graph_receipt_path = Path(spec["graph_receipt_path"]).resolve()
        search_receipt_path = Path(spec["search_receipt_path"]).resolve()
        nearest_path = Path(spec["nearest_indices_path"]).resolve()
        cosine_path = Path(spec["cosine_similarities_path"]).resolve()
        artifacts = {"fit_receipt": str(fit_receipt_path),
                     "fit_spec": str(fit_spec_path),
                     "train_coordinates": str(train_coords_path),
                     "graph_receipt": str(graph_receipt_path),
                     "source_search_receipt": str(search_receipt_path),
                     "nearest_indices": str(nearest_path),
                     "cosine_similarities": str(cosine_path)}

        # Gate verification also rehashes the selector and stable IDs before
        # this module opens either array or reads any test query result.
        authorized = authorize_and_load_test_role(
            spec, purpose="inference", artifacts=artifacts)
        for path, key in ((fit_receipt_path, "fit_receipt_sha256"),
                          (fit_spec_path, "fit_spec_sha256"),
                          (train_coords_path, "train_coordinates_sha256"),
                          (graph_receipt_path, "graph_receipt_sha256"),
                          (search_receipt_path, "search_receipt_sha256"),
                          (nearest_path, "nearest_indices_sha256"),
                          (cosine_path, "cosine_similarities_sha256")):
            if _sha_file(path) != spec[key]:
                raise ValueError(f"gate-bound frozen artifact changed: {path}")
        fit_receipt = json.loads(fit_receipt_path.read_text())
        fit_spec = json.loads(fit_spec_path.read_text())
        if fit_receipt.get("status") != "complete":
            raise ValueError("sealed insertion requires a completed frozen fit")
        if (fit_receipt.get("role_manifest_id") != spec["role_manifest_id"]
                or fit_receipt.get("method") != spec["method"]
                or fit_receipt.get("parameters", {}).get("dimension") != spec["dimension"]):
            raise ValueError("insertion spec does not match the frozen fit method/dimension/roles")
        expected_context = {"method": spec["method"],
                            "training_size": int(fit_receipt["training_size"])}
        if spec.get("test_gate_context") != expected_context:
            raise ValueError("test gate context differs from the frozen UMAP fit")
        graph_receipt = json.loads(graph_receipt_path.read_text())
        search_receipt = json.loads(search_receipt_path.read_text())
        _validate_frozen_umap_links(
            spec=spec, fit_receipt=fit_receipt, fit_spec=fit_spec,
            gate_receipt=authorized["gate"], graph_receipt=graph_receipt,
            graph_receipt_path=graph_receipt_path, search_receipt=search_receipt,
            search_receipt_path=search_receipt_path,
            selector_path=authorized["selector_path"], ids_path=authorized["ids_path"])

        train_meta = fit_receipt.get("coordinates", {}).get("train", {})
        if train_meta.get("path") != str(train_coords_path) or train_meta.get("sha256") != spec["train_coordinates_sha256"]:
            raise ValueError("saved train coordinates differ from the frozen fit receipt")
        train = np.load(train_coords_path, mmap_mode="r", allow_pickle=False)
        if train.dtype != np.float32 or not np.isfinite(train).all():
            raise ValueError("frozen train coordinates are invalid")
        train_digest = _array_digest(train)
        if train_digest != spec["train_coordinate_content_sha256"]:
            raise ValueError("frozen train coordinate content hash mismatch")
        train_work = np.array(train, dtype=np.float32, copy=True, order="C")
        nearest = np.load(nearest_path, mmap_mode="r", allow_pickle=False)
        cosine = np.load(cosine_path, mmap_mode="r", allow_pickle=False)
        if (nearest.shape != (len(authorized["ids"]), 15)
                or cosine.shape != nearest.shape or nearest.dtype.kind not in "iu"
                or np.any(nearest < 0) or np.any(nearest >= int(fit_receipt["training_size"]))
                or not np.isfinite(cosine).all()):
            raise ValueError("test source-search neighbors do not match the authorized query role and train support")
        del nearest, cosine
        query_role = {"name": "test_queries", "manifest_role": "test_queries",
                      "rows": len(authorized["ids"]), "ids": str(authorized["ids_path"]),
                      "store_rows": str(authorized["selector_path"])}
        projections = {"test_queries": {
            "nearest_indices": str(nearest_path),
            "cosine_similarities": str(cosine_path),
            "search_receipt_path": str(search_receipt_path),
            "search_receipt_sha256": spec["search_receipt_sha256"],
            "search_index": search_receipt.get("search_config", {}),
            "seed": int(fit_receipt["parameters"]["transform_seed"]),
            "epochs": 100,
        }}
        projection_result = _project_roles(
            out, train_work, projections,
            fit_negative_sample_rate=int(fit_receipt["parameters"]["negative_sample_rate"]),
            default_seed=int(fit_receipt["parameters"]["transform_seed"]),
            batch_size=128,
            query_threads=int(spec.get("projection_threads", 4)),
            roles={"test_queries": query_role},
            role_manifest_id=spec["role_manifest_id"],
            train_identity={"ids_path": str(Path(fit_spec["roles"]["train"]["ids"]).resolve()),
                            "ids_sha256": _sha_file(Path(fit_spec["roles"]["train"]["ids"]))})
        if _array_digest(train_work) != train_digest or _array_digest(train) != train_digest:
            raise RuntimeError("frozen reference coordinates changed during insertion")
        receipt = {
            "status": "complete", "purpose": "inference", "dataset": spec["dataset"],
            "method": spec["method"], "method_id": spec.get("method_id", spec["method"]),
            "dimension": spec["dimension"],
            "training_size": fit_receipt["training_size"],
            "training_rows": fit_receipt["training_size"],
            "train_rows": fit_receipt["training_size"],
            "test_gate": authorized["gate"],
            "source_search_test_gate": search_receipt["test_gate"],
            "test_selector_path": str(authorized["selector_path"]),
            "test_selector_sha256": _sha_file(authorized["selector_path"]),
            "test_ids_path": str(authorized["ids_path"]),
            "test_ids_sha256": _sha_file(authorized["ids_path"]),
            "fit_receipt_path": str(fit_receipt_path),
            "fit_receipt_sha256": spec["fit_receipt_sha256"],
            "train_coordinates": {**train_meta,
                                  "content_sha256": train_digest,
                                  "unchanged_after_insertion": True},
            "source_search_receipt_path": str(search_receipt_path),
            "source_search_receipt_sha256": spec["search_receipt_sha256"],
            "projection_roles": projection_result["roles"],
            "inference_roles": {"test_queries": {
                "coordinates": projection_result["roles"]["test_queries"],
                "ids_path": str(authorized["ids_path"]),
                "ids_sha256": _sha_file(authorized["ids_path"]),
                "rows": len(authorized["ids"]),
            }},
            "batch_permutation_qualification": projection_result["batch_permutation_qualification"],
            "umap_source_identity": umap_source_identity(),
            "elapsed_seconds": time.monotonic() - started,
            "resource": {"max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                         "cpu_seconds_user": resource.getrusage(resource.RUSAGE_SELF).ru_utime,
                         "cpu_seconds_system": resource.getrusage(resource.RUSAGE_SELF).ru_stime},
        }
        _write_json(out / "receipt.json", receipt)
        return receipt
    except BaseException as exc:
        failure = {"status": "failed", "error": repr(exc),
                   "elapsed_seconds": time.monotonic() - started}
        _write_json(out / "receipt.json", failure)
        return failure


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} SPEC.json")
    result = run(sys.argv[1])
    print(json.dumps({key: result.get(key) for key in
                      ("status", "dataset", "method", "training_size", "elapsed_seconds", "error")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
