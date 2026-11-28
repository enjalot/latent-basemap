"""Strict inference-only CLI for fixed-recipe UMAP test insertion.

The adapter validates the registered fitted map and the test-specific CAGRA
search receipt before delegating to the already-qualified frozen insertion
kernel. It never calls fit_transform or reads test selectors before the grant.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False).encode()).hexdigest()


def _json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def preflight(spec: dict) -> dict:
    """Validate fit/search artifact links without opening the test query arrays."""
    required = ("dataset", "method", "dimension", "role_manifest_id",
                "role_manifest_path", "role_manifest_sha256", "fit_receipt_path",
                "fit_receipt_sha256", "fit_spec_path", "fit_spec_sha256",
                "train_coordinates_path", "train_coordinates_sha256",
                "graph_receipt_path", "graph_receipt_sha256", "search_receipt_path",
                "search_receipt_sha256", "nearest_indices_path",
                "nearest_indices_sha256", "cosine_similarities_path",
                "cosine_similarities_sha256", "projection_qualification_receipt_path",
                "projection_qualification_receipt_sha256")
    missing = [key for key in required if key not in spec]
    if missing:
        raise ValueError(f"UMAP insertion spec missing fields: {missing}")
    names = ("role_manifest_path", "fit_receipt_path", "fit_spec_path",
             "train_coordinates_path", "graph_receipt_path", "search_receipt_path",
             "nearest_indices_path", "cosine_similarities_path",
             "projection_qualification_receipt_path")
    digest_keys = {"role_manifest_path": "role_manifest_sha256",
                   "fit_receipt_path": "fit_receipt_sha256",
                   "fit_spec_path": "fit_spec_sha256",
                   "train_coordinates_path": "train_coordinates_sha256",
                   "graph_receipt_path": "graph_receipt_sha256",
                   "search_receipt_path": "search_receipt_sha256",
                   "nearest_indices_path": "nearest_indices_sha256",
                   "cosine_similarities_path": "cosine_similarities_sha256",
                   "projection_qualification_receipt_path": "projection_qualification_receipt_sha256"}
    paths = {name: Path(spec[name]).resolve() for name in names}
    for name, path in paths.items():
        if not path.is_file() or _sha(path) != spec[digest_keys[name]]:
            raise ValueError(f"gate-bound {name} path or digest mismatch")
    fit = _json(paths["fit_receipt_path"])
    cfg = _json(paths["fit_spec_path"])
    manifest = _json(paths["role_manifest_path"])
    graph = _json(paths["graph_receipt_path"])
    search = _json(paths["search_receipt_path"])
    qualification = _json(paths["projection_qualification_receipt_path"])
    method = spec["method"]
    dimension = int(spec["dimension"])
    if method not in {"U2-d", "U2-n60", "U3-d"} or dimension != (3 if method == "U3-d" else 2):
        raise ValueError("registered UMAP method and output dimension disagree")
    if fit.get("status") != "complete":
        raise ValueError("UMAP insertion requires a completed frozen fit")
    if (fit.get("method") != method
            or fit.get("parameters", {}).get("dimension") != dimension
            or int(fit.get("training_size", -1)) <= 0):
        raise ValueError("UMAP fit method, dimension, or size differs from registration")
    role_id, role_sha = spec["role_manifest_id"], spec["role_manifest_sha256"]
    dataset_fields = (spec.get("fit_dataset"), cfg.get("dataset"), fit.get("dataset"))
    if (not isinstance(spec.get("dataset"), str) or not spec["dataset"]
            or spec["dataset"] != manifest.get("dataset_id")
            or not all(isinstance(x, str) and x for x in dataset_fields)
            or len(set(dataset_fields)) != 1
            or manifest.get("manifest_id") != role_id
            or fit.get("role_manifest_id") != role_id
            or fit.get("source_manifest_id") != role_id
            or fit.get("role_manifest_sha256") != role_sha
            or cfg.get("role_manifest_id") != role_id
            or cfg.get("role_manifest_sha256") != role_sha
            or Path(cfg.get("role_manifest_path", "")).resolve() != paths["role_manifest_path"]):
        raise ValueError("fit, config, and gate do not bind the same role manifest")
    if fit.get("config_path") != str(paths["fit_spec_path"]):
        raise ValueError("UMAP fit receipt points to a different immutable config")
    if _canonical_sha(cfg) != fit.get("config_sha256"):
        raise ValueError("UMAP fit config content hash differs from completed receipt")
    from experiments.benchmark_20261019.methods import umap_source_identity
    actual_umap_source = umap_source_identity()
    if fit.get("umap_source_identity") != actual_umap_source:
        raise ValueError("installed UMAP source identity differs from the frozen fit")
    if (fit.get("graph_receipt_path") != str(paths["graph_receipt_path"])
            or fit.get("graph_receipt_sha256") != spec["graph_receipt_sha256"]
            or fit.get("graph_identity") != graph.get("role_identity")
            or cfg.get("graph_identity") != graph.get("role_identity")):
        raise ValueError("UMAP fit and qualified graph receipt differ")
    if (graph.get("status") != "complete"
            or not graph.get("exact_sample_audit", {}).get("gate", {}).get("passed")
            or graph.get("source_manifest_id") != role_id):
        raise ValueError("UMAP insertion graph is not qualified for the frozen role")
    params = fit.get("parameters", {})
    expected_negative = 60 if method == "U2-n60" else 5
    if (params.get("negative_sample_rate") != expected_negative
            or params.get("n_neighbors") != 16 or params.get("source_nonself_neighbors") != 15
            or params.get("random_state") != 42 or params.get("transform_seed") != 42):
        raise ValueError("UMAP frozen training recipe differs from registration")
    train_meta = fit.get("coordinates", {}).get("train", {})
    if (train_meta.get("path") != str(paths["train_coordinates_path"])
            or train_meta.get("sha256") != spec["train_coordinates_sha256"]
            or train_meta.get("shape") != [int(fit["training_size"]), dimension]
            or train_meta.get("dtype") != "float32"):
        raise ValueError("saved training coordinates differ from the completed fit")
    train_spec = cfg.get("roles", {}).get("train", {})
    train_ids = Path(train_spec.get("ids", "")).resolve()
    train_rows = Path(train_spec.get("store_rows", "")).resolve()
    if (not train_ids.is_file() or not train_rows.is_file()
            or int(train_spec.get("rows", -1)) != int(fit["training_size"])):
        raise ValueError("UMAP fit config does not bind the original train IDs and selectors")
    if int(spec.get("insertion_epochs", -1)) != 100 or int(spec.get("projection_batch_size", -1)) != 128:
        raise ValueError("frozen UMAP test insertion must use exactly 100 epochs and batch size 128")
    q = qualification.get("insertion_batch_permutation_qualification", {})
    if (qualification.get("status") != "complete"
            or qualification.get("projection_only") is not True
            or qualification.get("fit_receipt_path") != str(paths["fit_receipt_path"])
            or qualification.get("fit_receipt_sha256") != spec["fit_receipt_sha256"]
            or qualification.get("role_manifest_id") != role_id
            or qualification.get("role_manifest_sha256") != role_sha
            or qualification.get("method") != method
            or int(qualification.get("training_size", -1)) != int(fit["training_size"])
            or q.get("passed") is not True
            or q.get("whole_vs_chunked_bit_exact") is not True
            or q.get("whole_vs_reversed_order_bit_exact") is not True
            or int(q.get("epochs", -1)) != 100
            or int(q.get("negative_sample_rate", -1)) != expected_negative):
        raise ValueError("UMAP test insertion lacks exact registered batch/order qualification")
    context = {"method": method, "training_size": int(fit["training_size"])}
    if spec.get("test_gate_context") != context:
        raise ValueError("test gate context differs from registered UMAP cell")
    if search.get("status") != "complete" or search.get("role_manifest_id") != role_id:
        raise ValueError("test CAGRA source search is not complete for this role manifest")
    ref = search.get("reference_identity", {})
    if (ref.get("name") != "train" or ref.get("ids_path") != str(train_ids)
            or ref.get("ids_sha256") != _sha(train_ids)
            or int(ref.get("rows", -1)) != int(fit["training_size"])
            or ref.get("store_rows_sha256") != _sha(train_rows)):
        raise ValueError("source-search reference differs from the exact fitted train role")
    test_search = search.get("query_results", {}).get("test_queries", {})
    test_artifacts = test_search.get("artifacts", {})
    if (not test_search.get("exact_sample_audit", {}).get("gate", {}).get("passed")
            or test_artifacts.get("nearest_indices", {}).get("path") != str(paths["nearest_indices_path"])
            or test_artifacts.get("nearest_indices", {}).get("sha256") != spec["nearest_indices_sha256"]
            or test_artifacts.get("cosine_similarities", {}).get("path") != str(paths["cosine_similarities_path"])
            or test_artifacts.get("cosine_similarities", {}).get("sha256") != spec["cosine_similarities_sha256"]):
        raise ValueError("test query source search has not passed exact-sample qualification")
    search_config = search.get("search_config", {})
    index_params = search_config.get("index_params", {})
    if (int(index_params.get("graph_degree", -1)) != 64
            or int(index_params.get("intermediate_graph_degree", -1)) != 128
            or search_config.get("rerank") != "FP32 cosine; candidate local-row stable tie-break"):
        raise ValueError("test search receipt does not describe the registered CAGRA candidate-search path")
    return {"fit": fit, "fit_spec": cfg, "manifest": manifest,
            "graph": graph, "search": search, "context": context,
            "qualification": qualification,
            "train_ids": train_ids, "train_store_rows": train_rows}


def run(spec_path: str) -> dict:
    spec_path = Path(spec_path).resolve()
    spec = _json(spec_path)
    links = preflight(spec)
    out = Path(spec["output_dir"]).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"sealed insertion output must be empty: {out}")
    import time
    from experiments.benchmark_20261019.gated_test_inference import authorize_and_load_test_role
    from experiments.benchmark_20261019.run import _array_digest, _project_roles, _write_json

    fit_path = Path(spec["fit_receipt_path"]).resolve()
    cfg_path = Path(spec["fit_spec_path"]).resolve()
    train_path = Path(spec["train_coordinates_path"]).resolve()
    graph_path = Path(spec["graph_receipt_path"]).resolve()
    search_path = Path(spec["search_receipt_path"]).resolve()
    nearest_path = Path(spec["nearest_indices_path"]).resolve()
    cosine_path = Path(spec["cosine_similarities_path"]).resolve()
    qualification_path = Path(spec["projection_qualification_receipt_path"]).resolve()
    artifacts = {
        "fit_receipt": str(fit_path), "fit_spec": str(cfg_path),
        "train_coordinates": str(train_path), "graph_receipt": str(graph_path),
        "source_search_receipt": str(search_path),
        "nearest_indices": str(nearest_path), "cosine_similarities": str(cosine_path),
        "projection_qualification": str(qualification_path),
    }
    # Authorization verifies the manager grant and array identities before
    # either sealed query array is opened.
    authorized = authorize_and_load_test_role(spec, purpose="inference", artifacts=artifacts)
    for name, path in (("fit_receipt", fit_path), ("fit_spec", cfg_path),
                       ("train_coordinates", train_path), ("graph_receipt", graph_path),
                       ("search_receipt", search_path), ("nearest_indices", nearest_path),
                       ("cosine_similarities", cosine_path),
                       ("projection_qualification_receipt", qualification_path)):
        if _sha(path) != spec[f"{name}_sha256"]:
            raise ValueError(f"gate-bound {name} changed after grant verification")
    from experiments.benchmark_20261019.gated_umap_test_insertion import _validate_frozen_umap_links
    _validate_frozen_umap_links(
        spec=spec, fit_receipt=links["fit"], fit_spec=links["fit_spec"],
        gate_receipt=authorized["gate"], graph_receipt=links["graph"],
        graph_receipt_path=graph_path, search_receipt=links["search"],
        search_receipt_path=search_path, selector_path=authorized["selector_path"],
        ids_path=authorized["ids_path"])

    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    fit = links["fit"]
    train = np.load(train_path, mmap_mode="r", allow_pickle=False)
    dimension = int(spec["dimension"])
    train_rows = int(fit["training_size"])
    if train.dtype != np.float32 or train.shape != (train_rows, dimension) or not np.isfinite(train).all():
        raise ValueError("frozen training coordinates are invalid")
    train_digest = _array_digest(train)
    if train_digest != spec.get("train_coordinate_content_sha256"):
        raise ValueError("frozen training-coordinate content digest mismatch")
    train_work = np.array(train, dtype=np.float32, copy=True, order="C")
    nearest = np.load(nearest_path, mmap_mode="r", allow_pickle=False)
    cosine = np.load(cosine_path, mmap_mode="r", allow_pickle=False)
    if (nearest.ndim != 2 or nearest.shape != (len(authorized["ids"]), 15)
            or cosine.shape != nearest.shape or nearest.dtype.kind not in "iu"
            or np.any(nearest < 0) or np.any(nearest >= train_rows)
            or not np.isfinite(cosine).all()):
        raise ValueError("test CAGRA neighbors are invalid or misaligned")
    del nearest, cosine
    query_role = {"name": "test_queries", "manifest_role": "test_queries",
                  "rows": len(authorized["ids"]), "ids": str(authorized["ids_path"]),
                  "store_rows": str(authorized["selector_path"])}
    projections = {"test_queries": {
        "nearest_indices": str(nearest_path), "cosine_similarities": str(cosine_path),
        "search_receipt_path": str(search_path),
        "search_receipt_sha256": spec["search_receipt_sha256"],
        "search_index": links["search"].get("search_config", {}),
        "seed": int(fit["parameters"]["transform_seed"]), "epochs": 100,
    }}
    projection_result = _project_roles(
        out, train_work, projections,
        fit_negative_sample_rate=int(fit["parameters"]["negative_sample_rate"]),
        default_seed=int(fit["parameters"]["transform_seed"]), batch_size=128,
        query_threads=int(spec.get("projection_threads", 4)),
        roles={"test_queries": query_role}, role_manifest_id=spec["role_manifest_id"],
        train_identity={"ids_path": str(links["train_ids"]),
                        "ids_sha256": _sha(links["train_ids"])})
    if _array_digest(train_work) != train_digest or _array_digest(train) != train_digest:
        raise RuntimeError("frozen training coordinates changed during test insertion")
    coordinates = projection_result["roles"]["test_queries"]
    receipt = {
        "schema": "benchmark-umap-test-insertion-v2", "status": "complete",
        "purpose": "inference", "dataset": spec["dataset"],
        "fit_dataset": spec["fit_dataset"],
        "method": spec["method"], "method_id": spec.get("method_id", spec["method"]),
        "dimension": dimension, "training_size": train_rows,
        "training_rows": train_rows, "train_rows": train_rows,
        "test_gate": authorized["gate"], "source_search_test_gate": links["search"].get("test_gate"),
        "test_selector_path": str(authorized["selector_path"]),
        "test_selector_sha256": _sha(authorized["selector_path"]),
        "test_ids_path": str(authorized["ids_path"]),
        "test_ids_sha256": _sha(authorized["ids_path"]),
        "fit_receipt_path": str(fit_path), "fit_receipt_sha256": spec["fit_receipt_sha256"],
        "fit_spec_path": str(cfg_path), "fit_spec_sha256": spec["fit_spec_sha256"],
        "graph_receipt_path": str(graph_path), "graph_receipt_sha256": spec["graph_receipt_sha256"],
        "source_search_receipt_path": str(search_path),
        "source_search_receipt_sha256": spec["search_receipt_sha256"],
        "projection_qualification_receipt_path": str(qualification_path),
        "projection_qualification_receipt_sha256": spec["projection_qualification_receipt_sha256"],
        "train_coordinates": {"path": str(train_path),
                              "sha256": spec["train_coordinates_sha256"],
                              "content_sha256": train_digest,
                              "unchanged_after_insertion": True},
        "projection_roles": projection_result["roles"],
        "inference_roles": {"test_queries": {
            "coordinates": coordinates, "ids_path": str(authorized["ids_path"]),
            "ids_sha256": _sha(authorized["ids_path"]), "rows": len(authorized["ids"])}},
        "batch_permutation_qualification": projection_result["batch_permutation_qualification"],
        "umap_source_identity": fit["umap_source_identity"],
        "elapsed_seconds": time.monotonic() - started,
        "full_fit_search_and_batch_order_qualification_verified_before_test_role_load": True,
    }
    _write_json(out / "receipt.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    parser.add_argument("--preflight-only", action="store_true",
                        help="validate public fit/search links without opening sealed roles")
    args = parser.parse_args()
    spec = _json(Path(args.spec).resolve())
    if args.preflight_only:
        result = preflight(spec)
        print(json.dumps({"status": "preflight_passed", "method": spec["method"],
                          "training_size": result["context"]["training_size"]}, sort_keys=True))
        return 0
    result = run(args.spec)
    print(json.dumps({k: result.get(k) for k in
                      ("status", "method", "training_size", "elapsed_seconds", "error")}, sort_keys=True))
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
