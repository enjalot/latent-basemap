"""Score the registered fixed-2M projection-density panels (native receipt v4).

This adapter keeps the ordinary metrics and exact map-rank implementations
unchanged while providing explicit identity checks for the additional
``proj_4m`` prefixes. It is intentionally a library entry point until its
production input/review bundle is published.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import density_curve_truth, map_rank_tree, metrics, truth_roles
from .test_gate import require_test_gate
from .truth import array_sha256, file_sha256

FIXED_TRAINING_ROWS = 2_000_000
REFERENCE_ROLE = "proj_4m"
METHOD_DIMENSIONS = {"U2-d": 2, "U2-n60": 2, "N2": 2,
                     "U3-d": 3, "N3": 3}


def _registered_dimension(method_id: str) -> int:
    try:
        return METHOD_DIMENSIONS[method_id]
    except KeyError as exc:
        raise ValueError(f"method is not registered for density scoring: {method_id}") from exc


def _sha(path: Path) -> str:
    return file_sha256(path)


def _resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _load_truth_panel(truth_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    metadata_path = truth_dir / "truth.json"
    metadata = json.loads(metadata_path.read_text())
    arrays = {
        "offsets": np.load(truth_dir / "offsets.i64.npy", mmap_mode="r", allow_pickle=False),
        "ids": np.load(truth_dir / "ids.i64.npy", mmap_mode="r", allow_pickle=False),
        "weights": np.load(truth_dir / "weights.f64.npy", mmap_mode="r", allow_pickle=False),
        "eligible_counts": np.load(truth_dir / "eligible-counts.i64.npy", mmap_mode="r", allow_pickle=False),
        "cutoff": np.load(truth_dir / "source-cutoff.f32.npy", mmap_mode="r", allow_pickle=False),
    }
    expected_files = metadata.get("files_sha256", {})
    for name in ("offsets.i64.npy", "ids.i64.npy", "weights.f64.npy",
                 "eligible-counts.i64.npy", "source-cutoff.f32.npy"):
        path = truth_dir / name
        if expected_files.get(name) != _sha(path):
            raise ValueError(f"density truth artifact SHA mismatch: {path}")
    return metadata, arrays


def _bound_json(entry: dict[str, Any], label: str) -> tuple[Path, dict[str, Any]]:
    if not isinstance(entry, dict) or not {"path", "sha256"}.issubset(entry):
        raise ValueError(f"review bundle lacks {label} path/SHA binding")
    path = Path(entry["path"]).resolve()
    if not path.is_file() or _sha(path) != entry["sha256"]:
        raise ValueError(f"review bundle {label} binding changed")
    return path, json.loads(path.read_text())


def _fit_metadata(fit: dict[str, Any]) -> tuple[int, int, str, str, str]:
    n = fit.get("training_size", fit.get("training_rows", fit.get("rows")))
    dim = fit.get("dimension", fit.get("parameters", {}).get("dimension"))
    manifest_id = fit.get("role_manifest_id", fit.get("binding", {}).get("role_manifest_id"))
    manifest_sha = fit.get("role_manifest_sha256", fit.get("binding", {}).get("role_manifest_sha256"))
    method = fit.get("method", fit.get("binding", {}).get("method"))
    if method is None and fit.get("schema") == "openalex-native-fit-v1" and dim is not None:
        # Native fit-v1 receipts deliberately omit a method field; their
        # registered method is the N{dimension} recipe, checked again against
        # the manager-reviewed fit specification below.
        method = f"N{int(dim)}"
    if n is None or dim is None or not manifest_id or not manifest_sha or not method:
        raise ValueError("fit receipt lacks canonical model/manifest metadata")
    return int(n), int(dim), str(method), str(manifest_id), str(manifest_sha)


def _receipt_coordinate(fit: dict[str, Any], projection: dict[str, Any] | None,
                        *, kind: str, role: str) -> dict[str, str]:
    if kind == "projection":
        if not projection:
            raise ValueError("projection coordinates require a projection receipt")
        record = projection.get("projection_roles", {}).get(role)
    elif kind == "fit":
        record = fit.get("inference_roles", {}).get(role, {}).get("coordinates")
        if record is None:
            record = fit.get("coordinates", {}).get(role)
    else:
        raise ValueError(f"unsupported coordinate receipt kind: {kind}")
    if not isinstance(record, dict) or not {"path", "sha256"}.issubset(record):
        raise ValueError(f"model receipt has no {kind} coordinate record for {role}")
    path = Path(record["path"]).resolve()
    if not path.is_file():
        raise ValueError(f"model receipt coordinate file is missing: {role}")
    return {"path": str(path), "sha256": record["sha256"]}


def _validate_coordinate_receipt(receipt_path: Path, receipt: dict[str, Any], *,
                                 method_id: str, training_rows: int,
                                 dimension: int, review_binding: dict[str, Any]) -> None:
    """Validate the selected coordinate producer, including native fit-v1.

    Native fit-v1 records intentionally carry rows/dimension and a registered
    N{dimension} spec, rather than the generic method/training_size fields.
    The input bundle has already passed ``_validate_review_bundle``; here we
    additionally require the selected receipt to be that exact reviewed fit
    (and therefore its accepted native binding), with matching derived values.
    """
    if receipt.get("schema") == "openalex-native-fit-v1":
        fit_binding = review_binding.get("fit_receipt")
        if (not isinstance(fit_binding, dict)
                or receipt_path.resolve() != Path(fit_binding.get("path", "")).resolve()
                or _sha(receipt_path) != fit_binding.get("sha256")
                or receipt.get("status") != "complete"):
            raise ValueError("native coordinate receipt is not the exact reviewed fit receipt")
        n, dim, method, _, _ = _fit_metadata(receipt)
        if n != training_rows or dim != dimension or method != method_id:
            raise ValueError("native coordinate receipt method, rows, or dimension differ")
        spec_binding = review_binding.get("fit_spec")
        if not isinstance(spec_binding, dict):
            raise ValueError("native coordinate receipt lacks its reviewed fit specification")
        spec_path = Path(spec_binding.get("path", "")).resolve()
        if not spec_path.is_file() or _sha(spec_path) != spec_binding.get("sha256"):
            raise ValueError("native coordinate fit specification binding changed")
        spec = json.loads(spec_path.read_text())
        if (not str(spec.get("dataset", "")).endswith(f"-{method_id}")
                or int(spec.get("dimension", -1)) != dimension
                or int(receipt.get("rows", -1)) != training_rows):
            raise ValueError("native fit specification does not bind the selected model recipe")
        return
    if (receipt.get("status") != "complete"
            or receipt.get("method", receipt.get("recipe_id")) != method_id
            or int(receipt.get("training_size", receipt.get("training_rows", -1)))
            != training_rows):
        raise ValueError("coordinate receipt is incomplete or bound to another method/model")


def _role_alias(fit_spec: dict[str, Any], manifest_path: Path,
                manifest: dict[str, Any], role: str) -> str:
    """Resolve fit-run aliases (usually `projection`) through exact selectors."""
    ids_section = manifest["role_id_arrays"]
    rows_section = manifest["role_arrays"]
    expected_ids = _resolve(manifest_path.parent, ids_section[role])
    expected_rows = _resolve(manifest_path.parent, rows_section[role])
    matches = []
    for alias, record in fit_spec.get("roles", {}).items():
        if record.get("manifest_role", alias) != role:
            continue
        if (int(record.get("rows", -1)) != int(manifest["role_sizes"][role])
                or Path(record.get("ids", "")).resolve() != expected_ids
                or Path(record.get("store_rows", "")).resolve() != expected_rows):
            raise ValueError(f"fit role alias does not bind the audited {role} selector/IDs")
        matches.append(alias)
    if len(matches) != 1:
        raise ValueError(f"fit spec must map exactly one alias to manifest role {role}")
    return matches[0]


def _validate_review_bundle(review_bundle_path: Path, *, manifest_path: Path,
                            manifest: dict[str, Any], audit_path: Path,
                            audit: dict[str, Any], training_rows: int,
                            method_id: str, query_role: str,
                            dimension: int = 2) -> dict[str, Any]:
    bundle = json.loads(review_bundle_path.read_text())
    if (bundle.get("schema") != "benchmark-density-score-input-bundle-v1"
            or bundle.get("status") != "passed" or bundle.get("failures")
            or bundle.get("dataset_id") != manifest["dataset_id"]
            or bundle.get("manifest_id") != manifest["manifest_id"]
            or bundle.get("manifest") != {"path": str(manifest_path), "sha256": _sha(manifest_path)}
            or bundle.get("training_rows") != training_rows
            or bundle.get("method_id") != method_id or bundle.get("dimension") != dimension):
        raise ValueError("accepted density input bundle does not match the exact 2M comparison")
    fit_path, fit = _bound_json(bundle.get("fit_receipt"), "fit receipt")
    fit_review_path, fit_review = _bound_json(bundle.get("fit_review"), "fit review")
    coord_review_path, coord_review = _bound_json(bundle.get("coordinate_review"), "coordinate review")
    fit_spec_entry = fit_review.get("fit_spec")
    if not isinstance(fit_spec_entry, dict):
        raise ValueError("accepted fit review must bind the exact fit specification")
    fit_spec_path = Path(fit_spec_entry.get("path", "")).resolve()
    native_fit = fit.get("schema") == "openalex-native-fit-v1"
    if (not fit_spec_path.is_file() or _sha(fit_spec_path) != fit_spec_entry.get("sha256")
            or (not native_fit and fit.get("config_path") != str(fit_spec_path))):
        raise ValueError("fit receipt and manager review do not bind one immutable fit spec")
    fit_spec = json.loads(fit_spec_path.read_text())
    projection_entry = bundle.get("projection_receipt")
    projection_path = projection = None
    if projection_entry is not None:
        projection_path, projection = _bound_json(projection_entry, "projection receipt")
    n, fitted_dim, fit_method, fit_manifest_id, fit_manifest_sha = _fit_metadata(fit)
    if (fit.get("status") != "complete" or n != training_rows or fitted_dim != dimension
            or fit_method != method_id or fit_manifest_id != manifest["manifest_id"]
            or fit_manifest_sha != _sha(manifest_path)):
        raise ValueError("fit receipt does not bind the exact model and role manifest")
    fit_dataset = fit.get("dataset")
    if (not fit_dataset or fit_spec.get("dataset") != fit_dataset
            or fit.get("role_manifest_id") != manifest["manifest_id"]
            or fit.get("role_manifest_sha256") != _sha(manifest_path)
            or fit_spec.get("role_manifest_id") != manifest["manifest_id"]
            or fit_spec.get("role_manifest_sha256") != _sha(manifest_path)
            or Path(fit_spec.get("role_manifest_path", "")).resolve() != manifest_path):
        raise ValueError("fit receipt/spec do not bind the audited role manifest")
    if method_id.startswith("U"):
        # The canonical UMAP fit receipt has no schema tag, but is uniquely
        # identified by its actual 0.6 source identity and graph binding.
        if (fit.get("umap_source_identity", {}).get("version") != "0.6.0"
                or not fit.get("graph_receipt_path") or not fit.get("graph_receipt_sha256")
                or not isinstance(fit.get("coordinates"), dict)):
            raise ValueError("fit receipt is not a canonical frozen UMAP fit receipt")
    elif fit.get("schema") not in {"openalex-native-fit-v1",
                                    "parametric-umap-champion-fit-v1"}:
        raise ValueError("fit receipt schema is not a registered native/parametric receipt")
    accepted_schemas = {"benchmark-manager-umap-fit-review-v1",
                        "benchmark-native-fit-manager-review-v1",
                        "benchmark-parametric-fit-manager-review-v1"}
    expected_review_schema = ("benchmark-manager-umap-fit-review-v1" if method_id.startswith("U")
                              else {"openalex-native-fit-v1": "benchmark-native-fit-manager-review-v1",
                                    "parametric-umap-champion-fit-v1":
                                        "benchmark-parametric-fit-manager-review-v1"}.get(fit.get("schema")))
    if (fit_review.get("schema") not in accepted_schemas
            or fit_review.get("schema") != expected_review_schema
            or fit_review.get("status") != "passed" or fit_review.get("failures")
            or (fit_review.get("sealed_test_values_read") is not False
                and fit_review.get("test_queries_opened") is not False)
            or fit_review.get("fit_receipt") != {"path": str(fit_path),
                                                  "sha256": bundle["fit_receipt"]["sha256"]}
            or fit_review.get("role_audit") != {"path": str(audit_path), "sha256": _sha(audit_path)}):
        raise ValueError("fit review does not accept this exact fit and role audit")
    if method_id.startswith("U") and (
            fit_review.get("dataset") != manifest["dataset_id"]
            or fit_review.get("method") != method_id
            or int(fit_review.get("training_size", -1)) != training_rows
            or int(fit_review.get("dimension", -1)) != dimension):
        raise ValueError("UMAP fit review does not bind exact dataset/method/size/dimension")
    if native_fit:
        if (fit.get("dataset") != fit_spec.get("dataset")
                or not str(fit_spec.get("dataset", "")).endswith(f"-{method_id}")
                or fit_spec.get("dimension") != dimension
                or fit_review.get("schema") != "benchmark-native-fit-manager-review-v1"
                or fit_review.get("expected_updates") != fit.get("target_updates")
                or not fit_review.get("model_matches_terminal_checkpoint")
                or fit_review.get("saved_model_state_sha256") != fit.get("model_state_sha256")):
            raise ValueError("native fit spec/review does not bind the exact method and terminal model")
        binding_path = fit_path.parent / "fit_binding.json"
        if not binding_path.is_file():
            raise ValueError("native fit binding file is missing")
        binding = json.loads(binding_path.read_text())
        canonical_binding_sha = hashlib.sha256(json.dumps(
            binding, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if (fit.get("binding_sha256") != canonical_binding_sha
                or fit_review.get("binding_sha256") != canonical_binding_sha
                or binding.get("role_manifest_path") != str(manifest_path)
                or binding.get("role_manifest_id") != manifest["manifest_id"]
                or binding.get("role_manifest_sha256") != _sha(manifest_path)
                or binding.get("rows") != training_rows
                or binding.get("dimension") != dimension):
            raise ValueError("native fit binding does not match the reviewed model and manifest")
        if (_sha(Path(fit["model_path"])) != fit.get("model_sha256")
                or _sha(Path(fit["checkpoint_path"])) != fit.get("checkpoint_sha256")):
            raise ValueError("native model/checkpoint bytes differ from the fit receipt")
    elif (fit_review.get("dataset") != manifest["dataset_id"]
            or fit_spec.get("method") != method_id
            or int(fit_spec.get("dimension", fit_spec.get("parameters", {}).get("dimension", -1)))
            != dimension):
        raise ValueError("fit review/spec canonical dataset, method, or dimension differs from the model")
    checked_files = fit_review.get("checked_files", {})
    if native_fit:
        checked_by_path = {str(Path(item["path"]).resolve()): item.get("sha256")
                           for item in checked_files
                           if isinstance(checked_files, list) and isinstance(item, dict)
                           and "path" in item}
        if (checked_by_path.get(str(manifest_path)) != _sha(manifest_path)
                or checked_by_path.get(str(Path(fit["model_path"]).resolve())) != fit.get("model_sha256")
                or checked_by_path.get(str(Path(fit["checkpoint_path"]).resolve())) != fit.get("checkpoint_sha256")):
            raise ValueError("native fit review checked-files list lacks exact model/manifest artifacts")
    elif not (isinstance(checked_files, dict)
              and checked_files.get(str(manifest_path)) == _sha(manifest_path)):
        raise ValueError("fit review does not bind the current role manifest")
    if method_id.startswith("U"):
        if not projection or projection.get("projection_only") is not True:
            raise ValueError("UMAP scoring requires its frozen projection receipt")
        if (Path(projection.get("fit_receipt_path", "")).resolve() != fit_path
                or projection.get("dataset") != fit_dataset
                or projection.get("fit_receipt_sha256") != bundle["fit_receipt"]["sha256"]
                or projection.get("role_manifest_id") != manifest["manifest_id"]
                or projection.get("role_manifest_sha256") != _sha(manifest_path)
                or int(projection.get("training_size", -1)) != training_rows
                or int(projection.get("dimension", -1)) != dimension
                or projection.get("method") != method_id):
            raise ValueError("projection receipt is not linked to this accepted fit")
        query_kind = projection_kind = "projection"
    else:
        if projection is not None:
            raise ValueError("native score coordinates must come from its fit receipt")
        query_kind = projection_kind = "fit"
    query_inference_path = query_inference = query_inference_gate_path = None
    query_alias = query_role
    if query_role != "test_queries":
        query_alias = _role_alias(fit_spec, manifest_path, manifest, query_role)
        query_coordinate = _receipt_coordinate(fit, projection, kind=query_kind, role=query_alias)
    else:
        query_inference_path, query_inference = _bound_json(
            bundle.get("test_inference_receipt"), "test inference receipt")
        inference = query_inference.get("inference_roles", {}).get("test_queries", {})
        query_coordinate = inference.get("coordinates")
        inference_gate = query_inference.get("test_gate")
        if not isinstance(inference_gate, dict):
            raise ValueError("test inference receipt lacks its original inference gate binding")
        inference_gate_path = Path(inference_gate.get("path", "")).resolve()
        if (not inference_gate_path.is_file()
                or _sha(inference_gate_path) != inference_gate.get("sha256")):
            raise ValueError("test inference gate file binding changed")
        inference_gate_data = json.loads(inference_gate_path.read_text())
        inference_grants = [grant for grant in inference_gate_data.get("grants", [])
                            if grant.get("id") == inference_gate.get("grant_id")]
        expected_inference_context = {"method": method_id,
                                      "training_size": FIXED_TRAINING_ROWS}
        inference_grant = inference_grants[0] if len(inference_grants) == 1 else {}
        manifest_binding = inference_grant.get("role_manifest", {})
        gate_selector = inference_grant.get("query_selector", {})
        gate_ids = inference_grant.get("query_ids", {})
        expected_test_selector = _resolve(
            manifest_path.parent, manifest["role_arrays"]["test_queries"])
        expected_test_ids = _resolve(
            manifest_path.parent, manifest["role_id_arrays"]["test_queries"])
        if (inference_gate_data.get("schema") != "benchmark-sealed-test-gate-v1"
                or inference_gate_data.get("status") != "authorized"
                or inference_gate_data.get("issued_by") != "/root"
                or inference_gate_data.get("stage") != "frozen_evaluation"
                or len(inference_grants) != 1
                or inference_grant.get("purpose") != "inference"
                or inference_grant.get("dataset") != manifest["dataset_id"]
                or inference_grant.get("context") != expected_inference_context
                or Path(manifest_binding.get("path", "")).resolve() != manifest_path
                or manifest_binding.get("sha256") != _sha(manifest_path)
                or inference_gate.get("purpose") != "inference"
                or inference_gate.get("dataset") != manifest["dataset_id"]
                or inference_gate.get("context") != expected_inference_context
                or inference_gate.get("role_manifest_sha256") != _sha(manifest_path)
                or inference_gate.get("test_query_selector_sha256")
                != manifest["role_array_sha256"]["test_queries"]
                or inference_gate.get("test_query_ids_sha256")
                != manifest["role_id_sha256"]["test_queries"]
                or Path(gate_selector.get("path", "")).resolve() != expected_test_selector
                or gate_selector.get("sha256") != manifest["role_array_sha256"]["test_queries"]
                or Path(gate_ids.get("path", "")).resolve() != expected_test_ids
                or gate_ids.get("sha256") != manifest["role_id_sha256"]["test_queries"]
                or inference_grant.get("role_audit") != {
                    "path": str(audit_path), "sha256": _sha(audit_path)}):
            raise ValueError("test inference receipt is not backed by its authorized inference grant")
        inference_review_binding = inference_gate_data.get("manager_input_review", {})
        inference_review_path = Path(inference_review_binding.get("path", "")).resolve()
        if (not inference_review_path.is_file()
                or _sha(inference_review_path) != inference_review_binding.get("sha256")):
            raise ValueError("test inference gate lacks its hash-bound manager input review")
        inference_review = json.loads(inference_review_path.read_text())
        if (inference_review.get("status") != "passed"
                or inference_review.get("test_values_opened") is not False
                or inference_review.get("fit_review") != bundle.get("fit_review")):
            raise ValueError("test inference input review does not bind the accepted fit review")
        if (query_inference.get("status") != "complete"
                or query_inference.get("purpose") != "inference"
                or query_inference.get("dataset") != manifest["dataset_id"]
                or query_inference.get("method", query_inference.get("method_id")) != method_id
                or int(query_inference.get("dimension", -1)) != dimension
                or int(query_inference.get("training_size", query_inference.get("training_rows", -1)))
                != training_rows
                or query_inference.get("fit_receipt_sha256") != bundle["fit_receipt"]["sha256"]
                or Path(query_inference.get("fit_receipt_path", "")).resolve() != fit_path
                or query_inference.get("test_ids_sha256", inference.get("ids_sha256"))
                != manifest["role_id_sha256"]["test_queries"]
                or Path(inference.get("ids_path", "")).resolve() != expected_test_ids
                or inference.get("ids_sha256") != manifest["role_id_sha256"]["test_queries"]
                or Path(query_inference.get("test_selector_path", "")).resolve()
                != expected_test_selector
                or query_inference.get("test_selector_sha256")
                != manifest["role_array_sha256"]["test_queries"]):
            raise ValueError("test inference receipt is not bound to this fitted model and role")
        if method_id.startswith("U") and (
                query_inference.get("schema") != "benchmark-umap-test-insertion-v2"
                or query_inference.get("fit_dataset") != fit_dataset
                or Path(query_inference.get("fit_spec_path", "")).resolve() != fit_spec_path
                or query_inference.get("fit_spec_sha256") != fit_spec_entry["sha256"]
                or Path(query_inference.get("projection_qualification_receipt_path", "")).resolve()
                != projection_path
                or query_inference.get("projection_qualification_receipt_sha256")
                != bundle["projection_receipt"]["sha256"]):
            raise ValueError("UMAP test inference does not bind the accepted fit/projection qualification")
        if not isinstance(query_coordinate, dict) or not {"path", "sha256"}.issubset(query_coordinate):
            raise ValueError("test inference receipt lacks its actual ordered query coordinates")
        query_coordinate = {"path": str(Path(query_coordinate["path"]).resolve()),
                            "sha256": query_coordinate["sha256"]}
        query_inference_gate_path = inference_gate_path
    projection_alias = _role_alias(fit_spec, manifest_path, manifest, REFERENCE_ROLE)
    actual_coordinates = {
        "query": query_coordinate,
        "projection": _receipt_coordinate(fit, projection, kind=projection_kind,
                                           role=projection_alias),
    }
    if (coord_review.get("schema") != "benchmark-manager-density-coordinate-review-v1"
            or coord_review.get("status") != "passed" or coord_review.get("failures")
            or coord_review.get("source_vectors_read") is not False
            or coord_review.get("dataset_id") != manifest["dataset_id"]
            or coord_review.get("method_id") != method_id
            or coord_review.get("training_rows") != training_rows
            or coord_review.get("manifest") != {"path": str(manifest_path), "sha256": _sha(manifest_path)}
            or coord_review.get("role_audit") != {"path": str(audit_path), "sha256": _sha(audit_path)}
            or coord_review.get("fit_receipt") != {"path": str(fit_path),
                                                    "sha256": bundle["fit_receipt"]["sha256"]}
            or (query_inference_path is not None and coord_review.get("test_inference_receipt") != {
                "path": str(query_inference_path),
                "sha256": bundle["test_inference_receipt"]["sha256"]})
            or (projection_path is not None and coord_review.get("projection_receipt") != {
                "path": str(projection_path), "sha256": bundle["projection_receipt"]["sha256"]})
            or coord_review.get("coordinates", {}).get(query_role) != actual_coordinates["query"]
            or coord_review.get("coordinates", {}).get(REFERENCE_ROLE) != actual_coordinates["projection"]):
        raise ValueError("coordinate review does not bind the actual model coordinates")
    if (coord_review.get("query_role") != query_role
            or coord_review.get("query_ids") != bundle.get("query_ids")
            or coord_review.get("projection_ids") != bundle.get("projection_ids")):
        raise ValueError("coordinate review does not bind exact role-ID artifacts")
    id_records = {"query_ids": bundle.get("query_ids"),
                  "projection_ids": bundle.get("projection_ids")}
    for label, role in (("query_ids", query_role), ("projection_ids", REFERENCE_ROLE)):
        entry = id_records[label]
        expected_path = Path(manifest["role_id_arrays"][role])
        if not expected_path.is_absolute():
            expected_path = manifest_path.parent / expected_path
        expected = {"path": str(expected_path.resolve()),
                    "sha256": manifest["role_id_sha256"][role]}
        if entry != expected:
            raise ValueError(f"review bundle {label} does not match the audited role")
    return {"path": str(review_bundle_path.resolve()), "sha256": _sha(review_bundle_path),
            "fit_receipt": {"path": str(fit_path), "sha256": bundle["fit_receipt"]["sha256"]},
            "fit_spec": {"path": str(fit_spec_path), "sha256": fit_spec_entry["sha256"]},
            "fit_review": {"path": str(fit_review_path), "sha256": bundle["fit_review"]["sha256"]},
            "projection_receipt": ({"path": str(projection_path),
                                    "sha256": bundle["projection_receipt"]["sha256"]}
                                   if projection_path is not None else None),
            "coordinate_review": {"path": str(coord_review_path),
                                  "sha256": bundle["coordinate_review"]["sha256"]},
            "test_inference_receipt": ({"path": str(query_inference_path),
                                        "sha256": bundle["test_inference_receipt"]["sha256"]}
                                       if query_inference_path is not None else None),
            "test_inference_gate": ({"path": str(query_inference_gate_path),
                                     "sha256": _sha(query_inference_gate_path)}
                                    if query_inference_gate_path is not None else None),
            "coordinates": actual_coordinates,
            "query_ids": id_records["query_ids"],
            "projection_ids": id_records["projection_ids"]}


def _test_gate_preflight(gate_specs: dict[str, dict[str, Any]] | None, *,
                         dataset_id: str, method_id: str,
                         manifest_path: Path, manifest_id: str,
                         artifact_paths: dict[str, Path]
                         ) -> dict[str, dict[str, Any]]:
    panels = [f"proj_4m_prefix_{count}" for count in
              density_curve_truth.REFERENCE_PREFIX_COUNTS]
    if not isinstance(gate_specs, dict) or set(gate_specs) != set(panels):
        raise ValueError(f"sealed density score requires the three panel gates: {panels}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("manifest_id") != manifest_id or manifest.get("dataset_id") != dataset_id:
        raise ValueError("test score gate preflight manifest identity changed")
    expected_artifacts = set(artifact_paths) | {
        "truth_offsets", "truth_ids_array", "truth_weights",
        "truth_eligible_counts", "truth_cutoff"}
    contexts = {}
    # Check all grant metadata before require_test_gate hashes any test IDs.
    for panel in panels:
        spec = gate_specs[panel]
        gate_path = Path(spec["test_gate_path"]).resolve()
        if _sha(gate_path) != spec.get("test_gate_sha256"):
            raise ValueError(f"score test gate file changed: {panel}")
        gate = json.loads(gate_path.read_text())
        grants = [g for g in gate.get("grants", []) if g.get("id") == spec.get("test_gate_grant")]
        context = {"method": method_id, "training_size": FIXED_TRAINING_ROWS,
                   "reference_panel": panel}
        declared_artifacts = grants[0].get("artifacts", {}) if len(grants) == 1 else {}
        grant = grants[0] if len(grants) == 1 else {}
        freeze = gate.get("freeze", {})
        role_manifest = grant.get("role_manifest", {})
        role_audit = grant.get("role_audit", {})
        if (gate.get("schema") != "benchmark-sealed-test-gate-v1"
                or gate.get("status") != "authorized" or gate.get("issued_by") != "/root"
                or gate.get("stage") != "frozen_evaluation"
                or gate.get("policy", {}).get("prior_sealed_roles_remain_excluded") is not True
                or gate.get("policy", {}).get("no_recipe_selection_from_test") is not True
                or gate.get("policy", {}).get("report_all_registered_completed") is not True
                or len(grants) != 1 or grant.get("purpose") != "score"
                or grant.get("dataset") != dataset_id
                or grant.get("context") != context
                or role_manifest != {"path": str(manifest_path), "sha256": _sha(manifest_path)}
                or not {"path", "sha256"}.issubset(role_audit)
                or set(declared_artifacts) != expected_artifacts):
            raise ValueError(f"score test gate has wrong purpose, context, or artifacts: {panel}")
        # Check every grant's metadata before require_test_gate hashes any
        # sealed selector or ID file.
        audit_path = Path(role_audit["path"]).resolve()
        if (not audit_path.is_file() or _sha(audit_path) != role_audit["sha256"]
                or audit_path != Path(artifact_paths.get("role_audit", audit_path)).resolve()):
            raise ValueError(f"score gate role audit binding changed: {panel}")
        freeze_path = Path(freeze.get("path", "")).resolve()
        if (not freeze_path.is_file() or _sha(freeze_path) != freeze.get("sha256")
                or json.loads(freeze_path.read_text()).get("status") != "frozen"):
            raise ValueError(f"score gate freeze binding is not valid: {panel}")
        for gate_role, section, digest_section in (
                ("query_selector", "role_arrays", "role_array_sha256"),
                ("query_ids", "role_id_arrays", "role_id_sha256")):
            bound = grant.get(gate_role, {})
            expected_path = _resolve(manifest_path.parent, manifest[section]["test_queries"])
            if (Path(bound.get("path", "")).resolve() != expected_path
                    or bound.get("sha256") != manifest[digest_section]["test_queries"]):
                raise ValueError(f"score gate {gate_role} differs from frozen role: {panel}")
        truth_dir = Path(spec.get("truth_dir", "")).resolve()
        truth_metadata_path = truth_dir / "truth.json"
        if not truth_metadata_path.is_file():
            raise ValueError(f"test gate truth metadata is missing: {panel}")
        truth_metadata = json.loads(truth_metadata_path.read_text())
        count = int(panel.rsplit("_", 1)[-1])
        if (truth_metadata.get("schema") != "benchmark-density-curve-truth-v1"
                or truth_metadata.get("dataset_id") != dataset_id
                or truth_metadata.get("manifest_id") != manifest_id
                or truth_metadata.get("query_role") != "test_queries"
                or truth_metadata.get("reference_panel") != panel
                or int(truth_metadata.get("reference_count", -1)) != count
                or truth_metadata.get("truth_is_shared_across_methods") is not True):
            raise ValueError(f"test truth metadata does not match its sealed panel: {panel}")
        contexts[panel] = context
    receipts = {}
    for panel in panels:
        spec = gate_specs[panel]
        panel_truth_dir = Path(spec["truth_dir"]).resolve()
        panel_artifacts = dict(artifact_paths)
        panel_artifacts.update({
            "truth_metadata": panel_truth_dir / "truth.json",
            "truth_offsets": panel_truth_dir / "offsets.i64.npy",
            "truth_ids_array": panel_truth_dir / "ids.i64.npy",
            "truth_weights": panel_truth_dir / "weights.f64.npy",
            "truth_eligible_counts": panel_truth_dir / "eligible-counts.i64.npy",
            "truth_cutoff": panel_truth_dir / "source-cutoff.f32.npy",
        })
        receipts[panel] = require_test_gate(
            spec, purpose="score", dataset=dataset_id,
            role_manifest_path=manifest_path, context=contexts[panel],
            artifacts={name: str(path) for name, path in panel_artifacts.items()})
    return receipts


def _check_current_panel_truth_dir(truth_dir: Path, gate_specs: dict[str, dict[str, Any]],
                                  panel: str) -> None:
    supplied = gate_specs.get(panel, {}).get("truth_dir")
    if not supplied or Path(supplied).resolve() != truth_dir.resolve():
        raise ValueError("test score truth directory differs from the current panel grant")


def _exhaustive_scalar_witnesses(query_map: np.ndarray, reference_map: np.ndarray,
                                query_ids: np.ndarray, reference_ids: np.ndarray,
                                truth: dict[str, Any], rank_result: dict[str, Any],
                                *, witness_count: int = 4) -> dict[str, Any]:
    """Independently check four full-reference queries with ordered FP64 math."""
    if witness_count <= 0 or witness_count > len(query_map):
        raise ValueError("scalar witness count must be positive and available")
    offsets = np.asarray(truth["offsets"], dtype=np.int64)
    truth_ids = np.asarray(truth["ids"], dtype=np.int64)
    order = np.argsort(np.asarray(reference_ids, dtype=np.int64), kind="stable")
    sorted_ids = np.asarray(reference_ids, dtype=np.int64)[order]
    positions = np.searchsorted(sorted_ids, truth_ids)
    if (np.any(positions >= len(sorted_ids))
            or not np.array_equal(sorted_ids[np.minimum(positions, len(sorted_ids) - 1)], truth_ids)):
        raise ValueError("truth IDs are not a subset of the exact density reference prefix")
    truth_positions = order[positions]
    sampled_queries = np.unique(np.linspace(0, len(query_map) - 1,
                                             num=witness_count, dtype=np.int64))
    checked = []
    distances = metrics._map_distance
    for q in sampled_queries:
        all_dist = distances(query_map[q], reference_map)
        lo, hi = offsets[q:q + 2]
        expected_strict = []
        expected_ties = []
        for source_pos in truth_positions[lo:hi]:
            target = all_dist[source_pos]
            expected_strict.append(int(np.count_nonzero(all_dist < target)))
            expected_ties.append(int(np.count_nonzero(all_dist == target)))
        if (not np.array_equal(rank_result["rank_strictly_closer"][lo:hi], expected_strict)
                or not np.array_equal(rank_result["rank_tie_count"][lo:hi], expected_ties)):
            raise AssertionError(f"rank backend differs from exhaustive FP64 witness query {int(q)}")
        top = np.lexsort((np.asarray(reference_ids, dtype=np.int64), all_dist))[:min(15, len(all_dist))]
        actual_top = np.asarray(rank_result["map_top15_reference_positions"][q], dtype=np.int64)
        if not np.array_equal(actual_top[:len(top)], top):
            raise AssertionError(f"map top-15 differs from exhaustive FP64 witness query {int(q)}")
        checked.append({"query_index": int(q), "query_id": int(query_ids[q]),
                        "full_reference_rows": int(len(reference_map)),
                        "truth_members_checked": int(hi - lo),
                        "top15_checked": int(len(top))})
    return {"passed": True, "method": "independent full-reference FP64 ordered scalar loop",
            "query_count": len(checked), "witnesses": checked}


def _audit_all_query_arithmetic(result: dict[str, Any], *, k: int = 15) -> dict[str, Any]:
    """Rebuild recall/coverage from saved rank intervals without scorer code."""
    offsets = np.asarray(result["truth_offsets"], dtype=np.int64)
    weights = np.asarray(result["truth_weights"], dtype=np.float64)
    strict = np.asarray(result["rank_strictly_closer"], dtype=np.int64)
    ties = np.asarray(result["rank_tie_count"], dtype=np.int64)
    actual = np.asarray(result["actual_budget"], dtype=np.int64)
    if (offsets.shape != (len(result["coverage"]) + 1,) or offsets[0] != 0
            or offsets[-1] != len(weights) or strict.shape != weights.shape
            or ties.shape != weights.shape or actual.shape[0] != len(result["coverage"])):
        raise ValueError("saved score arrays do not align for independent arithmetic reconstruction")
    recall = np.zeros_like(np.asarray(result["recall"], dtype=np.float64))
    coverage = np.zeros(len(offsets) - 1, dtype=np.float64)
    for q, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        begin, end = int(begin), int(end)
        mass = weights[begin:end]
        if not np.isclose(mass.sum(), k, atol=1e-10, rtol=0):
            raise ValueError(f"query {q} source truth mass differs from k={k}")
        active = strict[begin:end] >= 0
        if np.any(ties[begin:end][active] < 1) or np.any(ties[begin:end][~active] != 0):
            raise ValueError(f"query {q} rank intervals are malformed")
        coverage[q] = mass[active].sum() / k
        for j, budget in enumerate(actual[q]):
            credit = np.clip((int(budget) - strict[begin:end][active]) /
                             ties[begin:end][active], 0.0, 1.0)
            recall[q, j] = np.dot(mass[active], credit) / k
    checks = {
        "recall": np.max(np.abs(recall - result["recall"])),
        "coverage": np.max(np.abs(coverage - result["coverage"])),
        "excluded_mass": np.max(np.abs((1.0 - coverage) - result["excluded_mass"])),
        "eligible_but_missed": np.max(np.abs(
            (coverage[:, None] - recall) - result["eligible_but_missed"])),
    }
    if any(float(error) > 1e-12 for error in checks.values()):
        raise AssertionError(f"all-query arithmetic differs from independent reconstruction: {checks}")
    return {"status": "passed", "queries": int(len(coverage)),
            "independent_fractional_rank_membership_reconstruction": True,
            "full_source_truth_mass": int(k),
            "maximum_absolute_discrepancy": {key: float(value) for key, value in checks.items()}}


def score_density_curve_panel(
        *, manifest_path: str | Path, role_audit_path: str | Path,
        review_bundle_path: str | Path, method_id: str, training_rows: int,
        query_role: str, prefix_count: int, truth_dir: str | Path,
        cohort_receipt_path: str | Path,
        cohort_labels_path: str | Path, output_dir: str | Path,
        test_gate_specs: dict[str, dict[str, Any]] | None = None,
        tree_dense_candidate_fraction: float = 0.5,
        tree_dense_chunk_rows: int = 65536) -> dict[str, Any]:
    """Score one dev or test density panel with exact source truth and map ranks.

    Coordinate files must contain the complete query role and complete
    ``proj_4m`` role in their original role order. The exact first-N projection
    prefix is selected only after its role IDs match the truth receipt.
    """
    manifest_path = Path(manifest_path).resolve()
    audit_path = Path(role_audit_path).resolve()
    review_bundle_path = Path(review_bundle_path).resolve()
    truth_dir = Path(truth_dir).resolve()
    cohort_receipt_path = Path(cohort_receipt_path).resolve()
    cohort_labels_path = Path(cohort_labels_path).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite density score output: {output_dir}")
    if training_rows != FIXED_TRAINING_ROWS:
        raise ValueError("density score is registered only for the fixed 2M model")
    if query_role not in density_curve_truth.QUERY_ROLES:
        raise ValueError("query role must be dev_queries or test_queries")
    if prefix_count not in density_curve_truth.REFERENCE_PREFIX_COUNTS:
        raise ValueError("reference count is not one of the three registered density prefixes")
    density_curve_truth._registration()
    manifest = json.loads(manifest_path.read_text())
    truth_roles.validate_manifest(manifest, require_verified=True)
    audit = density_curve_truth._validate_role_audit(manifest_path, manifest, audit_path)
    dimension = _registered_dimension(method_id)
    review_binding = _validate_review_bundle(
        review_bundle_path, manifest_path=manifest_path, manifest=manifest,
        audit_path=audit_path, audit=audit, training_rows=training_rows,
        method_id=method_id, query_role=query_role, dimension=dimension)
    cohort_receipt = json.loads(cohort_receipt_path.read_text())
    if (cohort_receipt.get("status") != "complete"
            or cohort_receipt.get("dataset_id") != manifest["dataset_id"]
            or cohort_receipt.get("role_manifest", {}).get("manifest_id") != manifest["manifest_id"]
            or cohort_receipt.get("role_manifest", {}).get("sha256") != audit["manifest_sha256"]
            or query_role not in cohort_receipt.get("roles", {})):
        raise ValueError("cohort receipt does not bind the audited query manifest")
    cohort_entry = cohort_receipt["roles"][query_role]["dimensions"]
    label_binding = next((entry["labels"] for entry in cohort_entry.values()
                          if "labels" in entry and
                          Path(entry["labels"]["path"]).resolve() == cohort_labels_path), None)
    if label_binding is None:
        raise ValueError("cohort label array is not bound by the frozen cohort receipt")
    if manifest["role_sizes"].get("train_2m") != training_rows:
        raise ValueError("role manifest lacks the exact fitted 2M training role")
    if manifest["role_sizes"].get(REFERENCE_ROLE, 0) < density_curve_truth.REFERENCE_PREFIX_COUNTS[-1]:
        raise ValueError("role manifest lacks the complete registered proj_4m population")

    panel = f"proj_4m_prefix_{prefix_count}"
    truth_metadata_path = truth_dir / "truth.json"
    query_coordinates_path = Path(review_binding["coordinates"]["query"]["path"])
    projection_coordinates_path = Path(review_binding["coordinates"]["projection"]["path"])
    query_coordinate_ids_path = Path(review_binding["query_ids"]["path"])
    projection_coordinate_ids_path = Path(review_binding["projection_ids"]["path"])
    fit_receipt_path = Path(review_binding["fit_receipt"]["path"])
    fit_review_path = Path(review_binding["fit_review"]["path"])
    coordinate_review_path = Path(review_binding["coordinate_review"]["path"])
    projection_receipt_path = (Path(review_binding["projection_receipt"]["path"])
                               if review_binding.get("projection_receipt") else None)
    def role_path(section: str, role: str) -> Path:
        return _resolve(manifest_path.parent, manifest[section][role])

    artifact_paths = {
        "role_audit": audit_path,
        "truth_metadata": truth_metadata_path,
        "query_coordinates": query_coordinates_path,
        "query_ids": query_coordinate_ids_path,
        "projection_coordinates": projection_coordinates_path,
        "projection_ids": projection_coordinate_ids_path,
        "fit_receipt": fit_receipt_path,
        "fit_review": fit_review_path,
        "coordinate_review": coordinate_review_path,
        "cohort_receipt": cohort_receipt_path,
        "cohort_labels": cohort_labels_path,
        "review_bundle": review_bundle_path,
        "query_role_selector": role_path("role_arrays", query_role),
        "query_role_source_ids": role_path("role_id_arrays", query_role),
        "projection_role_selector": role_path("role_arrays", REFERENCE_ROLE),
        "projection_role_source_ids": role_path("role_id_arrays", REFERENCE_ROLE),
    }
    if projection_receipt_path is not None:
        artifact_paths["projection_receipt"] = projection_receipt_path
    if query_role == "test_queries":
        artifact_paths["test_inference_receipt"] = Path(
            review_binding["test_inference_receipt"]["path"])
        artifact_paths["test_inference_gate"] = Path(
            review_binding["test_inference_gate"]["path"])
        artifact_paths.update(density_curve_truth._source_gate_artifact_paths(manifest_path, manifest))
        # All three grants are required together; this also ensures a caller
        # cannot score only the most favorable sealed reference panel.
        if not isinstance(test_gate_specs, dict) or set(test_gate_specs) != {
                f"proj_4m_prefix_{count}" for count in density_curve_truth.REFERENCE_PREFIX_COUNTS}:
            raise ValueError("test scoring requires all three sealed density-panel grants")
        for gate_panel, spec in test_gate_specs.items():
            if not spec.get("truth_dir"):
                raise ValueError(f"test gate spec must bind its panel truth directory: {gate_panel}")
        _check_current_panel_truth_dir(truth_dir, test_gate_specs, panel)
        gate_receipts = _test_gate_preflight(
            test_gate_specs, dataset_id=manifest["dataset_id"], method_id=method_id,
            manifest_path=manifest_path, manifest_id=manifest["manifest_id"],
            artifact_paths=artifact_paths)
    elif test_gate_specs:
        raise ValueError("test gates are accepted only for test_queries")
    else:
        gate_receipts = {}

    # Test grants have passed before any coordinate/ID, cohort label, or truth
    # array values are read.
    if _sha(cohort_labels_path) != label_binding.get("sha256"):
        raise ValueError("cohort label array SHA differs from the frozen receipt")
    coordinate_receipt_path = (
        Path(review_binding["test_inference_receipt"]["path"])
        if query_role == "test_queries" else
        (projection_receipt_path or fit_receipt_path))
    for name, path in (("query_coordinates", query_coordinates_path),
                       ("query_ids", query_coordinate_ids_path),
                       ("projection_coordinates", projection_coordinates_path),
                       ("projection_ids", projection_coordinate_ids_path)):
        expected = review_binding["coordinates"].get(
            "query" if name.startswith("query_") else "projection") if "coordinates" in review_binding else None
        if name in {"query_coordinates", "projection_coordinates"}:
            if not expected or expected["path"] != str(path.resolve()):
                raise ValueError(f"coordinate path differs from reviewed receipt: {name}")
        elif path != query_coordinate_ids_path and path != projection_coordinate_ids_path:
            raise ValueError(f"ID path is not bound by the review bundle: {name}")
        if not path.is_file():
            raise ValueError(f"coordinate or ID artifact is missing: {path}")
        if query_role != "test_queries" and name in {"query_coordinates", "projection_coordinates"}:
            expected_sha = expected["sha256"]
            if _sha(path) != expected_sha:
                raise ValueError(f"coordinate file differs from its accepted receipt: {name}")
    query_map = np.load(query_coordinates_path, mmap_mode="r", allow_pickle=False)
    query_ids = np.load(query_coordinate_ids_path, mmap_mode="r", allow_pickle=False)
    projection_map_all = np.load(projection_coordinates_path, mmap_mode="r", allow_pickle=False)
    projection_ids_all = np.load(projection_coordinate_ids_path, mmap_mode="r", allow_pickle=False)
    coordinate_receipt = json.loads(coordinate_receipt_path.read_text())
    _validate_coordinate_receipt(
        coordinate_receipt_path, coordinate_receipt, method_id=method_id,
        training_rows=training_rows, dimension=dimension, review_binding=review_binding)
    if coordinate_receipt_path == projection_receipt_path:
        if coordinate_receipt.get("projection_only") is not True:
            raise ValueError("selected UMAP projection receipt is not projection-only")

    query_rows, role_query_ids, query_rows_path, query_ids_path = truth_roles._role_arrays(
        manifest_path, manifest, query_role)
    reference_rows, role_reference_ids, reference_rows_path, reference_ids_path = truth_roles._role_arrays(
        manifest_path, manifest, REFERENCE_ROLE)
    if (query_map.ndim != 2 or projection_map_all.ndim != 2
            or query_map.shape[1] != dimension or projection_map_all.shape[1] != dimension
            or len(query_map) != len(role_query_ids)
            or len(query_ids) != len(role_query_ids)
            or len(projection_map_all) != len(role_reference_ids)
            or len(projection_ids_all) != len(role_reference_ids)
            or not np.array_equal(query_ids, role_query_ids)
            or not np.array_equal(projection_ids_all, role_reference_ids)):
        raise ValueError("coordinate arrays do not match the complete ordered source roles")
    ref_ids = np.asarray(role_reference_ids[:prefix_count], dtype=np.int64)
    ref_rows = np.asarray(reference_rows[:prefix_count], dtype=np.int64)
    ref_map = projection_map_all[:prefix_count]

    truth_metadata, truth_arrays = _load_truth_panel(truth_dir)
    if (truth_metadata.get("schema") != "benchmark-density-curve-truth-v1"
            or truth_metadata.get("dataset_id") != manifest["dataset_id"]
            or truth_metadata.get("manifest_id") != manifest["manifest_id"]
            or truth_metadata.get("manifest_file_sha256") != audit["manifest_sha256"]
            or truth_metadata.get("query_role") != query_role
            or truth_metadata.get("reference_panel") != panel
            or int(truth_metadata.get("reference_count", -1)) != prefix_count
            or truth_metadata.get("truth_is_shared_across_methods") is not True
            or not truth_metadata.get("cuda_receipt", {}).get("global_scalar_witnesses", {}).get("passed")):
        raise ValueError("density truth panel does not match the audited query/model/prefix")
    if (truth_metadata.get("query_order_sha256") != density_curve_truth._hash_array(
                np.asarray(query_ids, dtype=np.int64))
            or truth_metadata.get("reference_prefix_selection", {}).get("stable_ids_sha256")
            != density_curve_truth._hash_array(np.asarray(role_reference_ids[:prefix_count]))
            or truth_metadata.get("reference_prefix_selection", {}).get("selector_sha256")
            != density_curve_truth._hash_array(np.asarray(reference_rows[:prefix_count]))):
        raise ValueError("truth panel query or original reference prefix identity changed")
    if (truth_metadata.get("query_role_ids_sha256") != _sha(query_ids_path)
            or truth_metadata.get("query_role_rows_sha256") != _sha(query_rows_path)
            or truth_metadata.get("reference_prefix_selection", {}).get("parent_selector_file_sha256")
            != _sha(reference_rows_path)
            or truth_metadata.get("reference_prefix_selection", {}).get("parent_stable_ids_file_sha256")
            != _sha(reference_ids_path)):
        raise ValueError("truth panel is not bound to current frozen role artifacts")

    truth = {**truth_metadata, **truth_arrays}
    rank_result = map_rank_tree.exact_map_rank_tree(
        query_map, ref_map, query_ids, ref_ids, truth, k=15,
        dense_candidate_fraction=tree_dense_candidate_fraction,
        dense_chunk_rows=tree_dense_chunk_rows)
    scalar_witnesses = _exhaustive_scalar_witnesses(
        query_map, ref_map, query_ids, ref_ids,
        {**truth_arrays, **truth_metadata}, rank_result, witness_count=4)
    truth_identity = metrics.truth_identity_sha256(truth)
    comparison_identity = {
        "dataset_id": manifest["dataset_id"], "manifest_id": manifest["manifest_id"],
        "manifest_sha256": audit["manifest_sha256"], "method": method_id,
        "method_id": method_id,
        "training_rows": training_rows, "query_role": query_role,
        "reference_role": REFERENCE_ROLE, "reference_panel": panel,
        "reference_prefix_rows": prefix_count,
        "query_ids_sha256": array_sha256(np.asarray(query_ids, dtype=np.int64)),
        "reference_ids_set_sha256": array_sha256(np.sort(ref_ids)),
        "truth_identity_sha256": truth_identity,
        "map_dimensions": int(query_map.shape[1]),
        "reference_count": int(len(ref_ids)),
        "truth_metadata_sha256": _sha(truth_metadata_path),
        "coordinate_receipt_sha256": _sha(coordinate_receipt_path),
    }
    result = metrics.score_exact(
        query_map, ref_map, query_ids, ref_ids, truth,
        budgets=metrics.PRIMARY_BUDGETS,
        scaled_fractions=metrics.SCALED_FRACTIONS, k=15,
        rank_result=rank_result, comparison_identity=comparison_identity)
    source_store, source_identity, _ = truth_roles._open_verified_source_store(
        manifest_path, manifest["source"])
    query_source_vectors = np.empty((len(query_rows), source_store.shape[1]), dtype=source_store.dtype)
    try:
        for begin in range(0, len(query_rows), 8192):
            stop = min(begin + 8192, len(query_rows))
            query_source_vectors[begin:stop] = source_store.read_rows(
                np.asarray(query_rows[begin:stop], dtype=np.int64), dtype=source_store.dtype)
            source_store.release()
        result["top15_source_distance_excess"], source_excess_receipt = metrics._top15_source_excess(
            source_store, ref_rows, query_source_vectors, result,
            truth_arrays["cutoff"], truth_metadata["source_metric"])
    finally:
        source_store.close()
    all_query_arithmetic = _audit_all_query_arithmetic(result, k=15)

    output_dir.mkdir(parents=True, exist_ok=False)
    array_files = {}
    array_artifacts = {}
    for key, value in result.items():
        if isinstance(value, np.ndarray):
            name = f"{key}.npy"
            np.save(output_dir / name, value, allow_pickle=False)
            array_files[key] = name
            array_artifacts[key] = {"path": name, "sha256": _sha(output_dir / name),
                                    "shape": list(value.shape), "dtype": value.dtype.str}
    rank_files = {}
    rank_artifacts = {}
    for key, value in rank_result.items():
        if isinstance(value, np.ndarray):
            name = f"map_rank_{key}.npy"
            np.save(output_dir / name, value, allow_pickle=False)
            rank_files[key] = name
            rank_artifacts[key] = {"path": name, "sha256": _sha(output_dir / name),
                                   "shape": list(value.shape), "dtype": value.dtype.str}
    cohort_labels = np.load(cohort_labels_path, mmap_mode="r", allow_pickle=False)
    if cohort_labels.shape != (len(query_ids),):
        raise ValueError("cohort labels must align with the selected query role")
    metric_cohort_labels = np.asarray(cohort_labels).copy()
    if metric_cohort_labels.dtype.kind in "US":
        metric_cohort_labels[metric_cohort_labels == "__missing__"] = "__unknown__"
    user_config = {
        "dataset_id": manifest["dataset_id"], "method": method_id,
        "training_rows": training_rows, "reference_panel": panel,
        "query_role": query_role, "reference_count": prefix_count,
        "role_manifest_id": manifest["manifest_id"],
        "role_manifest_sha256": audit["manifest_sha256"],
        "coordinate_review_sha256": review_binding["coordinate_review"]["sha256"],
        "query_sha256": _sha(query_coordinates_path),
        "reference_sha256": _sha(projection_coordinates_path),
    }
    from . import source_store
    code_paths = [Path(__file__).resolve(), Path(metrics.__file__).resolve(),
                  Path(map_rank_tree.__file__).resolve(), Path(source_store.__file__).resolve(),
                  Path(truth_roles.__file__).resolve()]
    input_paths = [manifest_path, audit_path, review_bundle_path, truth_metadata_path,
                   cohort_receipt_path, cohort_labels_path, query_coordinates_path,
                   query_coordinate_ids_path, projection_coordinates_path,
                   projection_coordinate_ids_path, coordinate_receipt_path,
                   fit_receipt_path, fit_review_path, coordinate_review_path,
                   query_rows_path, query_ids_path, reference_rows_path, reference_ids_path]
    if review_binding.get("test_inference_receipt"):
        input_paths.extend([Path(review_binding["test_inference_receipt"]["path"]),
                            Path(review_binding["test_inference_gate"]["path"])])
    for field in ("vector_manifest_path", "vector_receipt_path"):
        if manifest["source"].get(field):
            input_paths.append(_resolve(manifest_path.parent, manifest["source"][field]))
    source_witness = manifest.get("source_store_identity", {}).get("verification_receipt_path")
    if source_witness:
        input_paths.append(Path(source_witness).resolve())
    if projection_receipt_path is not None:
        input_paths.append(projection_receipt_path)
    truth_files = [truth_metadata_path] + [truth_dir / name for name in (
        "offsets.i64.npy", "ids.i64.npy", "weights.f64.npy",
        "eligible-counts.i64.npy", "source-cutoff.f32.npy")]
    input_hashes = {str(path): _sha(path) for path in dict.fromkeys(input_paths)}
    truth_hashes = {str(path): _sha(path) for path in truth_files}
    identity = {
        "config": {"user": user_config, "execution": {
            "map_device": "tree", "source_truth": truth_metadata.get("backend"),
            "k": 15, "budgets": list(metrics.PRIMARY_BUDGETS),
            "scaled_fractions": list(metrics.SCALED_FRACTIONS)}},
        "input_sha256": input_hashes,
        "truth_artifact_sha256": truth_hashes,
        "truth_identity": {key: truth.get(key) for key in (
            "metric", "backend", "distance_arithmetic", "tie_policy",
            "query_ids_sha256", "reference_ids_sha256", "reference_ids_set_sha256")},
        "map_rank_identity": {key: rank_result.get(key) for key in (
            "backend", "distance_arithmetic", "tie_policy", "candidate_radius_policy",
            "query_ids_sha256", "reference_ids_set_sha256")},
        "code_sha256": {str(path): _sha(path) for path in code_paths},
        "sealed_test_gate": gate_receipts.get(panel),
        "sealed_test_inference_receipt": {
            "fit_receipt": review_binding["fit_receipt"],
            "projection_receipt": review_binding.get("projection_receipt"),
            "coordinate_review": review_binding["coordinate_review"],
            "inference_receipt": review_binding.get("test_inference_receipt"),
            "inference_gate": review_binding.get("test_inference_gate")},
    }
    identity["score_identity_sha256"] = hashlib.sha256(json.dumps(
        identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    summary = {
        "schema": "benchmark-density-curve-score-v1", "status": "complete",
        "identity": identity,
        "score_identity_sha256": identity["score_identity_sha256"],
        "query_artifact_identity": {"role": query_role,
                                    "ids_sha256": array_sha256(np.asarray(query_ids, dtype=np.int64)),
                                    "coordinate_sha256": _sha(query_coordinates_path)},
        "reference_artifact_identity": {"role": REFERENCE_ROLE, "prefix_rows": prefix_count,
                                        "ids_set_sha256": array_sha256(np.sort(ref_ids)),
                                        "coordinate_sha256": _sha(projection_coordinates_path)},
        "truth_dir": str(truth_dir),
        "comparison_identity": comparison_identity,
        "review_bundle": review_binding,
        "role_audit": audit,
        "truth_panel": {"path": str(truth_dir), "metadata_sha256": _sha(truth_metadata_path),
                        "reference_count": prefix_count},
        "coordinate_receipt": {"path": str(coordinate_receipt_path),
                                "sha256": _sha(coordinate_receipt_path)},
        "source_store": source_identity,
        "map_rank_identity": {key: rank_result.get(key) for key in
                               ("backend", "distance_arithmetic", "tie_policy",
                                "candidate_radius_policy", "query_ids_sha256",
                                "reference_ids_set_sha256")},
        "source_distance_excess": source_excess_receipt,
        "scalar_witnesses": scalar_witnesses,
        "all_query_arithmetic_compatibility": all_query_arithmetic,
        "score": metrics._summary(result, k=15),
        "cohort_receipt": {"path": str(cohort_receipt_path),
                            "sha256": _sha(cohort_receipt_path),
                            "label_path": str(cohort_labels_path),
                            "label_sha256": _sha(cohort_labels_path),
                            "missing_label_normalization": "__missing__ to __unknown__ for metric unsupported status"},
        "cohorts": metrics.score_cohorts(result, metric_cohort_labels, min_queries=30),
        "test_gate": gate_receipts.get(panel), "arrays": array_files,
        "array_artifacts": array_artifacts,
        "rank_arrays": rank_files, "rank_array_artifacts": rank_artifacts,
        "budgets": list(metrics.PRIMARY_BUDGETS),
        "scaled_fractions": list(metrics.SCALED_FRACTIONS),
        "source_role_artifacts": {
            "query_rows_sha256": manifest["role_array_sha256"][query_role],
            "query_ids_sha256": manifest["role_id_sha256"][query_role],
            "reference_rows_sha256": manifest["role_array_sha256"][REFERENCE_ROLE],
            "reference_ids_sha256": manifest["role_id_sha256"][REFERENCE_ROLE],
        },
        "inputs_sha256": input_hashes,
        "test_vectors_opened": query_role == "test_queries",
    }
    summary["score_identity_sha256"] = hashlib.sha256(json.dumps(
        summary, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    (output_dir / "summary.json").write_text(json.dumps(
        summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return summary
