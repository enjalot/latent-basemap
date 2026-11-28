"""Exact source truth for the registered fixed-2M projection-density curve.

This adapter shares the checked source-store, role, CUDA truth, and sealed-test
gate primitives used by :mod:`truth_roles`. It creates one immutable truth
population per registered prefix of ``proj_4m``; it never consumes map
coordinates or selects among methods.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import truth_roles
from .schema import validate_manifest
from .test_gate import require_test_gate
from .truth import file_sha256, save_truth
from .truth_gpu import build_truth_gpu

CAMPAIGN = Path("/data2/latent-basemap-research/benchmark-20261019")
REPORTING_PATH = CAMPAIGN / "registrations/reporting-v1.json"
REPORTING_SHA256 = "59d55f7b5762fb23c07405301a9b117a3feeecada95fb55123185d7de7f3ca7c"
FIXED_TRAINING_ROWS = 2_000_000
REFERENCE_ROLE = "proj_4m"
REFERENCE_PREFIX_COUNTS = (1_000_000, 2_000_000, 4_000_000)
QUERY_ROLES = ("dev_queries", "test_queries")


def _sha(path: Path) -> str:
    return file_sha256(path)


def _hash_array(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _resolve(manifest_path: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (manifest_path.parent / path).resolve()


def _registration() -> dict[str, Any]:
    if _sha(REPORTING_PATH) != REPORTING_SHA256:
        raise ValueError("frozen reporting-v1 registration SHA changed")
    registration = json.loads(REPORTING_PATH.read_text())
    panel = registration.get("additional_density_panel", {})
    if (int(panel.get("model_training_rows", -1)) != FIXED_TRAINING_ROWS
            or panel.get("fixed_model") is not True
            or panel.get("reference_role") != REFERENCE_ROLE
            or tuple(int(x) for x in panel.get("nested_reference_counts", [])) != REFERENCE_PREFIX_COUNTS
            or panel.get("source_truth") != "recompute exactly for each reference population"):
        raise ValueError("additional density panel differs from its frozen reporting registration")
    return registration


def _validate_role_audit(manifest_path: Path, manifest: dict[str, Any],
                         audit_path: Path) -> dict[str, Any]:
    audit_path = audit_path.resolve()
    audit = json.loads(audit_path.read_text())
    manifest_sha = _sha(manifest_path)
    expected_counts = {"train_2m": FIXED_TRAINING_ROWS,
                       "dev_queries": 4_096, "test_queries": 4_096,
                       REFERENCE_ROLE: REFERENCE_PREFIX_COUNTS[-1]}
    counts = audit.get("role_counts", {})
    groups = audit.get("query_identity_groups", {})
    if (audit.get("status") != "passed" or audit.get("failures") != []
            or audit.get("manifest_id") != manifest.get("manifest_id")
            or audit.get("manifest_sha256") != manifest_sha
            or any(int(counts.get(role, -1)) != expected
                   for role, expected in expected_counts.items())
            or not audit.get("checked_sidecars")
            or any(int(groups.get(role, {}).get("components", 0)) <= 0
                   for role in QUERY_ROLES)):
        raise ValueError("independent role audit does not pass for this exact manifest")
    return {"path": str(audit_path), "sha256": _sha(audit_path),
            "manifest_id": manifest["manifest_id"], "manifest_sha256": manifest_sha}


def _role_artifact_paths(manifest_path: Path, manifest: dict[str, Any], role: str):
    rows_path = _resolve(manifest_path, manifest["role_arrays"][role])
    ids_path = _resolve(manifest_path, manifest["role_id_arrays"][role])
    return rows_path, ids_path


def _source_gate_artifact_paths(manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Path]:
    source = manifest["source"]
    artifacts = {"source_verification_receipt": _resolve(
        manifest_path, source["vector_receipt_path"])
        if source.get("vector_receipt_path") else
        _resolve(manifest_path, manifest["source_store_identity"]["verification_receipt_path"])}
    if source.get("vector_manifest_path"):
        artifacts["source_vector_manifest"] = _resolve(manifest_path, source["vector_manifest_path"])
    return artifacts


def _preflight_test_grants(manifest_path: Path, manifest: dict[str, Any],
                           gate_specs: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Require all three panel grants to be supplied before gate checks touch IDs."""
    panels = [f"proj_4m_prefix_{count}" for count in REFERENCE_PREFIX_COUNTS]
    if not isinstance(gate_specs, dict) or set(gate_specs) != set(panels):
        raise ValueError(f"sealed density truth requires exactly the three panel gates: {panels}")
    rows_path, ids_path = _role_artifact_paths(manifest_path, manifest, REFERENCE_ROLE)
    available_artifacts = _source_gate_artifact_paths(manifest_path, manifest)
    available_artifacts.update({"projection_selector": rows_path,
                                "projection_ids": ids_path})
    # First validate that each supplied gate record names exactly one grant for
    # its panel/context. The full require_test_gate call below then checks every
    # signed file, including the audited test selector and stable IDs.
    grants_by_panel = {}
    for count, panel in zip(REFERENCE_PREFIX_COUNTS, panels):
        spec = gate_specs[panel]
        gate_path = Path(spec["test_gate_path"]).resolve()
        if _sha(gate_path) != spec.get("test_gate_sha256"):
            raise ValueError(f"test gate file changed: {panel}")
        gate = json.loads(gate_path.read_text())
        grants = [g for g in gate.get("grants", []) if g.get("id") == spec.get("test_gate_grant")]
        if (len(grants) != 1 or grants[0].get("purpose") != "truth"
                or grants[0].get("dataset") != manifest["dataset_id"]
                or grants[0].get("context") != {"reference_panel": panel,
                                                  "training_size": FIXED_TRAINING_ROWS}):
            raise ValueError(f"test grant is missing or has the wrong panel context: {panel}")
        declared_names = set(grants[0].get("artifacts", {}))
        required_names = {"projection_selector", "projection_ids", "source_verification_receipt"}
        if not required_names.issubset(declared_names) or declared_names - set(available_artifacts):
            raise ValueError(f"test grant artifact names are unsupported or incomplete: {panel}")
        grants_by_panel[panel] = {name: str(available_artifacts[name]) for name in declared_names}
    receipts = {}
    for panel in panels:
        receipts[panel] = require_test_gate(
            gate_specs[panel], purpose="truth", dataset=manifest["dataset_id"],
            role_manifest_path=manifest_path,
            context={"reference_panel": panel, "training_size": FIXED_TRAINING_ROWS},
            artifacts=grants_by_panel[panel])
    return receipts


def _prefix_arrays(rows: np.ndarray, ids: np.ndarray, count: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Take the exact ordered prefix without sorting or redrawing selectors."""
    n = int(count)
    if rows.ndim != 1 or ids.ndim != 1 or rows.shape != ids.shape:
        raise ValueError("projection selectors and IDs must be aligned one-dimensional arrays")
    if n <= 0 or n > len(rows):
        raise ValueError(f"prefix size must be positive and available: {n}")
    selected_rows = np.asarray(rows[:n])
    selected_ids = np.asarray(ids[:n])
    if (selected_rows.dtype.kind not in "iu" or selected_ids.dtype.kind not in "iu"
            or np.any(selected_rows < 0) or len(np.unique(selected_rows)) != n
            or len(np.unique(selected_ids)) != n):
        raise ValueError("prefix selectors and stable IDs must be unique nonnegative integers")
    return selected_rows, selected_ids


def build_density_curve_truth(
        manifest_path: str | Path, role_audit_path: str | Path,
        output_dir: str | Path, *, query_role: str = "dev_queries",
        test_gate_specs: dict[str, dict[str, Any]] | None = None,
        query_batch: int = 128, reference_chunk_rows: int = 262_144,
        max_resident_reference_bytes: int = 4 * 1024**3,
        max_staged_reference_bytes: int = 12 * 1024**3,
        staging_chunk_rows: int = 8192,
        audit_query_count: int = 4, global_audit_query_count: int = 4) -> dict[str, Any]:
    """Build source truth for each registered projection prefix.

    ``test_gate_specs`` maps ``proj_4m_prefix_{count}`` to the manager-issued
    gate spec. Test selectors and vectors are inaccessible until all three
    registered grants have passed their preflight and full binding checks.
    """
    manifest_path = Path(manifest_path).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite density truth output: {output_dir}")
    if query_role not in QUERY_ROLES:
        raise ValueError(f"density curve query_role must be one of {QUERY_ROLES}")
    if (query_batch <= 0 or reference_chunk_rows <= 0 or max_resident_reference_bytes < 0
            or max_staged_reference_bytes < 0 or staging_chunk_rows <= 0
            or audit_query_count <= 0 or global_audit_query_count <= 0):
        raise ValueError("truth tiles, staging bounds, and scalar witness counts must be positive")
    _registration()
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest, require_verified=True)
    if (manifest["role_sizes"].get("train_2m") != FIXED_TRAINING_ROWS
            or manifest["role_sizes"].get(REFERENCE_ROLE) != REFERENCE_PREFIX_COUNTS[-1]):
        raise ValueError("density truth requires exact 2M fitted context and 4M projection role")
    role_audit = _validate_role_audit(manifest_path, manifest, Path(role_audit_path))
    if query_role == "test_queries":
        gate_receipts = _preflight_test_grants(manifest_path, manifest, test_gate_specs)
    else:
        if test_gate_specs:
            raise ValueError("test gate specs are only accepted for test_queries")
        gate_receipts = {}

    # Nothing above opens test role arrays or source vector values. The full
    # gate checks are now complete, so source/query materialization may begin.
    source = manifest["source"]
    embeddings, store_binding, embedding_path = truth_roles._open_verified_source_store(manifest_path, source)
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        query_rows, query_ids, query_rows_path, query_ids_path = truth_roles._role_arrays(
            manifest_path, manifest, query_role)
        query_vectors = truth_roles.IndexedEmbeddingRole(embeddings, query_rows)[:]
        query_ids = np.asarray(query_ids, dtype=np.int64)
        reference_rows, reference_ids, reference_rows_path, reference_ids_path = truth_roles._role_arrays(
            manifest_path, manifest, REFERENCE_ROLE)
        if len(query_ids) != 4096:
            raise ValueError("registered density query role must contain exactly 4,096 rows")
        metric = truth_roles._canonical_metric(source.get("metric"))
        panel_receipts = []
        for count in REFERENCE_PREFIX_COUNTS:
            rows_prefix, ids_prefix = _prefix_arrays(reference_rows, reference_ids, count)
            ordered_prefix_rows_sha = _hash_array(rows_prefix)
            ordered_prefix_ids_sha = _hash_array(ids_prefix)
            physical_rows, physical_ids = truth_roles._physical_reference_order(
                rows_prefix, ids_prefix)
            staged_reference, staging_receipt = truth_roles._stage_reference_vectors(
                embeddings, physical_rows,
                max_bytes=max_staged_reference_bytes,
                chunk_rows=staging_chunk_rows)
            reference_view = (staged_reference if staged_reference is not None else
                              truth_roles.IndexedEmbeddingRole(embeddings, physical_rows))
            truth = build_truth_gpu(
                query_vectors, reference_view, query_ids, np.asarray(physical_ids, dtype=np.int64),
                metric, k=15, query_batch=query_batch,
                reference_chunk_rows=reference_chunk_rows,
                max_resident_reference_bytes=max_resident_reference_bytes,
                audit_query_count=audit_query_count,
                global_audit_query_count=global_audit_query_count)
            scalar = truth.get("cuda_receipt", {}).get("global_scalar_witnesses", {})
            if scalar.get("passed") is not True:
                raise AssertionError(f"global scalar witnesses failed for proj_4m prefix {count}")
            panel = f"proj_4m_prefix_{count}"
            truth.update({
                "schema": "benchmark-density-curve-truth-v1",
                "dataset_id": manifest["dataset_id"],
                "manifest_id": manifest["manifest_id"],
                "manifest_file_sha256": role_audit["manifest_sha256"],
                "role_audit": role_audit,
                "reporting_registration": {"path": str(REPORTING_PATH),
                                           "sha256": REPORTING_SHA256},
                "query_role": query_role,
                "query_role_rows_sha256": _sha(query_rows_path),
                "query_role_ids_sha256": _sha(query_ids_path),
                "query_order_sha256": _hash_array(query_ids),
                "reference_role": REFERENCE_ROLE,
                "reference_panel": panel,
                "reference_prefix_rows": int(count),
                "reference_prefix_selection": {
                    "order": "first N rows in frozen proj_4m role order",
                    "selector_sha256": ordered_prefix_rows_sha,
                    "stable_ids_sha256": ordered_prefix_ids_sha,
                    "parent_selector_file_sha256": _sha(reference_rows_path),
                    "parent_stable_ids_file_sha256": _sha(reference_ids_path),
                },
                "reference_physical_traversal": {
                    "order": "increasing source-store row for bounded sequential reads",
                    "selector_sha256": _hash_array(physical_rows),
                    "stable_ids_sha256": _hash_array(physical_ids),
                },
                "reference_staging": staging_receipt,
                "fixed_model_training_rows": FIXED_TRAINING_ROWS,
                "truth_is_shared_across_methods": True,
                "reference_count": int(count),
                "source_store": store_binding,
                "source_fingerprint": source,
                "source_embedding_path": str(embedding_path) if embedding_path else None,
                "source_embedding_shape": list(embeddings.shape),
                "source_embedding_dtype": str(embeddings.dtype),
                "source_metric": metric,
                "source_metric_declaration": source["metric"],
                "preprocessing": source.get("preprocessing"),
                "test_gate": gate_receipts.get(panel),
                "test_embeddings_opened": query_role == "test_queries",
                "test_query_vectors_opened": query_role == "test_queries",
            })
            target = output_dir / manifest["dataset_id"] / f"{query_role}__{panel}"
            saved = save_truth(truth, target)
            panel_receipts.append({
                "panel": panel, "reference_count": int(count),
                "truth_dir": str(target),
                "truth_metadata_sha256": _sha(target / "truth.json"),
                "truth_ids": int(len(truth["ids"])),
                "global_scalar_witnesses": scalar,
                "test_gate": gate_receipts.get(panel),
                "reference_staging": staging_receipt,
                "saved_truth": saved,
            })
            # A 4M staged reference can be several GiB. Drop both the array and
            # its role wrapper before constructing the next nested prefix.
            del reference_view, staged_reference, truth
    finally:
        embeddings.close()

    # Pin implementations directly by their imported source paths.
    from . import schema, source_store, test_gate, truth, truth_gpu
    code_paths = [Path(__file__).resolve(), Path(truth_roles.__file__).resolve(),
                  Path(schema.__file__).resolve(), Path(source_store.__file__).resolve(),
                  Path(test_gate.__file__).resolve(), Path(truth.__file__).resolve(),
                  Path(truth_gpu.__file__).resolve()]
    receipt = {
        "schema": "benchmark-density-curve-truth-build-v1",
        "status": "complete", "dataset_id": manifest["dataset_id"],
        "manifest_id": manifest["manifest_id"],
        "manifest_path": str(manifest_path), "manifest_sha256": role_audit["manifest_sha256"],
        "role_audit": role_audit,
        "reporting_registration": {"path": str(REPORTING_PATH), "sha256": REPORTING_SHA256},
        "query_role": query_role, "fixed_model_training_rows": FIXED_TRAINING_ROWS,
        "reference_role": REFERENCE_ROLE,
        "reference_prefix_counts": list(REFERENCE_PREFIX_COUNTS),
        "method_independent_truth": True,
        "source_store": store_binding,
        "test_gate_receipts": gate_receipts,
        "test_vectors_opened": query_role == "test_queries",
        "config": {"query_batch": query_batch,
                   "reference_chunk_rows": reference_chunk_rows,
                   "max_resident_reference_bytes": max_resident_reference_bytes,
                   "max_staged_reference_bytes": max_staged_reference_bytes,
                   "staging_chunk_rows": staging_chunk_rows,
                   "audit_query_count": audit_query_count,
                   "global_audit_query_count": global_audit_query_count,
                   "k": 15, "arithmetic": "truth_gpu registered FP32; TF32 disabled",
                   "tie_policy": "retain every exact FP32 cutoff tie with fractional boundary mass"},
        "code_sha256": {str(path): _sha(path) for path in code_paths},
        "panels": panel_receipts,
    }
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(
        receipt, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "density_curve_truth_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--role-audit", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--query-role", choices=QUERY_ROLES, default="dev_queries")
    parser.add_argument("--test-gate", action="append", default=[], metavar="PANEL=JSON")
    parser.add_argument("--query-batch", type=int, default=128)
    parser.add_argument("--reference-tile", type=int, default=262144)
    parser.add_argument("--resident-reference-bytes", type=int, default=4 * 1024**3)
    parser.add_argument("--stage-reference-bytes", type=int, default=12 * 1024**3)
    parser.add_argument("--staging-chunk-rows", type=int, default=8192)
    parser.add_argument("--audit-queries", type=int, default=4)
    parser.add_argument("--global-audit-queries", type=int, default=4)
    args = parser.parse_args()
    gates = {}
    for value in args.test_gate:
        if "=" not in value:
            parser.error("--test-gate must be PANEL=JSON")
        panel, filename = value.split("=", 1)
        if panel in gates:
            parser.error(f"duplicate test-gate panel {panel}")
        gates[panel] = json.loads(Path(filename).read_text())
    receipt = build_density_curve_truth(
        args.manifest, args.role_audit, args.out, query_role=args.query_role,
        test_gate_specs=gates if args.query_role == "test_queries" else None,
        query_batch=args.query_batch, reference_chunk_rows=args.reference_tile,
        max_resident_reference_bytes=args.resident_reference_bytes,
        max_staged_reference_bytes=args.stage_reference_bytes,
        staging_chunk_rows=args.staging_chunk_rows,
        audit_query_count=args.audit_queries,
        global_audit_query_count=args.global_audit_queries)
    print(json.dumps({"dataset_id": receipt["dataset_id"], "query_role": receipt["query_role"],
                      "panels": len(receipt["panels"]),
                      "receipt_sha256": receipt["receipt_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
