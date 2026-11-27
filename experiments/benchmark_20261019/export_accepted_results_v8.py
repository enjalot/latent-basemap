#!/usr/bin/env python3
"""Export already accepted benchmark results without rescoring or inference.

The exporter treats the immutable root reviews snapshot as the panel admission
index. It only reads score summaries referenced by passed execution closures,
and report intervals referenced by passed report reviews. Raw vectors and score
arrays are never loaded; array paths and hashes are copied from the reviewed
closure into the evidence inventory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


SCORE_LABELS = (
    "B15",
    "B250",
    "B2000",
    "fraction_0.01pct",
    "fraction_0.1pct",
    "fraction_1pct",
)
COMPARATIVE_MIN_ROWS = 2_000_000

REPORT_BUDGET_LABELS = {
    15: "B15", 250: "B250", 2000: "B2000",
    0.0001: "fraction_0.01pct", 0.001: "fraction_0.1pct", 0.01: "fraction_1pct",
}

REFERENCE_PANEL_ALIASES = {
    "ref-train-512k": "ref_train_512k",
    "ref-heldout-1m": "ref_heldout_1000000",
    "train-union-proj-3x": "train_union_proj_3x",
    "ref-heldout": "ref_heldout_1000000",
    "3x-train-512k": "train_union_proj_3x",
    "ref-train-2m": "ref_train_2m",
    "3x-train-2m": "train_union_proj_3x_2m",
    "ref-train-4m": "ref_train_4m",
    "3x-train-4m": "train_union_proj_3x_4m",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def checked_ref(ref: dict[str, Any], *, label: str) -> tuple[Path, dict[str, Any]]:
    path = Path(ref["path"]).resolve()
    expected = ref.get("sha256")
    if not expected or not path.is_file():
        raise ValueError(f"{label}: missing file or SHA256 binding: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"{label}: SHA256 mismatch for {path}: {actual} != {expected}")
    value = load_json(path)
    return path, value


def _passed_review(path: str, *, expected_sha: str | None = None, label: str) -> tuple[Path, dict[str, Any], str]:
    p = Path(path).resolve()
    if not p.is_file():
        raise ValueError(f"{label}: review does not exist: {p}")
    sha = sha256_file(p)
    if expected_sha is not None and sha != expected_sha:
        raise ValueError(f"{label}: review SHA mismatch: {p}")
    review = load_json(p)
    if review.get("status") != "passed" or review.get("failures"):
        raise ValueError(f"{label}: review is not a clean pass: {p}")
    return p, review, sha


def _cell_key(dataset: str, size: int, method: str) -> tuple[str, int, str]:
    return dataset, int(size), method


def _validate_cell_join(registration: dict[str, Any], review_snapshot: dict[str, Any]) -> dict[tuple[str, int, str], dict[str, Any]]:
    if len(registration.get("cells", [])) != 88 or len(review_snapshot.get("cells", [])) != 88:
        raise ValueError("the registered and reviewed matrices must each contain exactly 88 cells")
    registered_list = [_cell_key(c["dataset"], c["training_size"], c["method"])
                       for c in registration["cells"]]
    reviewed_list = [_cell_key(c["dataset"], c["size"], c["method"])
                     for c in review_snapshot["cells"]]
    registered = {key: c for key, c in zip(registered_list, registration["cells"], strict=True)}
    reviewed = {key: c for key, c in zip(reviewed_list, review_snapshot["cells"], strict=True)}
    if (len(registered_list) != 88 or len(reviewed_list) != 88 or
            len(set(registered_list)) != len(registered_list) or
            len(set(reviewed_list)) != len(reviewed_list) or registered.keys() != reviewed.keys()):
        raise ValueError("the registered and reviewed matrices must join one-to-one across all 88 cells")
    return {key: reviewed[key] for key in registered}


def _summary_matrix_identity(summary: dict[str, Any]) -> tuple[str, str, int, int, str | None, str | None, int | None]:
    """Return explicit dataset/method/dose plus panel identity, fail closed."""
    comparison = summary.get("comparison_identity") or {}
    user_cfg = (((summary.get("identity") or {}).get("config") or {}).get("user") or {})
    source_role = summary.get("source_role_identity") or {}
    manifest_path = source_role.get("manifest_path")
    manifest_sha = source_role.get("manifest_sha256")
    if not manifest_path or not manifest_sha:
        raise ValueError("score summary lacks a bound source-role manifest identity")
    manifest_file = Path(manifest_path).resolve()
    if not manifest_file.is_file() or sha256_file(manifest_file) != manifest_sha:
        raise ValueError(f"source-role manifest binding is invalid: {manifest_file}")
    manifest = load_json(manifest_file)
    if not user_cfg.get("dataset_id") or not manifest.get("dataset_id"):
        raise ValueError("dataset identity is absent from the score configuration or source-role manifest")
    dataset_candidates = {user_cfg.get("dataset_id"), manifest.get("dataset_id")}
    dataset_candidates.discard(None)
    if len(dataset_candidates) != 1:
        raise ValueError("dataset identity is absent or contradictory across score config and role manifest")
    dataset = next(iter(dataset_candidates))
    method_candidates = {user_cfg.get("method"), comparison.get("method")}
    method_candidates.discard(None)
    if len(method_candidates) != 1:
        raise ValueError("method identity is absent or contradictory across score config and summary")
    method = next(iter(method_candidates))
    training = user_cfg.get("training_rows")
    if training is None or comparison.get("training_rows") is None or int(training) != int(comparison["training_rows"]):
        raise ValueError("training dose identity is absent or contradictory")
    size_role = {524_288: "train_512k", 2_000_000: "train_2m", 4_000_000: "train_4m"}.get(int(training))
    role_sizes = manifest.get("role_sizes", {})
    if size_role and size_role in role_sizes and int(role_sizes[size_role]) != int(training):
        raise ValueError("training dose does not agree with source manifest train role")
    if user_cfg.get("reference_panel") != comparison.get("reference_panel"):
        raise ValueError("reference panel identity is absent or contradictory")
    if user_cfg.get("query_role") != comparison.get("query_role"):
        raise ValueError("query role identity is absent or contradictory")
    dimension = comparison.get("map_dimensions")
    expected_dimension = 3 if method in ("N3", "U3-d", "U3-n60") else 2 if method in ("N2", "U2-d", "U2-n60") else None
    if expected_dimension is None or dimension is None or int(dimension) != expected_dimension:
        raise ValueError("score summary dimension is absent or inconsistent with the registered method")
    query_role = comparison.get("query_role")
    reference_panel = comparison.get("reference_panel")
    reference_count = comparison.get("reference_count")
    allowed_query_roles = {"dev_queries", "fitted_train_prefix4096", "test_queries"}
    if query_role not in allowed_query_roles:
        raise ValueError(f"unregistered query role: {query_role}")
    canonical_panel = REFERENCE_PANEL_ALIASES.get(reference_panel, reference_panel)
    role_names = {
        "ref_train_512k": ["train_512k"],
        "ref_train_2m": ["train_2m"],
        "ref_train_4m": ["train_4m"],
        "ref_heldout_1000000": ["ref_heldout"],
        "train_union_proj_3x": ["train_512k", "proj_1m"],
        "train_union_proj_3x_2m": ["train_2m", "proj_4m"],
        "train_union_proj_3x_4m": ["train_4m", "proj_8m"],
    }
    allowed_panel = {
        524_288: {"ref_train_512k", "ref_heldout_1000000", "train_union_proj_3x"},
        2_000_000: {"ref_train_2m", "ref_heldout_1000000", "train_union_proj_3x_2m"},
        4_000_000: {"ref_train_4m", "ref_heldout_1000000", "train_union_proj_3x_4m"},
    }
    if int(training) not in allowed_panel or canonical_panel not in allowed_panel[int(training)]:
        raise ValueError(f"unregistered reference panel/training-size combination: {reference_panel}/{training}")
    source_roles = source_role.get("reference_roles")
    if not isinstance(source_roles, list) or not source_roles:
        raise ValueError("score summary lacks ordered source reference-role identities")
    names = []
    rows_total = 0
    for role in source_roles:
        if not isinstance(role, dict) or not isinstance(role.get("role"), str):
            raise ValueError("malformed source reference-role identity")
        rows = role.get("rows")
        if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
            raise ValueError("source reference-role row count must be a positive integer")
        names.append(role["role"])
        rows_total += rows
    if names != role_names[canonical_panel]:
        raise ValueError(f"reference role list is incompatible with panel {reference_panel}: {names}")
    if isinstance(reference_count, bool) or not isinstance(reference_count, int) or rows_total != reference_count:
        raise ValueError(f"reference_count {reference_count} does not match source reference role rows {rows_total}")
    return (dataset, method, int(training), int(dimension), query_role,
            reference_panel, reference_count)


def _panels_for_cell(closure: dict[str, Any], key: tuple[str, int, str], panel_kind: str) -> list[dict[str, Any]]:
    matches = []
    seen = set()
    for panel in closure["panels"]:
        summary_ref = panel.get("summary")
        if not isinstance(summary_ref, dict):
            raise ValueError("closure panel is missing its summary binding")
        _, summary = checked_ref(summary_ref, label="closure panel summary")
        dataset, method, training, _, query_role, ref_panel, _ = _summary_matrix_identity(summary)
        if (dataset, training, method) != key:
            continue
        expected_query = "test_queries" if panel_kind == "test" else None
        if expected_query and query_role != expected_query:
            raise ValueError("test execution closure contains a non-test query role")
        if panel_kind == "public" and query_role == "test_queries":
            raise ValueError("public execution closure contains test queries")
        identity = (query_role, ref_panel)
        if identity in seen:
            raise ValueError(f"duplicate {panel_kind} panel identity for matrix cell {key}: {identity}")
        seen.add(identity)
        matches.append(panel)
    expected = 3 if panel_kind == "test" else 6
    if matches and len(matches) != expected:
        raise ValueError(f"{panel_kind} closure has {len(matches)} panels for {key}; expected exactly {expected}")
    return matches


def _closure_panels(cell: dict[str, Any], panel_kind: str) -> tuple[str | None, dict[str, Any] | None, str | None, str | None]:
    candidates = (("public_execution_review", "execution_closure"),
                  ("dev_execution_review", "execution_closure"),
                  ("consolidated_public_review", "accepted_bundle_review"),
                  ("dev_arithmetic_review", "accepted_bundle_review"),
                  ("public_bundle_review", "accepted_bundle_review"),
                  ("public_review", "accepted_bundle_review")) if panel_kind == "public" else (
                  ("test_execution_review", "execution_closure"),
                  ("test_review", "accepted_bundle_review"))
    field = next((name for name, _ in candidates if cell.get(name)), None)
    raw = cell.get(field) if field else None
    if not raw:
        return None, None, None, None
    path = Path(raw).resolve()
    if not path.is_file():
        raise ValueError(f"{field} is missing: {path}")
    sha = sha256_file(path)
    closure = load_json(path)
    if closure.get("status") != "passed" or closure.get("failures"):
        raise ValueError(f"{field} is not a clean root execution closure: {path}")
    if not isinstance(closure.get("panels"), list) or not closure["panels"]:
        raise ValueError(f"{field} has no reviewed panels: {path}")
    basis = dict(candidates)[field]
    return str(path), closure, sha, basis


def _validate_panel_reviews(panel: dict[str, Any], panel_kind: str, acceptance_basis: str,
                            expected_key: tuple[str, int, str]) -> list[dict[str, str]]:
    bindings: list[dict[str, str]] = []
    combined_ref = panel.get("arithmetic_and_witness_review")
    for key in ("coordinate_review", "arithmetic_review"):
        ref = panel.get(key)
        if ref is None and key == "arithmetic_review":
            ref = panel.get("arithmetic")
        if ref is None and combined_ref is not None:
            # Newer execution closures point to one accepted bundle containing
            # the exact per-panel arithmetic and witness bindings.
            continue
        if ref is None and key == "coordinate_review" and acceptance_basis == "accepted_bundle_review":
            # Earlier accepted bundle schemas bind a root-passed bundle rather
            # than repeating a coordinate-review reference on each panel.
            continue
        if not isinstance(ref, dict):
            raise ValueError(f"accepted panel is missing {key}")
        path, review = Path(ref["path"]).resolve(), None
        if not path.is_file() or sha256_file(path) != ref.get("sha256"):
            raise ValueError(f"accepted panel {key} binding is invalid: {path}")
        review = load_json(path)
        if review.get("status") not in ("passed", "complete") or review.get("failures"):
            raise ValueError(f"accepted panel {key} is not a clean pass: {path}")
        bindings.append({"kind": key, "path": str(path), "sha256": ref["sha256"]})

    summary_ref = panel.get("summary")
    if not isinstance(summary_ref, dict):
        raise ValueError("accepted panel is missing its summary binding")
    summary_path, summary = checked_ref(summary_ref, label="score summary")
    dataset, method, training, _, query_role, _, _ = _summary_matrix_identity(summary)
    if (dataset, training, method) != expected_key:
        raise ValueError(f"score summary identity does not match matrix cell {expected_key}")
    if panel_kind == "public" and summary.get("test_inference_receipt"):
        raise ValueError("public panel summary unexpectedly binds test inference")
    if panel_kind == "test":
        inference_ref = summary.get("test_inference_receipt")
        gate_ref = summary.get("test_gate")
        if not isinstance(inference_ref, dict) or not isinstance(gate_ref, dict):
            raise ValueError("test panel summary is missing its gated inference or grant binding")
        inference_path, inference = checked_ref(inference_ref, label="gated test inference receipt")
        gate_path, gate = checked_ref(gate_ref, label="test gate")
        grant_id = gate_ref.get("grant_id")
        matching_grants = [g for g in gate.get("grants", []) if g.get("id", g.get("grant_id")) == grant_id]
        if gate.get("status") != "authorized" or not grant_id or len(matching_grants) != 1:
            raise ValueError("test gate file does not contain exactly one authorized matching grant")
        grant = matching_grants[0]
        if (grant.get("dataset") != gate_ref.get("dataset") or grant.get("dataset") != dataset or
                gate_ref.get("dataset") != dataset):
            raise ValueError("test gate dataset does not match the score summary")
        if (not isinstance(gate_ref.get("context"), dict) or grant.get("context") != gate_ref.get("context") or
                grant.get("purpose") != gate_ref.get("purpose")):
            raise ValueError("authorized gate grant purpose/context differs from the score summary reference")
        if grant.get("role_manifest", {}).get("sha256") != gate_ref.get("role_manifest_sha256"):
            raise ValueError("authorized gate role manifest differs from the score summary binding")
        if grant.get("query_ids", {}).get("sha256") != gate_ref.get("test_query_ids_sha256"):
            raise ValueError("authorized gate query IDs differ from the score summary binding")
        if grant.get("query_selector", {}).get("sha256") != gate_ref.get("test_query_selector_sha256"):
            raise ValueError("authorized gate query selector differs from the score summary binding")
        if inference.get("status") not in ("complete", "passed"):
            raise ValueError("gated test inference receipt is not complete")
        if (inference.get("dataset") != dataset or inference.get("method") != method or
                int(inference.get("training_size", -1)) != training or
                Path(inference_ref["path"]).resolve() != Path(grant.get("artifacts", {}).get("coordinate_receipt", {}).get("path", "")).resolve() or
                inference_ref.get("sha256") != grant.get("artifacts", {}).get("coordinate_receipt", {}).get("sha256")):
            raise ValueError("gated inference receipt identity differs from the authorized grant")
        bindings.append({"kind": "gated_test_inference", "path": inference_ref["path"],
                         "sha256": inference_ref["sha256"]})
        bindings.append({"kind": "test_gate", "path": str(gate_path), "sha256": gate_ref["sha256"]})

    # The manager execution closure reviewed these array hashes. Preserve them
    # as evidence; do not read or re-hash the numerical arrays in this export.
    arrays = panel.get("output_arrays") or panel.get("score_array_files")
    if combined_ref is not None:
        combined_path, combined = checked_ref(combined_ref, label="accepted arithmetic/witness bundle")
        if combined.get("status") != "passed" or combined.get("failures"):
            raise ValueError("combined arithmetic/witness bundle is not a clean pass")
        matches = []
        for nested in combined.get("panels", []):
            nested_summary = nested.get("summary")
            if (isinstance(nested_summary, dict) and
                    Path(nested_summary.get("path", "")).resolve() == summary_path and
                    nested_summary.get("sha256") == summary_ref["sha256"]):
                matches.append(nested)
        if len(matches) != 1:
            raise ValueError("combined review does not contain exactly one binding for this summary")
        nested = matches[0]
        for review_key in ("arithmetic", "witness"):
            nested_ref = nested.get(review_key)
            if not isinstance(nested_ref, dict):
                raise ValueError(f"combined review panel lacks {review_key}")
            nested_path, nested_review = checked_ref(nested_ref, label=f"combined {review_key} review")
            if nested_review.get("status") != "passed" or nested_review.get("failures"):
                raise ValueError(f"combined {review_key} review is not a clean pass")
            if review_key == "witness":
                direct_summary_binding = (
                    Path(nested_review.get("score_summary_path", "")).resolve() == summary_path and
                    nested_review.get("score_summary_sha256") == summary_ref["sha256"])
                input_summary = (nested_review.get("inputs") or {}).get("score_summary")
                input_summary_binding = (
                    isinstance(input_summary, dict) and
                    Path(input_summary.get("path", "")).resolve() == summary_path and
                    input_summary.get("sha256") == summary_ref["sha256"])
                if not (direct_summary_binding or input_summary_binding):
                    raise ValueError("combined scalar witness is not bound to the exact accepted summary bytes")
            bindings.append({"kind": f"combined_{review_key}", "path": str(nested_path),
                             "sha256": nested_ref["sha256"]})
        if not arrays:
            arrays = nested.get("score_array_files")
        bindings.append({"kind": "accepted_arithmetic_witness_bundle", "path": str(combined_path),
                         "sha256": combined_ref["sha256"]})
        score_execution = panel.get("score_execution")
        if score_execution is not None:
            receipt_ref = score_execution.get("receipt")
            spec_ref = score_execution.get("spec")
            if not isinstance(receipt_ref, dict) or not isinstance(spec_ref, dict):
                raise ValueError("score execution is missing receipt/spec bindings")
            receipt_path, receipt = checked_ref(receipt_ref, label="score execution receipt")
            spec_path, _ = checked_ref(spec_ref, label="score execution spec")
            if (receipt.get("status") != "complete" or receipt.get("returncode") != 0 or
                    summary_path not in [Path(p).resolve() for p in receipt.get("expected_outputs", [])]):
                raise ValueError("score execution receipt does not complete the accepted summary")
            bindings.append({"kind": "score_execution_receipt", "path": str(receipt_path),
                             "sha256": receipt_ref["sha256"]})
            bindings.append({"kind": "score_execution_spec", "path": str(spec_path),
                             "sha256": spec_ref["sha256"]})
    if isinstance(arrays, dict) and arrays:
        for name, ref in arrays.items():
            if not isinstance(ref, dict) or not ref.get("path") or not ref.get("sha256"):
                raise ValueError(f"invalid reviewed array binding: {name}")
    else:
        # Some accepted legacy schemas bind the scalar summary and its
        # arithmetic/witness reviews but do not publish per-array hashes.
        # Include summary aggregates with an explicit evidence limitation;
        # never open arrays or invent their digests.
        if acceptance_basis == "accepted_bundle_review":
            witness_ref = panel.get("witness")
            if not isinstance(witness_ref, dict):
                raise ValueError("legacy accepted panel lacks bound scalar witness")
            witness_path, witness = checked_ref(witness_ref, label="accepted scalar witness")
            if (witness.get("status") != "passed" or
                    Path(witness.get("score_summary_path", "")).resolve() != summary_path or
                    witness.get("score_summary_sha256") != summary_ref["sha256"]):
                raise ValueError("legacy scalar witness is not bound to the exact accepted summary")
            bindings.append({"kind": "scalar_witness", "path": str(witness_path),
                             "sha256": witness_ref["sha256"]})
        elif acceptance_basis == "execution_closure":
            score_execs = [e for e in panel.get("executions", []) if e.get("kind") == "score"]
            if not score_execs:
                raise ValueError("accepted panel without array hashes lacks a bound score execution")
            for execution in score_execs:
                receipt_ref, spec_ref = execution.get("receipt"), execution.get("spec")
                if not isinstance(receipt_ref, dict) or not isinstance(spec_ref, dict):
                    raise ValueError("score execution is missing receipt/spec bindings")
                receipt_path, receipt = checked_ref(receipt_ref, label="score execution receipt")
                spec_path, _ = checked_ref(spec_ref, label="score execution spec")
                outputs = [Path(p).resolve() for p in receipt.get("expected_outputs", [])]
                if (receipt.get("status") != "complete" or receipt.get("returncode") != 0 or
                        summary_path not in outputs):
                    raise ValueError("score execution receipt does not complete the accepted summary")
                bindings.append({"kind": "score_execution_receipt", "path": str(receipt_path),
                                 "sha256": receipt_ref["sha256"]})
                bindings.append({"kind": "score_execution_spec", "path": str(spec_path),
                                 "sha256": spec_ref["sha256"]})
        else:
            raise ValueError("accepted panel has neither reviewed array hashes nor an eligible legacy binding")
        summary_arrays = summary.get("arrays")
        if not isinstance(summary_arrays, dict) or not summary_arrays:
            raise ValueError("accepted score summary has no array name inventory")
        bindings.append({"kind": "score_array_inventory", "availability": "unavailable",
                         "array_names_from_summary": sorted(summary_arrays),
                         "reason": "accepted evidence binds summary and review/execution inputs but contains no array digests"})

    bindings.append({"kind": "summary", "path": str(summary_path), "sha256": summary_ref["sha256"]})
    if isinstance(arrays, dict) and arrays:
        for name, ref in arrays.items():
            bindings.append({"kind": f"score_array:{name}", "path": ref["path"], "sha256": ref["sha256"]})
    bindings.append({"kind": "acceptance_basis", "value": acceptance_basis})
    return bindings


def _summary_budget_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    identity = summary.get("comparison_identity") or {}
    scores = summary.get("score") or {}
    budgets = scores.get("budgets") or {}
    if set(budgets) != set(SCORE_LABELS):
        raise ValueError(f"summary does not contain the six registered budgets: {sorted(budgets)}")
    rows = []
    for label in SCORE_LABELS:
        item = budgets[label]
        rows.append({
            "budget_label": label,
            "budget_kind": "integer" if label.startswith("B") else "fraction",
            "budget_value": int(label[1:]) if label.startswith("B") else {
                "fraction_0.01pct": 0.0001,
                "fraction_0.1pct": 0.001,
                "fraction_1pct": 0.01,
            }[label],
            "mean_recall": item.get("mean_recall"),
            "mean_conditional_recall_query_mean": item.get("mean_conditional_recall_query_mean"),
            "mean_conditional_recall_mass_weighted": item.get("mean_conditional_recall_mass_weighted"),
            "mean_requested_budget_over_full_reference_count": item.get("mean_requested_B_over_full_reference_count"),
            "mean_actual_budget_over_eligible_reference_count": item.get("mean_actual_B_over_eligible_reference_count"),
            "overall_mean_coverage": scores.get("mean_coverage"),
            "mean_excluded_mass": scores.get("mean_excluded_mass"),
            "queries": scores.get("queries"),
            "comparison_identity": identity,
        })
    return rows


def _report_budget_label(value: Any) -> str:
    try:
        label = REPORT_BUDGET_LABELS.get(value)
    except TypeError:
        label = None
    if label is None:
        raise ValueError(f"unregistered report budget value: {value!r}")
    return label


def _test_review_records(cell: dict[str, Any], key: tuple[str, int, str], closure_path: Path,
                         closure: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    """Resolve accepted test completion/review pairs from both closure schemas."""
    pairs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    if isinstance(closure.get("reports"), list):
        for record in closure["reports"]:
            if record.get("status", "passed") != "passed":
                continue
            completion_ref = record.get("completion")
            review_ref = record.get("numerical_review")
            if not isinstance(completion_ref, dict) or not isinstance(review_ref, dict):
                continue
            _, completion = checked_ref(completion_ref, label="test report completion")
            _, numerical_review = checked_ref(review_ref, label="test report numerical review")
            if numerical_review.get("status") != "passed" or numerical_review.get("failures"):
                raise ValueError("execution closure references a non-passing numerical review")
            if completion.get("dataset_id") == key[0] and int(completion.get("training_rows", -1)) == key[1]:
                pairs.append((completion_ref, completion, review_ref))
        return pairs

    # Historical v1 closures stored completion and numerical-review arrays
    # separately. Join them only through the exact completion path+SHA records
    # in the passed numerical review; never infer by filename or position.
    completion_refs = closure.get("completions")
    numerical_refs = closure.get("numerical_reviews")
    if not isinstance(completion_refs, list) or not isinstance(numerical_refs, list):
        raise ValueError("passed test closure uses an unsupported report schema")
    review_by_completion: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for review_ref in numerical_refs:
        _, numerical_review = checked_ref(review_ref, label="test report numerical review")
        if numerical_review.get("status") != "passed" or numerical_review.get("failures"):
            raise ValueError("execution closure references a non-passing numerical review")
        for record in numerical_review.get("reports", []):
            if record.get("status", "passed") != "passed":
                continue
            completion_ref = record.get("completion")
            if isinstance(completion_ref, dict):
                pair = (str(Path(completion_ref["path"]).resolve()), completion_ref["sha256"])
                review_by_completion.setdefault(pair, []).append(review_ref)
    seen: set[tuple[str, str]] = set()
    for completion_ref in completion_refs:
        _, completion = checked_ref(completion_ref, label="test report completion")
        pair = (str(Path(completion_ref["path"]).resolve()), completion_ref["sha256"])
        if pair in seen:
            raise ValueError("test closure repeats a completion binding")
        seen.add(pair)
        matches = review_by_completion.get(pair, [])
        if completion.get("dataset_id") == key[0] and int(completion.get("training_rows", -1)) == key[1]:
            if len(matches) != 1:
                raise ValueError(f"expected one exact numerical-review binding for {pair}, found {len(matches)}")
            pairs.append((completion_ref, completion, matches[0]))
    return pairs


def _accepted_report_intervals(cell: dict[str, Any], key: tuple[str, int, str]) -> list[dict[str, Any]]:
    """Collect interval rows only from accepted output/report closures.

    Intervals are references to previously reviewed reports; this routine does
    not calculate or interpolate intervals. Unsupported schemas remain absent
    and are represented by explicit unavailable status in the score rows.
    """
    intervals: list[dict[str, Any]] = []
    report_bindings: list[tuple[Path, str, dict[str, Any], Path, str]] = []
    seen_reports: set[str] = set()
    for field, raw_path in cell.items():
        if "report" not in field or "test" in field or not isinstance(raw_path, str) or not raw_path.startswith("/"):
            continue
        review_path = Path(raw_path).resolve()
        if not review_path.is_file():
            continue
        review_sha = sha256_file(review_path)
        review = load_json(review_path)
        if review.get("status") != "passed" or review.get("failures"):
            continue
        report_ref = review.get("report")
        if not isinstance(report_ref, dict):
            continue
        report_path, report = checked_ref(report_ref, label="accepted development report")
        if "comparison_results" not in report:
            continue
        if str(report_path) in seen_reports:
            continue
        seen_reports.add(str(report_path))
        report_bindings.append((report_path, report_ref["sha256"], report, review_path, review_sha))
    for rp, report_sha, report, review_path, review_sha in report_bindings:
        for result in report.get("comparison_results", []):
            if result.get("candidate") != key[2] and result.get("control") != key[2]:
                continue
            for side in ("method_a_absolute", "method_b_absolute"):
                absolute = result.get("report", {}).get(side, {}).get("budgets", {})
                method = result.get("candidate") if side == "method_a_absolute" else result.get("control")
                if method != key[2]:
                    continue
                for label, stat in absolute.items():
                    ci = stat.get("absolute_mean_ci95_percentile")
                    if isinstance(ci, list) and len(ci) == 2:
                        intervals.append({
                            "source": "accepted_development_report",
                            "dataset": key[0], "training_rows": key[1],
                            "report_path": str(rp), "report_sha256": report_sha,
                            "root_review_path": str(review_path), "root_review_sha256": review_sha,
                            "query_role": result.get("query_role"),
                            "reference_panel": result.get("reference_panel"),
                            "cohort_dimension": "pooled",
                            "cohort": "__all__",
                            "method": method, "budget_label": label,
                            "metric": "absolute_mean_recall",
                            "lower": ci[0], "upper": ci[1],
                            "conditional_scope": "conditional on trained models and fixed references",
                        })
                absolute_record = result.get("report", {}).get(side, {})
                for cohort_record in absolute_record.get("cohorts", []):
                    if cohort_record.get("status") != "scored":
                        continue
                    for label, interval in cohort_record.get("absolute_budget_intervals", {}).items():
                        ci = interval.get("ci95_percentile") if isinstance(interval, dict) else None
                        if isinstance(ci, list) and len(ci) == 2:
                            intervals.append({
                                "source": "accepted_development_report",
                                "dataset": key[0], "training_rows": key[1],
                                "report_path": str(rp), "report_sha256": report_sha,
                                "root_review_path": str(review_path), "root_review_sha256": review_sha,
                                "query_role": result.get("query_role"),
                                "reference_panel": result.get("reference_panel"),
                                "cohort_dimension": result.get("cohort_dimension"),
                                "cohort": cohort_record.get("cohort"),
                                "method": method, "budget_label": label,
                                "metric": "absolute_mean_recall",
                                "lower": ci[0], "upper": ci[1],
                                "conditional_scope": "conditional on trained models and fixed references",
                            })
            # A paired effect is oriented candidate minus control. Export it
            # once, under its candidate method, while retaining both method
            # identities explicitly.
            if result.get("candidate") != key[2]:
                continue
            for paired in result.get("report", {}).get("paired_comparisons", []):
                budget_label = paired.get("registered_budget", {}).get("score_label")
                if not budget_label:
                    continue
                comparison_identity = paired.get("comparison_identity", {})
                for cohort_record in [None, *paired.get("cohort_comparisons", [])]:
                    if cohort_record is not None and cohort_record.get("status") != "scored":
                        continue
                    effect = paired if cohort_record is None else cohort_record.get("effect", {})
                    ci_record = effect.get("paired_difference_percentage_points", {})
                    ci = ci_record.get("ci95_percentile")
                    if isinstance(ci, list) and len(ci) == 2:
                        intervals.append({
                            "source": "accepted_development_report",
                            "dataset": key[0], "training_rows": key[1],
                            "report_path": str(rp), "report_sha256": report_sha,
                            "root_review_path": str(review_path), "root_review_sha256": review_sha,
                            "query_role": result.get("query_role"),
                            "reference_panel": result.get("reference_panel"),
                            "cohort_dimension": ("pooled" if cohort_record is None
                                                  else result.get("cohort_dimension")),
                            "cohort": "__all__" if cohort_record is None else cohort_record.get("cohort"),
                            "method": key[2], "comparison_method_a": paired.get("method_a"),
                            "comparison_method_b": paired.get("method_b"),
                            "budget_label": budget_label,
                            "metric": "paired_difference_percentage_points",
                            "lower": ci[0], "upper": ci[1],
                            "conditional_scope": "95% pointwise interval conditional on fitted methods and fixed references",
                            "comparison_identity": comparison_identity,
                        })
    # Test report intervals are bound through a passed manager report closure.
    report_closure_path = cell.get("test_report_execution_review")
    if report_closure_path:
        cp = Path(report_closure_path).resolve()
        closure = load_json(cp)
        if closure.get("status") == "passed" and not closure.get("failures"):
            if closure.get("dataset") not in (None, key[0]) or int(closure.get("training_rows", key[1])) != key[1]:
                raise ValueError("accepted test closure identity differs from matrix cell")
            for completion_ref, completion, review_ref in _test_review_records(cell, key, cp, closure):
                schema = completion.get("schema")
                if schema == "benchmark-test-report-completion-v1":
                    for score_ref in completion.get("scores", {}).values():
                        score_path, score = checked_ref(score_ref, label="test report score output")
                        if score.get("dataset_id") != key[0] or int(score.get("training_rows", -1)) != key[1] or score.get("method") != key[2]:
                            continue
                        for label, budget in score.get("budgets", {}).items():
                            if label not in SCORE_LABELS:
                                raise ValueError(f"unregistered score budget label: {label}")
                            interval = (budget.get("absolute_recall_ci95_family_bootstrap")
                                        or budget.get("uncertainty", {}).get("interval")
                                        or budget.get("ci95_percentile"))
                            if isinstance(interval, list) and len(interval) == 2:
                                intervals.append({"source":"accepted_test_report","dataset":key[0],"training_rows":key[1],
                                    "root_review_path":str(cp),"root_review_sha256":sha256_file(cp),
                                    "numerical_review_path":review_ref["path"],"numerical_review_sha256":review_ref["sha256"],
                                    "report_path":str(score_path),"report_sha256":score_ref["sha256"],
                                    "query_role":score.get("query_role"),"reference_panel":score.get("reference_panel"),
                                    "cohort_dimension":"pooled","cohort":"__all__","method":key[2],"budget_label":label,
                                    "metric":"absolute_mean_recall","lower":interval[0],"upper":interval[1],
                                    "conditional_scope":"conditional on trained model and fixed references"})
                    pair_ref={"path":completion.get("paired_comparisons_path"),"sha256":completion.get("paired_comparisons_sha256")}
                    if pair_ref["path"] and pair_ref["sha256"]:
                        pair_path, pairs = checked_ref(pair_ref,label="test pooled paired-comparison output")
                        for pair in pairs:
                            if pair.get("method_a") != key[2]:
                                continue
                            label=_report_budget_label(pair.get("budget"))
                            ci=pair.get("paired_difference_percentage_points",{}).get("ci95_percentile")
                            if isinstance(ci,list) and len(ci)==2:
                                intervals.append({"source":"accepted_test_report","dataset":key[0],"training_rows":key[1],
                                    "root_review_path":str(cp),"root_review_sha256":sha256_file(cp),
                                    "numerical_review_path":review_ref["path"],"numerical_review_sha256":review_ref["sha256"],
                                    "report_path":str(pair_path),"report_sha256":pair_ref["sha256"],
                                    "query_role":pair.get("query_role"),"reference_panel":pair.get("reference_panel"),
                                    "cohort_dimension":"pooled","cohort":"__all__","method":key[2],
                                    "comparison_method_a":pair.get("method_a"),"comparison_method_b":pair.get("method_b"),
                                    "budget_label":label,"metric":"paired_difference_percentage_points",
                                    "lower":ci[0],"upper":ci[1],"conditional_scope":"95% pointwise interval conditional on fitted methods and fixed references"})
                elif schema == "benchmark-test-cohort-report-completion-v1":
                    for score_ref in completion.get("reports", {}).values():
                        score_path, score = checked_ref(score_ref, label="test cohort score output")
                        if score.get("dataset_id") != key[0] or int(score.get("training_rows", -1)) != key[1] or score.get("method") != key[2]:
                            continue
                        dimension=score.get("cohort_dimension")
                        for cohort_record in score.get("cohorts", []):
                            if cohort_record.get("status") != "scored":
                                continue
                            intervals_by_budget=cohort_record.get("absolute_recall_ci95_family_bootstrap", {})
                            for label, ci in intervals_by_budget.items():
                                if label not in SCORE_LABELS:
                                    raise ValueError(f"unregistered cohort budget label: {label}")
                                if isinstance(ci,list) and len(ci)==2:
                                    intervals.append({"source":"accepted_test_cohort_report","dataset":key[0],"training_rows":key[1],
                                        "root_review_path":str(cp),"root_review_sha256":sha256_file(cp),
                                        "numerical_review_path":review_ref["path"],"numerical_review_sha256":review_ref["sha256"],
                                        "report_path":str(score_path),"report_sha256":score_ref["sha256"],
                                        "query_role":score.get("query_role"),"reference_panel":score.get("reference_panel"),
                                        "cohort_dimension":dimension,"cohort":cohort_record.get("cohort"),"method":key[2],
                                        "budget_label":label,"metric":"absolute_mean_recall","lower":ci[0],"upper":ci[1],
                                        "conditional_scope":"conditional on trained model and fixed references"})
                    pair_ref=completion.get("paired_cohort_comparisons")
                    if isinstance(pair_ref,dict):
                        pair_path,pairs=checked_ref(pair_ref,label="test cohort paired-comparison output")
                        for pair in pairs:
                            if pair.get("method_a") != key[2]:
                                continue
                            label=_report_budget_label(pair.get("budget"))
                            for cohort_record in pair.get("cohort_comparisons", []):
                                if cohort_record.get("status") != "scored":
                                    continue
                                ci=cohort_record.get("effect",{}).get("paired_difference_percentage_points",{}).get("ci95_percentile")
                                if isinstance(ci,list) and len(ci)==2:
                                    intervals.append({"source":"accepted_test_cohort_report","dataset":key[0],"training_rows":key[1],
                                        "root_review_path":str(cp),"root_review_sha256":sha256_file(cp),
                                        "numerical_review_path":review_ref["path"],"numerical_review_sha256":review_ref["sha256"],
                                        "report_path":str(pair_path),"report_sha256":pair_ref["sha256"],
                                        "query_role":pair.get("query_role"),"reference_panel":pair.get("reference_panel"),
                                        "cohort_dimension":completion.get("cohort_dimension"),"cohort":cohort_record.get("cohort"),
                                        "method":key[2],"comparison_method_a":pair.get("method_a"),"comparison_method_b":pair.get("method_b"),
                                        "budget_label":label,"metric":"paired_difference_percentage_points","lower":ci[0],"upper":ci[1],
                                        "conditional_scope":"95% pointwise interval conditional on fitted methods and fixed references"})
                else:
                    raise ValueError(f"unsupported accepted test completion schema: {schema}")
    return intervals


def build_export(reviews_snapshot: dict[str, Any], registration: dict[str, Any], *, reviews_path: Path,
                 reviews_sha256: str, registration_path: Path, registration_sha256: str) -> dict[str, Any]:
    joined = _validate_cell_join(registration, reviews_snapshot)
    matrix_cells: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    interval_rows: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    for registered_cell in registration["cells"]:
        key = _cell_key(registered_cell["dataset"], registered_cell["training_size"], registered_cell["method"])
        review_cell = joined[key]
        matrix_cells.append({
            "dataset": key[0], "training_rows": key[1], "method": key[2],
            "status": review_cell.get("status", "unreviewed"),
            "note": review_cell.get("note", "No root review note recorded."),
            "pilot_only": key[1] == 524_288,
            "comparative_claim_eligible_by_size": key[1] >= COMPARATIVE_MIN_ROWS,
            "registered_cell": registered_cell,
            "review_bindings": {name: value for name, value in review_cell.items()
                                if name.endswith(("_review", "_reviews")) or name.endswith("_acceptance")},
        })

        interval_rows.extend(_accepted_report_intervals(review_cell, key))

        for kind in ("public", "test"):
            closure_path, closure, closure_sha, acceptance_basis = _closure_panels(review_cell, kind)
            if closure is None:
                continue
            selected_panels = _panels_for_cell(closure, key, kind)
            if not selected_panels:
                raise ValueError(f"{kind} closure has no panels for matrix cell {key}")
            # Root's passed closure attests its panel-level coordinate,
            # arithmetic and execution review. We independently check all
            # directly bound metadata and summary hashes before export.
            for panel in selected_panels:
                panel_evidence = _validate_panel_reviews(panel, kind, acceptance_basis or kind, key)
                summary_ref = panel["summary"]
                _, summary = checked_ref(summary_ref, label="accepted panel summary")
                identity = summary.get("comparison_identity") or {}
                role = identity.get("query_role")
                if kind == "test" and role != "test_queries":
                    raise ValueError("test execution closure contains a non-test query role")
                if kind == "public" and role == "test_queries":
                    raise ValueError("public execution closure contains test queries")
                panel_name = identity.get("reference_panel")
                ref_count = identity.get("reference_count")
                for budget_row in _summary_budget_rows(summary):
                    score_rows.append({
                        "dataset": key[0], "training_rows": key[1], "method": key[2],
                        "dimension": identity.get("map_dimensions"),
                        "query_role": role, "reference_panel": panel_name,
                        "reference_count": ref_count, "panel_kind": kind,
                        "claim_scope": "pilot_only" if key[1] == 524_288 else "registered_size",
                        "mean_recall": budget_row["mean_recall"],
                        "mean_conditional_recall_query_mean": budget_row["mean_conditional_recall_query_mean"],
                        "mean_conditional_recall_mass_weighted": budget_row["mean_conditional_recall_mass_weighted"],
                        "mean_requested_budget_over_full_reference_count": budget_row["mean_requested_budget_over_full_reference_count"],
                        "mean_actual_budget_over_eligible_reference_count": budget_row["mean_actual_budget_over_eligible_reference_count"],
                        "overall_mean_coverage": budget_row["overall_mean_coverage"],
                        "mean_excluded_mass": budget_row["mean_excluded_mass"],
                        "queries": budget_row["queries"], "budget_label": budget_row["budget_label"],
                        "budget_kind": budget_row["budget_kind"], "budget_value": budget_row["budget_value"],
                        "accepted_interval_available": False,
                    })
                evidence.append({
                    "dataset": key[0], "training_rows": key[1], "method": key[2],
                    "panel_kind": kind, "reference_panel": panel_name,
                    "acceptance_basis": acceptance_basis,
                    "execution_closure": {"path": closure_path, "sha256": closure_sha},
                    "summary": summary_ref,
                    "coordinate_arithmetic_and_array_bindings": panel_evidence,
                })

    # Mark score rows only when an accepted report contains an exact matching
    # interval tuple. Never infer or calculate uncertainty in this exporter.
    unique: dict[str, dict[str, Any]] = {}
    by_identity: dict[tuple[Any, ...], str] = {}
    for row in interval_rows:
        identity_fields = (
            "source", "dataset", "training_rows", "method", "comparison_method_a",
            "comparison_method_b", "query_role", "reference_panel", "cohort_dimension",
            "cohort", "budget_label", "metric", "report_sha256", "root_review_sha256",
            "numerical_review_sha256")
        if ((row.get("metric") == "absolute_mean_recall" and
             row.get("cohort_dimension") == "pooled") or
                (row.get("metric") == "paired_difference_percentage_points" and
                 row.get("cohort_dimension") == "pooled" and row.get("cohort") == "__all__")):
            # Absolute intervals in these reports are pooled even when a
            # report repeats them alongside several cohort-specific results.
            identity_fields = tuple(field for field in identity_fields
                                    if field not in ("cohort_dimension", "cohort"))
        identity = tuple(row.get(field) for field in identity_fields)
        encoded = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if identity in by_identity and by_identity[identity] != encoded:
            raise ValueError(f"conflicting interval records share identity {identity}")
        by_identity[identity] = encoded
        unique[encoded] = row
    interval_rows = list(unique.values())
    interval_keys = {(r["dataset"], r["training_rows"], r["method"], r["query_role"],
                      r["reference_panel"], r["budget_label"], r["metric"])
                     for r in interval_rows}
    for row in score_rows:
        row["accepted_interval_available"] = (
            row["dataset"], row["training_rows"], row["method"], row["query_role"],
            row["reference_panel"], row["budget_label"], "absolute_mean_recall") in interval_keys

    return {
        "schema": "latent-basemap-accepted-results-export-v8",
        "source_snapshot": {"path": str(reviews_path.resolve()), "sha256": reviews_sha256},
        "registration": {"path": str(registration_path.resolve()), "sha256": registration_sha256,
                          "registered_cells": len(registration["cells"])},
        "claim_policy": {
            "pilot_training_rows": 524_288,
            "pilot_label": "pilot_only",
            "comparative_claim_min_training_rows": COMPARATIVE_MIN_ROWS,
            "comparative_claims_by_size": "eligible only at or above the registered 2M threshold; this export makes no comparative claim",
            "statistics": "copied from accepted summaries and reports; no rescore, recomputation, interpolation, or outcome-based selection",
            "unavailable_intervals": "explicitly false in score rows; only intervals copied from passed report reviews/closures are included",
        },
        "matrix": {"registered_cell_count": len(matrix_cells), "cells": matrix_cells},
        "score_rows": score_rows,
        "accepted_report_intervals": interval_rows,
        "evidence_inventory": evidence,
    }


def write_export(export: dict[str, Any], out_dir: Path, *, reviews_source: Path, reviews_start_sha: str) -> None:
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite export directory: {out_dir}")
    if sha256_file(reviews_source) != reviews_start_sha:
        raise ValueError("reviews snapshot changed during export")
    out_dir.mkdir(parents=True)
    snapshot_path = out_dir / "reviews-snapshot.json"
    shutil.copyfile(reviews_source, snapshot_path)
    if sha256_file(snapshot_path) != reviews_start_sha:
        raise ValueError("captured review snapshot differs from source")
    export["source_snapshot"]["captured_copy"] = {
        "path": str(snapshot_path), "sha256": reviews_start_sha,
    }
    with (out_dir / "accepted-results.json").open("w", encoding="utf-8") as stream:
        json.dump(export, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    fields = sorted({key for row in export["score_rows"] for key in row}) if export["score_rows"] else [
        "dataset", "training_rows", "method", "dimension", "query_role", "reference_panel",
        "reference_count", "panel_kind", "claim_scope", "budget_label", "budget_kind", "budget_value",
        "mean_recall", "overall_mean_coverage", "accepted_interval_available",
    ]
    with (out_dir / "accepted-scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows({key: json.dumps(value, sort_keys=True, separators=(",", ":"))
                           if isinstance(value, (dict, list)) else value
                           for key, value in row.items()} for row in export["score_rows"])
    interval_fields = sorted({key for row in export["accepted_report_intervals"] for key in row}) if export["accepted_report_intervals"] else [
        "source", "dataset", "training_rows", "query_role", "reference_panel", "cohort_dimension",
        "cohort", "method", "budget_label", "metric", "lower", "upper", "conditional_scope",
    ]
    with (out_dir / "accepted-report-intervals.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=interval_fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows({key: json.dumps(value, sort_keys=True, separators=(",", ":"))
                           if isinstance(value, (dict, list)) else value
                           for key, value in row.items()} for row in export["accepted_report_intervals"])
    with (out_dir / "evidence-inventory.json").open("w", encoding="utf-8") as stream:
        json.dump({"schema": "latent-basemap-accepted-results-evidence-v7",
                   "source_snapshot": export["source_snapshot"],
                   "registration": export["registration"],
                   "panels": export["evidence_inventory"]},
                  stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    with (out_dir / "matrix-status.json").open("w", encoding="utf-8") as stream:
        json.dump({"schema": "latent-basemap-registered-matrix-status-v1",
                   **export["matrix"], "claim_policy": export["claim_policy"]},
                  stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    if sha256_file(reviews_source) != reviews_start_sha:
        raise ValueError("reviews snapshot changed before export finalization")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    reviews_path = args.reviews.resolve()
    registration_path = args.registration.resolve()
    reviews_sha = sha256_file(reviews_path)
    registration_sha = sha256_file(registration_path)
    reviews = load_json(reviews_path)
    registration = load_json(registration_path)
    export = build_export(reviews, registration, reviews_path=reviews_path,
                          reviews_sha256=reviews_sha, registration_path=registration_path,
                          registration_sha256=registration_sha)
    write_export(export, args.out_dir.resolve(), reviews_source=reviews_path, reviews_start_sha=reviews_sha)


if __name__ == "__main__":
    main()
