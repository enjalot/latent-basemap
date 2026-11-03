"""OA512 compatibility runner v2 for the frozen registered report implementation.

This version requires the metadata-normalization proof for the OA512 legacy fit
receipt alias. All report calculations remain delegated unchanged to frozen v3.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from . import method_comparison_report_adapter_v3 as adapter
except ImportError:
    import method_comparison_report_adapter_v3 as adapter


def _sha(path):
    return adapter.file_sha256(path)


def _resolve(base, value):
    p = Path(value)
    return (p if p.is_absolute() else base / p).resolve()


def _check_file(record, label):
    path = Path(record["path"]).resolve()
    if not path.is_file() or _sha(path) != record.get("sha256"):
        raise ValueError(f"{label} file binding mismatch: {path}")
    return path


def _manifest_array(manifest, manifest_path, section, role):
    raw = manifest.get(section, {}).get(role)
    if raw is None:
        raise ValueError(f"role manifest lacks {section}[{role}]")
    path = Path(raw)
    path = (path if path.is_absolute() else manifest_path.parent / path).resolve()
    sha_key = {"role_id_arrays": "role_id_sha256", "role_arrays": "role_array_sha256"}[
        section
    ]
    declared = manifest.get(sha_key, {}).get(role)
    return path, declared


def query_ids_content_sha256(ids):
    """Match metrics.array_sha256's canonical int64 stable-ID identity."""
    qid = np.ascontiguousarray(np.asarray(ids, dtype=np.int64))
    content_hash = hashlib.sha256()
    content_hash.update(str(qid.dtype).encode())
    content_hash.update(json.dumps(qid.shape).encode())
    content_hash.update(memoryview(qid).cast("B"))
    return content_hash.hexdigest()


def canonicalize_report_cohort_labels(values):
    """Map source-receipt missing sentinel to the frozen metrics unknown token."""
    labels = np.asarray(values)
    if labels.dtype.kind not in "US":
        raise ValueError("registered report cohort labels must be text")
    if np.any(labels == "__missing__"):
        labels = labels.astype(str, copy=True)
        labels[labels == "__missing__"] = "__unknown__"
    return labels


def _panel_review_map(review_path):
    review = json.loads(review_path.read_text())
    if review.get("status") != "passed" or review.get("failures"):
        raise ValueError(f"review did not pass cleanly: {review_path}")
    panels = {}
    for panel in review.get("panels", []):
        summary = panel.get("summary", {})
        path = summary.get("path")
        if path:
            key = str(Path(path).resolve())
            if key in panels:
                raise ValueError(f"duplicate panel summary in review: {key}")
            panels[key] = panel
    return review, panels


def _array_hashes_for_summary(
    summary_path, summary, review_panel, execution, *, verify_bytes
):
    result = {}
    array_records = review_panel.get("score_array_files", {})
    if not array_records:
        # Older per-panel OA receipts bind source arrays in summary identity.
        array_records = summary.get("identity", {}).get("input_sha256", {})
    for name, relative in summary.get("arrays", {}).items():
        array_path = (summary_path.parent / relative).resolve()
        reviewed = array_records.get(name)
        if isinstance(reviewed, dict):
            reviewed_path, reviewed_sha = reviewed.get("path"), reviewed.get("sha256")
            if reviewed_path and Path(reviewed_path).resolve() != array_path:
                raise ValueError(f"reviewed array path differs for {name}")
        else:
            # Per-panel OA receipts use a flat absolute-path -> SHA map in the
            # summary identity rather than bundle-style array records.
            reviewed_path = None
            reviewed_sha = (
                array_records.get(str(array_path)) if reviewed is None else reviewed
            )
        if not array_path.is_file() or not reviewed_sha:
            raise ValueError(f"array lacks a review binding: {name}")
        if verify_bytes and _sha(array_path) != reviewed_sha:
            raise ValueError(f"score array SHA changed since review: {array_path}")
        if execution is not None:
            checked = execution.get("checked_files", {}).get(str(array_path))
            if checked != reviewed_sha:
                raise ValueError(
                    f"execution closure does not bind score array: {array_path}"
                )
        array_header = np.load(array_path, mmap_mode="r", allow_pickle=False)
        result[name] = {
            "path": str(array_path),
            "sha256": reviewed_sha,
            "bytes": array_path.stat().st_size,
            "shape": list(array_header.shape),
            "dtype": str(array_header.dtype),
        }
    return result


def _fit_artifact_binding(user, panel, campaign_root):
    """Resolve the legacy fit key only with exact accepted-artifact proof."""
    if "fit_receipt" in user or "fit_receipt_sha256" in user:
        if not user.get("fit_receipt") or not user.get("fit_receipt_sha256"):
            raise ValueError("present primary fit receipt is incomplete; legacy fallback is forbidden")
        path = _resolve(campaign_root, user["fit_receipt"])
        digest = user["fit_receipt_sha256"]
        proof = None
    elif "fit_complete_receipt" in user or "fit_complete_receipt_sha256" in user:
        if not user.get("fit_complete_receipt") or not user.get("fit_complete_receipt_sha256"):
            raise ValueError("legacy fit receipt path/hash binding is incomplete")
        path = _resolve(campaign_root, user["fit_complete_receipt"])
        digest = user["fit_complete_receipt_sha256"]
        staged = panel.get("fit_receipt", {})
        manager_fit = panel.get("manager_reviewed_fit_receipt", {})
        legacy_fields = panel.get("legacy_fit_metadata_fields", {})
        if (staged.get("sha256") != digest
                or legacy_fields.get("path_field") != "fit_complete_receipt"
                or _resolve(campaign_root, legacy_fields.get("selected_path", "")) != path
                or legacy_fields.get("accepted_reviewed_path") != manager_fit.get("path")
                or legacy_fields.get("same_bytes_as_accepted_review") is not True):
            raise ValueError("legacy fit artifact differs from staged path/hash proof")
        fit_review_binding = panel.get("fit_review", {})
        fit_review_path = _check_file(fit_review_binding, "accepted fit review")
        fit_review = json.loads(fit_review_path.read_text())
        manager_path = _resolve(campaign_root, manager_fit.get("path", ""))
        if (
            fit_review.get("status") != "passed"
            or fit_review.get("failures")
            or fit_review.get("fit_receipt") != manager_fit
            or manager_fit.get("sha256") != digest
            or not manager_path.is_file()
            or _sha(manager_path) != digest
            or panel.get("fit_alias_sha256_equivalent") is not True
        ):
            raise ValueError(
                "legacy fit alias lacks exact manager-reviewed artifact equivalence"
            )
        proof = {
            "legacy_path_field": "fit_complete_receipt",
            "legacy_sha_field": "fit_complete_receipt_sha256",
            "summary_fit_artifact": {"path": str(path), "sha256": digest},
            "manager_reviewed_artifact": {"path": str(manager_path), "sha256": digest},
            "accepted_fit_review": fit_review_binding,
            "same_bytes_sha256": True,
        }
    else:
        raise ValueError("score is not bound to a supported fit receipt")
    if not path.is_file() or not digest or _sha(path) != digest:
        raise ValueError("score is not bound to a live fit receipt")
    if panel.get("fit_receipt_sha256") != digest:
        raise ValueError("fit receipt differs from staged input binding")
    return path, digest, proof


def validate_cell(cell, registration, campaign_root, *, load_values=False):
    dataset = cell["dataset_id"]
    method = cell["method"]
    manifest_path = _check_file(cell["role_manifest"], f"{dataset} role manifest")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("manifest_id") != cell.get("manifest_id"):
        raise ValueError(f"{dataset}/{method}: role manifest ID mismatch")
    if manifest.get("identity_status") != "verified":
        raise ValueError(f"{dataset}/{method}: role manifest is not verified")
    audit_path = _check_file(cell["role_audit"], "independent role audit")
    role_audit = json.loads(audit_path.read_text())
    audit_matches = (
        role_audit.get("status") == "passed"
        and role_audit.get("manifest_id") == cell["manifest_id"]
        and role_audit.get("manifest_sha256") == cell["role_manifest"]["sha256"]
    )
    if not audit_matches:
        derivation_rec = cell.get("role_audit_derivation")
        if not derivation_rec:
            raise ValueError("independent role audit does not pass for this manifest")
        derivation_path = _check_file(derivation_rec, "role audit derivation")
        derivation = json.loads(derivation_path.read_text())
        if (
            derivation.get("status")
            not in {
                "verified_metadata_only_derivative",
                "metadata_only_derived_manifest",
            }
            or derivation.get("derived_manifest", {}).get("manifest_id")
            != cell["manifest_id"]
            or derivation.get("derived_manifest", {}).get("sha256")
            != cell["role_manifest"]["sha256"]
            or derivation.get("parent_manifest", {}).get("manifest_id")
            != role_audit.get("manifest_id")
            or derivation.get("parent_manifest", {}).get("sha256")
            != role_audit.get("manifest_sha256")
        ):
            raise ValueError(
                "role audit derivation does not connect the accepted parent and derived manifest"
            )
        comparison = derivation.get("parent_identity_comparison", {})
        if not all(
            comparison.get(k) is True
            for k in (
                "role_array_sha256_unchanged",
                "role_id_sha256_unchanged",
                "identity_component_sha256_unchanged",
            )
        ):
            raise ValueError(
                "role audit derivation lacks exact role/group preservation checks"
            )
    cohort_defs = cell.get("cohorts", {})
    if not cohort_defs and cell.get("cohort"):
        cohort_defs = {cell["cohort"].get("dimension", "cohort"): cell["cohort"]}
    cohort_values = {}
    for dimension, cohort in cohort_defs.items():
        cohort_receipt_path = _check_file(
            cohort["receipt"], f"{dimension} cohort receipt"
        )
        receipt = json.loads(cohort_receipt_path.read_text())
        labels_path = _check_file(cohort["labels"], f"{dimension} cohort labels")
        role_record = receipt.get("role_manifest", {})
        if role_record.get("manifest_id") != cell["manifest_id"]:
            raise ValueError("cohort receipt is bound to another role manifest")
        if role_record.get("sha256") != cell["role_manifest"]["sha256"]:
            raise ValueError("cohort receipt is bound to another manifest file")
        entry = (
            receipt.get("roles", {})
            .get("dev_queries", {})
            .get("dimensions", {})
            .get(dimension, {})
            .get("labels", {})
        )
        if (
            entry.get("path") != str(labels_path)
            or entry.get("sha256") != cohort["labels"]["sha256"]
        ):
            raise ValueError(f"{dimension} labels are not bound by the cohort receipt")
        cohort_values[dimension] = canonicalize_report_cohort_labels(
            np.load(labels_path, mmap_mode="r", allow_pickle=False)
        )

    panel_map = {}
    execution = None
    bundle_record = cell.get("bundle_review")
    if bundle_record:
        bundle_path = _check_file(bundle_record, "score bundle review")
        _, panel_map = _panel_review_map(bundle_path)
    execution_record = cell.get("execution_review")
    if execution_record:
        execution_path = _check_file(execution_record, "execution closure review")
        execution = json.loads(execution_path.read_text())
        if execution.get("status") != "passed" or execution.get("failures"):
            raise ValueError("score execution closure review is not a clean pass")

    outputs = {}
    loaded = {}
    for panel in cell["panels"]:
        summary_path = _check_file(panel["summary"], "score summary")
        summary = json.loads(summary_path.read_text())
        identity = summary.get("comparison_identity", {})
        user = summary.get("identity", {}).get("config", {}).get("user", {})
        if user.get("dataset_id") != dataset or identity.get("method") != method:
            raise ValueError("score identity disagrees with input cell")
        if identity.get("query_role") != panel["query_role"]:
            raise ValueError("score query role disagrees with input cell")
        if identity.get("training_rows") != int(cell["training_rows"]):
            raise ValueError("score training dose disagrees with input cell")
        source_panel = panel.get("source_reference_panel", panel["reference_panel"])
        if identity.get("reference_panel") != source_panel:
            raise ValueError("score reference panel disagrees with input cell")
        fit_path, fit_sha, fit_alias_proof = _fit_artifact_binding(
            user, panel, campaign_root
        )
        if panel.get("review"):
            review_path = _check_file(panel["review"], "per-panel score review")
            review = json.loads(review_path.read_text())
            if review.get("status") != "passed" or review.get("failures"):
                raise ValueError(f"per-panel review not clean: {review_path}")
            if str(Path(review.get("summary_path", "")).resolve()) != str(summary_path):
                raise ValueError("per-panel review names a different score summary")
            if review.get("summary_sha256") != panel["summary"]["sha256"]:
                raise ValueError("per-panel review summary hash differs")
            review_panel = {}
            array_records = summary.get("identity", {}).get("input_sha256", {})
            review_panel["score_array_files"] = {
                name: {
                    "path": str((summary_path.parent / rel).resolve()),
                    "sha256": array_records.get(name),
                }
                for name, rel in summary.get("arrays", {}).items()
            }
        else:
            review_panel = panel_map.get(str(summary_path))
            if review_panel is None:
                raise ValueError(
                    f"summary missing from accepted bundle review: {summary_path}"
                )
            if (
                review_panel.get("summary", {}).get("sha256")
                != panel["summary"]["sha256"]
            ):
                raise ValueError("bundle review summary hash differs")
        array_bindings = _array_hashes_for_summary(
            summary_path, summary, review_panel, execution, verify_bytes=load_values
        )
        headers = array_bindings
        required_headers = {
            "budget_labels",
            "recall",
            "coverage",
            "truth_offsets",
            "truth_ids",
            "truth_weights",
            "rank_min_one_based",
            "rank_max_one_based",
        }
        if not required_headers.issubset(headers):
            raise ValueError("score review does not bind all report-required arrays")
        recall_shape = headers["recall"]["shape"]
        n_query = recall_shape[0] if len(recall_shape) == 2 else -1
        truth_shape = headers["truth_ids"]["shape"]
        if (
            len(recall_shape) != 2
            or recall_shape[1] != 6
            or headers["coverage"]["shape"] != [n_query]
            or headers["truth_offsets"]["shape"] != [n_query + 1]
            or len(truth_shape) != 1
            or headers["truth_weights"]["shape"] != truth_shape
            or headers["rank_min_one_based"]["shape"] != truth_shape
            or headers["rank_max_one_based"]["shape"] != truth_shape
        ):
            raise ValueError(
                "score NPY headers do not satisfy six-budget ragged truth dimensions"
            )
        labels = np.load(
            headers["budget_labels"]["path"], mmap_mode="r", allow_pickle=False
        )
        adapter.registered_budget_columns(registration, labels)

        role_binding = cell["query_roles"][panel["query_role"]]
        manifest_role = role_binding["manifest_role"]
        expected_ids, expected_ids_sha = _manifest_array(
            manifest, manifest_path, "role_id_arrays", manifest_role
        )
        expected_rows, expected_rows_sha = _manifest_array(
            manifest, manifest_path, "role_arrays", manifest_role
        )
        ids_path = _check_file(role_binding["ids"], "ordered query IDs")
        rows_path = _check_file(role_binding["rows"], "ordered query source rows")
        if (
            ids_path != expected_ids
            or rows_path != expected_rows
            or role_binding["ids"]["sha256"] != expected_ids_sha
            or role_binding["rows"]["sha256"] != expected_rows_sha
        ):
            raise ValueError(
                "query ID/selector bindings do not match the audited manifest role"
            )
        ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
        rows = np.load(rows_path, mmap_mode="r", allow_pickle=False)
        if ids.ndim != 1 or rows.shape != ids.shape:
            raise ValueError("query role selector and ID arrays are malformed")
        prefix = role_binding.get("prefix_rows")
        if prefix is not None:
            if not isinstance(prefix, int) or prefix < 1 or prefix > len(ids):
                raise ValueError("query role prefix is outside the bound role array")
            ids, rows = ids[:prefix], rows[:prefix]
            if (
                panel["query_role"] != "fitted_train_prefix4096"
                or prefix != 4096
                or manifest_role != "train_512k"
            ):
                raise ValueError(
                    "only the registered first 4096 rows of train_512k may represent fitted queries"
                )
        elif panel["query_role"] == "fitted_train_prefix4096":
            raise ValueError(
                "fitted queries must be the exact registered train_512k prefix"
            )
        content_sha = query_ids_content_sha256(ids)
        if content_sha != identity.get("query_ids_sha256"):
            raise ValueError("score query ID order differs from audited role sidecar")
        if panel["query_role"] == "dev_queries":
            for dimension, labels in cohort_values.items():
                if labels.shape != ids.shape:
                    raise ValueError(f"dev cohort labels are not aligned: {dimension}")
        groups_binding = role_binding.get("groups")
        groups = None
        if groups_binding:
            groups_path = _check_file(groups_binding, "query family groups")
            audit_group_role = (
                "dev_queries"
                if panel["query_role"] == "dev_queries"
                else "fitted_queries"
            )
            audited_group = role_audit.get("query_identity_groups", {}).get(
                audit_group_role, {}
            )
            if (
                Path(audited_group.get("path", "")).resolve() != groups_path
                or audited_group.get("sha256") != groups_binding["sha256"]
            ):
                raise ValueError(
                    "family group sidecar is not bound by the accepted role audit"
                )
            groups = np.load(groups_path, mmap_mode="r", allow_pickle=False)
            if groups.shape != ids.shape:
                raise ValueError("query family group sidecar is not aligned")
        else:
            raise ValueError("reporting requires a bound query-family group sidecar")
        output_key = f"{panel['query_role']}::{panel['reference_panel']}"
        outputs[output_key] = {
            "summary_path": str(summary_path),
            "summary_sha256": panel["summary"]["sha256"],
            "fit_receipt_path": str(fit_path),
            "fit_receipt_sha256": fit_sha,
            "query_ids_path": str(ids_path),
            "query_ids_file_sha256": role_binding["ids"]["sha256"],
            "query_ids_content_sha256": content_sha,
            "query_rows_path": str(rows_path),
            "query_rows_sha256": role_binding["rows"]["sha256"],
            "groups_path": str(groups_binding["path"]) if groups_binding else None,
            "groups_sha256": groups_binding["sha256"] if groups_binding else None,
            "fit_alias_normalization": fit_alias_proof,
            "arrays": array_bindings,
        }
        if load_values:
            # The complete byte rehash above happens before any numeric values
            # are loaded into the report calculation.
            result = {
                name: np.load(record["path"], allow_pickle=False)
                for name, record in array_bindings.items()
            }
            normalized_identity = dict(identity)
            normalized_identity["reference_panel"] = panel["reference_panel"]
            result["comparison_identity"] = normalized_identity
            result["dataset_id"] = dataset
            result["model_identity_sha256"] = fit_sha
            loaded[output_key] = {
                "result": result,
                "groups": groups,
                "cohorts": cohort_values
                if panel["query_role"] == "dev_queries"
                else None,
            }
    return {"cell": cell, "panels": outputs, "loaded": loaded}


def validate_bundle(bundle_path, *, load_values=False):
    path = Path(bundle_path).resolve()
    bundle = json.loads(path.read_text())
    if bundle.get("schema") != "benchmark-method-comparison-input-bundle-v1":
        raise ValueError("unsupported report input bundle")
    root = Path(bundle["campaign_root"]).resolve()
    if bundle.get("dataset_id") == "openalex-denseon" and bundle.get("training_rows") == 524288:
        proof = bundle.get("normalization_proof", {})
        if (bundle.get("status") != "normalized_pending_report_job_admission"
                or proof.get("schema") != "openalex512-legacy-report-input-normalization-proof-v1"
                or proof.get("panel_count") != 18
                or proof.get("score_arrays_recomputed") is not False
                or proof.get("report_math_changed") is not False):
            raise ValueError("OA512 input bundle lacks the required legacy normalization proof")
        source_bundle = proof.get("source_bundle", {})
        accepted_review = proof.get("score_bundle_review", {})
        for label, rec in (("normalization source bundle", source_bundle),
                           ("normalization score bundle review", accepted_review)):
            path = Path(rec.get("path", ""))
            if not path.is_absolute() or not path.is_file() or not rec.get("sha256") or _sha(path) != rec["sha256"]:
                raise ValueError(f"{label} binding changed")
        if bundle.get("accepted_score_bundle_review") != accepted_review:
            raise ValueError("normalized bundle accepted-review binding differs")
        fit_proofs = proof.get("fit_receipt_byte_proofs", [])
        if len(fit_proofs) != 18 or any(item.get("exact_byte_equivalence") is not True for item in fit_proofs):
            raise ValueError("normalized bundle lacks all 18 exact fit-receipt byte proofs")
        expected_fit_proofs = set()
        for cell in bundle.get("cells", []):
            if cell.get("bundle_review") != accepted_review:
                raise ValueError("cell score-bundle review differs from normalization proof")
            for panel in cell.get("panels", []):
                expected_fit_proofs.add((cell.get("method"), panel.get("query_role"),
                                         panel.get("source_reference_panel", panel.get("reference_panel")),
                                         panel.get("summary", {}).get("path"),
                                         panel.get("summary", {}).get("sha256")))
        actual_fit_proofs = set()
        for item in fit_proofs:
            summary_rec = item.get("summary", {})
            actual_fit_proofs.add((item.get("method"), item.get("query_role"), item.get("reference_panel"),
                                   summary_rec.get("path"), summary_rec.get("sha256")))
        if actual_fit_proofs != expected_fit_proofs:
            raise ValueError("normalization fit proofs do not cover the exact 18 bound panels")
    regrec = bundle["reporting_registration"]
    regpath = _check_file(regrec, "reporting registration")
    registration = json.loads(regpath.read_text())
    if registration.get("schema") != "benchmark-development-reporting-v1":
        raise ValueError("unexpected report registration")
    cells = [
        validate_cell(c, registration, root, load_values=load_values)
        for c in bundle["cells"]
    ]
    return bundle, registration, cells


def build_report(bundle_path, output_path):
    bundle, registration, cells = validate_bundle(bundle_path, load_values=True)
    if Path(output_path).exists():
        raise FileExistsError(f"refusing to overwrite report output: {output_path}")
    by_method = {record["cell"]["method"]: record for record in cells}
    if len(by_method) != len(cells):
        raise ValueError("one report bundle may contain each method only once")
    control = by_method["U2-d"]
    comparisons = []
    for candidate_name in ("N2", "U2-n60"):
        candidate = by_method.get(candidate_name)
        if candidate is None:
            continue
        for panel in bundle["reference_panels"]:
            a = candidate["loaded"][f"dev_queries::{panel}"]
            b = control["loaded"][f"dev_queries::{panel}"]
            if not np.array_equal(a["groups"], b["groups"]):
                raise ValueError("methods use different dev family-group ordering")
            if set(a["cohorts"]) != set(b["cohorts"]):
                raise ValueError("methods use different frozen dev cohort dimensions")
            for dimension, labels in a["cohorts"].items():
                if not np.array_equal(labels, b["cohorts"][dimension]):
                    raise ValueError("methods use different frozen dev cohort ordering")
                comparisons.append(
                    {
                        "candidate": candidate_name,
                        "control": "U2-d",
                        "reference_panel": panel,
                        "query_role": "dev_queries",
                        "cohort_dimension": dimension,
                        "report": adapter.report_pair(
                            a["result"],
                            b["result"],
                            registration,
                            groups=a["groups"],
                            cohort_labels=labels,
                        ),
                    }
                )
    gaps = []
    for method, record in by_method.items():
        for panel in bundle["reference_panels"]:
            d = record["loaded"][f"dev_queries::{panel}"]["result"]
            f = record["loaded"][f"fitted_train_prefix4096::{panel}"]["result"]
            gaps.append(
                {
                    "method": method,
                    "reference_panel": panel,
                    "budgets": adapter.fitted_vs_dev_descriptive_gap(d, f),
                }
            )
    report = {
        "schema": "benchmark-method-comparison-report-v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "input_bundle": {
            "path": str(Path(bundle_path).resolve()),
            "sha256": _sha(bundle_path),
        },
        "reporting_registration": bundle["reporting_registration"],
        "validated_inputs": [
            {
                "dataset_id": c["cell"]["dataset_id"],
                "method": c["cell"]["method"],
                "manifest_id": c["cell"]["manifest_id"],
                "panels": c["panels"],
            }
            for c in cells
        ],
        "comparison_results": comparisons,
        "fitted_vs_dev_descriptive_gaps": gaps,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return report


def metadata_preflight(bundle_path, output_path):
    if Path(output_path).exists():
        raise FileExistsError(f"refusing to overwrite preflight output: {output_path}")
    bundle, registration, cells = validate_bundle(bundle_path, load_values=False)
    receipt = {
        "schema": "benchmark-method-comparison-runner-metadata-preflight-v1",
        "status": "passed",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "reviews, full file hashes, role/cohort identity and score array headers; score values not loaded",
        "cohort_missing_label_adapter": "__missing__ is mapped to frozen metrics token __unknown__; raw source label arrays remain unchanged and hash-bound",
        "runner_sha256": _sha(__file__),
        "adapter_sha256": _sha(Path(adapter.__file__).resolve()),
        "input_bundle": {
            "path": str(Path(bundle_path).resolve()),
            "sha256": _sha(bundle_path),
        },
        "registration": {
            "path": bundle["reporting_registration"]["path"],
            "sha256": bundle["reporting_registration"]["sha256"],
        },
        "methods": [
            {
                "dataset_id": c["cell"]["dataset_id"],
                "method": c["cell"]["method"],
                "manifest_id": c["cell"]["manifest_id"],
                "verified_panels": c["panels"],
            }
            for c in cells
        ],
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-bundle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if args.metadata_only:
        metadata_preflight(args.input_bundle, args.output)
    else:
        build_report(args.input_bundle, args.output)


if __name__ == "__main__":
    main()
