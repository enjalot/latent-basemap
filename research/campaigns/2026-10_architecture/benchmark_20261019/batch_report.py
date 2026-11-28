"""Rebuild registered reports from an explicit, hash-bound score inventory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from .report import (bind_registered_diagnostics, compare_methods,
                         coordinate_collapse_diagnostics, exact_geometry_diagnostics,
                         make_registered_report, make_report)
    from .truth import array_sha256
except ImportError:  # pragma: no cover
    from report import (bind_registered_diagnostics, compare_methods,
                        coordinate_collapse_diagnostics, exact_geometry_diagnostics,
                        make_registered_report, make_report)
    from truth import array_sha256


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _ordered_ids_digest(ids):
    """Match score_exact's ordered-ID digest, independent of source file dtype.

    The IDs are byte-bound separately by their artifact SHA and compared in
    their registered order. This digest intentionally uses the scorer's
    canonical int64 representation so uint32/uint64 role files yield the same
    identity as the scorer without weakening the file or value checks.
    """
    return array_sha256(np.asarray(ids, dtype=np.int64))


def _load_score(entry):
    summary_path = Path(entry["summary_path"]).resolve()
    expected_summary_sha = entry.get("summary_sha256")
    if not expected_summary_sha or file_sha256(summary_path) != expected_summary_sha:
        raise ValueError("score summary is missing its expected SHA or differs from it")
    path = summary_path
    summary = json.loads(path.read_text())
    expected_arrays = entry.get("arrays_sha256")
    if not isinstance(expected_arrays, dict) or set(expected_arrays) != set(summary["arrays"]):
        raise ValueError("score entry must bind every saved array SHA exactly once")
    arrays = {}
    for key, filename in summary["arrays"].items():
        array_path = (path.parent / filename).resolve()
        if file_sha256(array_path) != expected_arrays[key]:
            raise ValueError(f"score array SHA mismatch: {key}")
        arrays[key] = np.load(array_path, mmap_mode="r", allow_pickle=False)
    result = {**arrays, "budgets": np.asarray(summary["budgets"]),
              "comparison_identity": summary["comparison_identity"],
              "identity": summary.get("identity", {}),
              "source_role_identity": summary.get("source_role_identity", {})}
    return path, summary, result


def _hash_bound_groups(spec, query_count):
    path = Path(spec["query_groups_path"]).resolve()
    if file_sha256(path) != spec["query_groups_sha256"]:
        raise ValueError("query identity-group sidecar SHA mismatch")
    groups = np.load(path, mmap_mode="r", allow_pickle=False)
    if groups.ndim != 1 or len(groups) != query_count:
        raise ValueError("query identity groups do not align with score query order")
    return path, groups


def _prefix_ids_binding(prefix_receipt, ids_path, ids_sha256, role_manifest_sha256):
    """Resolve supported frozen fitted-prefix receipt schemas strictly.

    The three baseline pipelines wrote the same binding with different field
    names. Resolve those names while still requiring a path, byte hash, exact
    prefix count, and any declared manifest binding to agree.
    """
    receipt_ids = (prefix_receipt.get("query_ids")
                   or prefix_receipt.get("query_ids_path")
                   or prefix_receipt.get("ids_path"))
    receipt_sha = (prefix_receipt.get("query_ids_sha256")
                   or prefix_receipt.get("ids_sha256"))
    if (not receipt_ids or Path(receipt_ids).resolve() != ids_path
            or not receipt_sha or receipt_sha != ids_sha256
            or prefix_receipt.get("prefix_rows") != 4096):
        return False
    receipt_manifest_sha = (prefix_receipt.get("role_manifest_sha256")
                            or prefix_receipt.get("role_manifest_sha"))
    if receipt_manifest_sha is not None and receipt_manifest_sha != role_manifest_sha256:
        return False
    return True


def _role_path(value, manifest_path):
    """Resolve manifest-declared role paths against the manifest directory."""
    path = Path(value)
    if not path.is_absolute():
        path = Path(manifest_path).resolve().parent / path
    return path.resolve()


_PANEL_ALIASES = {
    # These labels were emitted by the first corrected Wiki N2 scoring pass.
    # They are report aliases only; validation below proves they refer to the
    # exact frozen role selectors before any cross-method comparison is made.
    "ref-heldout": "ref_heldout_1000000",
    "3x-train-512k": "train_union_proj_3x",
}


def _canonical_report_panel(panel, source_binding, manifest, manifest_path):
    """Normalize the two legacy labels only after proving exact role binding."""
    canonical = _PANEL_ALIASES.get(panel, panel)
    expected_roles = {
        "ref-train-512k": ["train_512k"],
        "ref_train_512k": ["train_512k"],
        "ref_heldout_1000000": ["ref_heldout"],
        "train_union_proj_3x": ["train_512k", "proj_1m"],
    }.get(canonical)
    if expected_roles is None:
        raise ValueError(f"unregistered reference panel: {panel!r}")
    actual = source_binding.get("reference_roles")
    if not isinstance(actual, list) or [row.get("role") for row in actual] != expected_roles:
        raise ValueError("reference panel alias does not bind the registered ordered source-role set")
    declared_arrays = manifest.get("role_arrays", {})
    declared_ids = manifest.get("role_id_arrays", {})
    array_hashes = manifest.get("role_array_sha256", {})
    id_hashes = manifest.get("role_id_sha256", {})
    for row, role in zip(actual, expected_roles):
        if role not in declared_arrays or role not in declared_ids:
            raise ValueError(f"manifest lacks source selector or IDs for registered role {role}")
        expected_rows = _role_path(declared_arrays[role], manifest_path)
        expected_ids = _role_path(declared_ids[role], manifest_path)
        if (row.get("rows_path") != str(expected_rows)
                or row.get("ids_path") != str(expected_ids)
                or row.get("rows_sha256") != array_hashes.get(role)
                or row.get("ids_sha256") != id_hashes.get(role)
                or row.get("rows") != int(manifest.get("role_sizes", {}).get(role, -1))
                or file_sha256(expected_rows) != row.get("rows_sha256")
                or file_sha256(expected_ids) != row.get("ids_sha256")):
            raise ValueError(f"reference role {role} differs from its audited manifest binding")
    return canonical


def _fitted_descriptive_gaps(loaded):
    """Summarize each unique fitted/dev cell pair across all saved budgets."""
    fitted_gaps = []
    gap_keys = sorted({(key[0], key[1], key[3]) for key in loaded})
    for train_rows, method, panel in gap_keys:
        dev_key = (train_rows, method, "dev_queries", panel)
        fitted_key = (train_rows, method, "fitted_train_prefix4096", panel)
        if dev_key not in loaded or fitted_key not in loaded:
            continue
        dev_result, _, _, dev_summary_path = loaded[dev_key]
        fit_result, _, _, fit_summary_path = loaded[fitted_key]
        if not np.array_equal(np.asarray(dev_result["budgets"]), np.asarray(fit_result["budgets"])):
            raise ValueError("fitted and dev descriptive-gap budgets differ")
        dev_labels = np.asarray(dev_result.get("budget_labels", dev_result["budgets"]))
        fit_labels = np.asarray(fit_result.get("budget_labels", fit_result["budgets"]))
        if not np.array_equal(dev_labels, fit_labels):
            raise ValueError("fitted and dev descriptive-gap budget labels differ")
        dev_recall = np.asarray(dev_result["recall"])
        fit_recall = np.asarray(fit_result["recall"])
        if (dev_recall.ndim != 2 or fit_recall.ndim != 2
                or dev_recall.shape[1] != len(dev_labels)
                or fit_recall.shape[1] != len(fit_labels)):
            raise ValueError("fitted and dev budget labels do not cover all score columns")
        differences = {}
        for index, label in enumerate(dev_labels):
            dev_values = dev_recall[:, index]
            fit_values = fit_recall[:, index]
            differences[str(label)] = {
                "dev_mean_recall": float(dev_values.mean()),
                "fitted_prefix_mean_recall": float(fit_values.mean()),
                "fitted_minus_dev_percentage_points": float(100 * (fit_values.mean() - dev_values.mean())),
            }
        fitted_gaps.append({
            "training_rows": int(train_rows), "method": method, "reference_panel": panel,
            "interpretation": "descriptive difference between fitted-prefix and dev query panels; not a paired estimate or held-out generalization claim",
            "dev_summary_path": str(dev_summary_path), "dev_summary_sha256": file_sha256(dev_summary_path),
            "fitted_summary_path": str(fit_summary_path), "fitted_summary_sha256": file_sha256(fit_summary_path),
            "budgets": differences,
        })
    return fitted_gaps


def _cohort_values(spec):
    label_path = Path(spec["cohort_labels_path"]).resolve()
    receipt_path = Path(spec["cohort_receipt_path"]).resolve()
    receipt = json.loads(receipt_path.read_text())
    if not spec.get("cohort_receipt_sha256") or file_sha256(receipt_path) != spec["cohort_receipt_sha256"]:
        raise ValueError("cohort receipt is missing its expected SHA or differs from it")
    if receipt.get("role_manifest_id") != spec.get("role_manifest_id"):
        raise ValueError("cohort labels receipt belongs to a different role manifest")
    if receipt.get("role_manifest_sha256") != spec.get("role_manifest_sha256"):
        raise ValueError("cohort labels receipt is not bound to the expected role manifest SHA")
    label_sha = file_sha256(label_path)
    if label_sha != spec.get("cohort_labels_sha256"):
        raise ValueError("cohort labels expected SHA mismatch")
    if receipt.get("outputs", {}).get(label_path.name, {}).get("sha256") != label_sha:
        raise ValueError("raw cohort labels are not bound by their extraction receipt")
    labels = np.load(label_path, mmap_mode="r", allow_pickle=False)
    return label_path, receipt_path, labels


def run_report_batch(spec_path: str | Path) -> dict:
    """Write method reports, paired comparisons, diagnostics, and completion map.

    The JSON input is deliberately explicit: it names the fresh role manifest,
    frozen registrations, raw cohort labels, audited identity groups, every
    consumed score, and optional geometry/collapse diagnostics. No artifact is
    discovered by filename heuristics.
    """
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    expected_code = spec.get("reporter_code_sha256")
    code_paths = {
        str(Path(__file__).resolve()): file_sha256(__file__),
        str(Path(__file__).with_name("report.py").resolve()): file_sha256(Path(__file__).with_name("report.py")),
        str(Path(__file__).with_name("metrics.py").resolve()): file_sha256(Path(__file__).with_name("metrics.py")),
    }
    if not isinstance(expected_code, dict) or expected_code != code_paths:
        raise ValueError("reporter source code paths and hashes must match the explicit report specification")
    registration_path = Path(spec["reporting_registration_path"]).resolve()
    if file_sha256(registration_path) != spec.get("reporting_registration_sha256"):
        raise ValueError("reporting registration expected SHA mismatch")
    registration = json.loads(registration_path.read_text())
    if registration.get("schema") != "benchmark-development-reporting-v1":
        raise ValueError("unsupported reporting registration")
    if registration.get("uncertainty", {}).get("bootstrap_replicates") != 2000:
        raise ValueError("reporting bootstrap count differs from the frozen registration")
    if registration.get("uncertainty", {}).get("seed") != 20261019:
        raise ValueError("reporting bootstrap seed differs from the frozen registration")
    role_manifest = Path(spec["role_manifest_path"]).resolve()
    role_manifest_sha = file_sha256(role_manifest)
    if role_manifest_sha != spec.get("role_manifest_sha256"):
        raise ValueError("role manifest expected SHA mismatch")
    role_manifest_value = json.loads(role_manifest.read_text())
    if (role_manifest_value.get("manifest_id") != spec.get("role_manifest_id")
            or role_manifest_value.get("dataset_id") != spec.get("dataset_id")):
        raise ValueError("role manifest ID or dataset does not match report specification")
    audit_path = Path(spec["role_audit_receipt_path"]).resolve()
    if file_sha256(audit_path) != spec.get("role_audit_receipt_sha256"):
        raise ValueError("role audit receipt expected SHA mismatch")
    role_audit = json.loads(audit_path.read_text())
    if (role_audit.get("manifest_id") != spec["role_manifest_id"]
            or role_audit.get("manifest_sha256") != role_manifest_sha
            or role_audit.get("manifest_path") != str(role_manifest)
            or role_audit.get("status") != "passed"
            or role_audit.get("failures")):
        raise ValueError("role audit receipt is not bound to this exact role manifest")
    if spec.get("cohort_labels_path") and spec.get("cohort_receipt_path"):
        labels_path, cohort_receipt_path, labels = _cohort_values(spec)
        cohort_receipt = json.loads(cohort_receipt_path.read_text())
        # Current rowwise manifests bind verified stores at the top level;
        # older manifests nested the same identity under ``source``.
        source_identity = role_manifest_value.get("source_store_identity")
        if source_identity is None:
            source_identity = role_manifest_value.get("source", {}).get("source_store_identity", {})
        source_receipt_sha = source_identity.get("verification_receipt_sha256")
        if (cohort_receipt.get("dataset_id") != spec["dataset_id"]
                or cohort_receipt.get("role_manifest_id") != spec["role_manifest_id"]
                or cohort_receipt.get("role_manifest_sha256") != role_manifest_sha
                or Path(cohort_receipt.get("dev_role_path", "")).resolve()
                   != _role_path(spec["query_role_rows_path"], role_manifest)
                or cohort_receipt.get("dev_role_sha256")
                   != role_manifest_value.get("role_array_sha256", {}).get("dev_queries")
                or cohort_receipt.get("source_candidate_pool_complete_sha256") != source_receipt_sha):
            raise ValueError("cohort receipt is not bound to the current dataset, source, manifest, and query rows")
    else:
        labels_path = cohort_receipt_path = labels = None
    output_dir = Path(spec["output_dir"]).resolve()
    if output_dir.exists():
        raise FileExistsError(f"report output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    score_entries = spec.get("scores", [])
    loaded = {}
    reports = {}
    input_records = []
    for entry in score_entries:
        summary_path, summary, result = _load_score(entry)
        identity = result["comparison_identity"]
        run_user = result.get("identity", {}).get("config", {}).get("user", {})
        source_binding = result.get("source_role_identity", {})
        raw_panel = entry["reference_panel"]
        if identity.get("reference_panel") != raw_panel:
            raise ValueError("score summary reference panel differs from its inventory label")
        canonical_panel = _canonical_report_panel(
            raw_panel, source_binding, role_manifest_value, role_manifest)
        key = (int(entry["training_rows"]), entry["method"], entry["query_role"], canonical_panel)
        if key in loaded:
            raise ValueError(f"duplicate canonical score entry: {key}")
        summary_manifest_sha = result.get("identity", {}).get("input_sha256", {}).get(str(role_manifest))
        if (run_user.get("dataset_id") != spec["dataset_id"]
                or run_user.get("role_manifest_id") != spec["role_manifest_id"]
                or summary_manifest_sha != role_manifest_sha
                or source_binding.get("manifest_id") != spec["role_manifest_id"]
                or source_binding.get("manifest_path") != str(role_manifest)
                or source_binding.get("manifest_sha256") != role_manifest_sha
                or (run_user.get("role_manifest_sha256") is not None
                    and run_user.get("role_manifest_sha256") != role_manifest_sha)):
            raise ValueError("score run identity dataset or role manifest binding mismatch")
        for field, expected in (("method", entry["method"]),
                                ("training_rows", int(entry["training_rows"])),
                                ("query_role", entry["query_role"]),
                                ("reference_panel", entry["reference_panel"])):
            if identity.get(field) != expected:
                raise ValueError(f"score identity {field} does not match batch entry")
        ids_path = Path(entry["query_ids_path"]).resolve()
        query_ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
        if len(query_ids) != len(result["coverage"]):
            raise ValueError("query ID list does not align with score arrays")
        id_order_sha = _ordered_ids_digest(query_ids)
        if id_order_sha != identity.get("query_ids_sha256"):
            raise ValueError("query IDs do not match the exact ordered IDs bound by score identity")
        if entry["query_role"] == "dev_queries":
            registered_ids_value = role_manifest_value.get("role_id_arrays", {}).get("dev_queries")
            if not registered_ids_value:
                raise ValueError("role manifest lacks registered dev query IDs")
            registered_ids_path = Path(registered_ids_value)
            if not registered_ids_path.is_absolute():
                registered_ids_path = role_manifest.parent / registered_ids_path
            if registered_ids_path.resolve() != ids_path:
                raise ValueError("dev score query ID path is not the manifest's ordered role IDs")
            if (file_sha256(ids_path)
                    != role_manifest_value.get("role_id_sha256", {}).get("dev_queries")):
                raise ValueError("dev query IDs do not match the manifest's expected ordered ID SHA")
        elif entry["query_role"] == "fitted_train_prefix4096":
            prefix_receipt_path = Path(entry["query_prefix_receipt_path"]).resolve()
            prefix_receipt = json.loads(prefix_receipt_path.read_text())
            parent_ids_value = role_manifest_value.get("role_id_arrays", {}).get("train_512k")
            if not parent_ids_value:
                raise ValueError("role manifest lacks registered train_512k IDs for fitted prefix")
            parent_ids_path = Path(parent_ids_value)
            if not parent_ids_path.is_absolute():
                parent_ids_path = role_manifest.parent / parent_ids_path
            parent_ids_path = parent_ids_path.resolve()
            parent_ids = np.load(parent_ids_path, mmap_mode="r", allow_pickle=False)
            if (not entry.get("query_prefix_receipt_sha256")
                    or file_sha256(prefix_receipt_path) != entry["query_prefix_receipt_sha256"]
                    or len(parent_ids) < 4096 or not np.array_equal(parent_ids[:4096], query_ids)
                    or not _prefix_ids_binding(prefix_receipt, ids_path, file_sha256(ids_path), role_manifest_sha)
                    or (prefix_receipt.get("role_manifest_id") is not None
                        and prefix_receipt.get("role_manifest_id") != role_manifest_value.get("manifest_id"))
                    or file_sha256(parent_ids_path) != role_manifest_value.get("role_id_sha256", {}).get("train_512k")):
                raise ValueError("fitted query IDs do not match the bound first-4096 parent prefix")
        group_spec = {"query_groups_path": entry["query_groups_path"],
                      "query_groups_sha256": entry["query_groups_sha256"]}
        groups_path, groups = _hash_bound_groups(group_spec, len(query_ids))
        group_key = "dev_queries" if entry["query_role"] == "dev_queries" else "fitted_queries"
        audit_group = role_audit.get("query_identity_groups", {}).get(group_key)
        if (not audit_group or Path(audit_group.get("path", "")).resolve() != groups_path
                or audit_group.get("sha256") != file_sha256(groups_path)):
            raise ValueError("query groups are not the audited identity components for this role")
        if entry["query_role"] == "fitted_train_prefix4096":
            parent_id_sha = role_manifest_value.get("role_id_sha256", {}).get("train_512k")
            parent_selector_sha = role_manifest_value.get("role_array_sha256", {}).get("train_512k")
            if (audit_group.get("source_role") != "train_512k"
                    or audit_group.get("prefix_count") != 4096
                    or audit_group.get("parent_ids_sha256") != parent_id_sha
                    or audit_group.get("parent_selector_sha256") != parent_selector_sha):
                raise ValueError("fitted identity groups are not bound to the audited train prefix")
        if entry["query_role"] == "dev_queries":
            if labels is None or labels.shape != query_ids.shape:
                raise ValueError("development scores require aligned frozen raw cohort labels")
            report = make_registered_report(
                result, query_ids=query_ids,
                query_role_ids_path=ids_path,
                query_role_ids_sha256=file_sha256(ids_path),
                cohort_labels_path=labels_path, cohort_receipt_path=cohort_receipt_path,
                query_role_rows_path=spec["query_role_rows_path"],
                role_manifest_sha256=role_manifest_sha,
                reporting_registration_path=registration_path,
                role_manifest_id=spec["role_manifest_id"],
                score_identity_sha256=file_sha256(summary_path),
                role_manifest_path=role_manifest)
            if spec.get("cohort_axis"):
                report["cohort_axis"] = spec["cohort_axis"]
        elif entry["query_role"] == "fitted_train_prefix4096":
            report = {
                "query_role": "fitted_train_prefix4096",
                "query_count": int(len(query_ids)),
                "budgets": {},
                "rank_category_names": ["recovered_by_15", "newly_recovered_16_to_250",
                                        "newly_recovered_251_to_2000", "eligible_beyond_2000", "excluded"],
                "rank_category_masses": np.mean(result["categories_15_250_2000_beyond_excluded"], axis=0).tolist(),
                "binding": {"role_manifest_path": str(role_manifest),
                            "role_manifest_sha256": role_manifest_sha,
                            "role_manifest_id": spec["role_manifest_id"],
                            "score_summary_path": str(summary_path),
                            "score_summary_sha256": file_sha256(summary_path),
                            "query_ids_path": str(ids_path), "query_ids_sha256": file_sha256(ids_path),
                            "query_ids_order_sha256": identity["query_ids_sha256"],
                            "query_groups_path": str(groups_path),
                            "query_groups_sha256": file_sha256(groups_path),
                            "uncertainty_unit": "identity component"},
                "budgets": {},
            }
            report.update(make_report(result))
        else:
            raise ValueError(f"unregistered report query role {entry['query_role']!r}")
        # Keep family unit counts visible even where the cohort is unsupported.
        unique_groups, counts = np.unique(groups, return_counts=True)
        report["uncertainty"] = {
            "bootstrap_replicates": 2000, "seed": 20261019,
            "resampling_unit": "family",
            "query_count": int(len(query_ids)), "family_count": int(len(unique_groups)),
            "largest_family_query_count": int(counts.max()) if len(counts) else 0,
            "identity_group_path": str(groups_path),
            "identity_group_sha256": file_sha256(groups_path),
        }
        excess = np.load(summary_path.parent / summary["arrays"]["top15_source_distance_excess"],
                         mmap_mode="r", allow_pickle=False)
        finite_excess = np.asarray(excess)[np.isfinite(excess)]
        report["false_neighbor_source_distance_excess"] = {
            "finite_values": int(len(finite_excess)),
            "mean": float(finite_excess.mean()) if len(finite_excess) else None,
            "p50": float(np.quantile(finite_excess, .50)) if len(finite_excess) else None,
            "p95": float(np.quantile(finite_excess, .95)) if len(finite_excess) else None,
            "p99": float(np.quantile(finite_excess, .99)) if len(finite_excess) else None,
        }
        report["reference_panel"] = canonical_panel
        if raw_panel != canonical_panel:
            report["input_reference_panel"] = raw_panel
        report_path = output_dir / f"{entry['training_rows']}-{entry['method']}-{entry['query_role']}-{canonical_panel}.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        loaded[key] = (result, groups, report_path, summary_path)
        reports[str(key)] = {"path": str(report_path), "sha256": file_sha256(report_path),
                             "input_reference_panel": raw_panel,
                             "canonical_reference_panel": canonical_panel}
        input_records.append({"kind": "score", "path": str(summary_path),
                              "sha256": file_sha256(summary_path),
                              "query_ids_path": str(ids_path), "query_ids_sha256": file_sha256(ids_path),
                              "query_groups_path": str(groups_path), "query_groups_sha256": file_sha256(groups_path)})

    comparisons = []
    for comparison_spec in registration.get("comparisons", []):
        left = comparison_spec
        for entry in score_entries:
            if (entry["method"] != left.get("candidate")
                    or entry["query_role"] != registration.get("query_role")):
                continue
            panel = _PANEL_ALIASES.get(entry["reference_panel"], entry["reference_panel"])
            candidate_key = (int(entry["training_rows"]), left["candidate"], entry["query_role"], panel)
            control_key = (int(entry["training_rows"]), left["control"], entry["query_role"], panel)
            if candidate_key not in loaded or control_key not in loaded:
                continue
            candidate, groups, _, _ = loaded[candidate_key]
            control, control_groups, _, _ = loaded[control_key]
            candidate_identity = candidate["comparison_identity"]
            control_identity = control["comparison_identity"]
            for field in ("training_rows", "query_role", "query_ids_sha256",
                          "reference_count", "reference_ids_set_sha256", "truth_identity_sha256",
                          "map_dimensions"):
                if candidate_identity.get(field) != control_identity.get(field):
                    raise ValueError(f"paired methods differ in registered identity field {field}")
            if not np.array_equal(groups, control_groups):
                raise ValueError("paired methods do not share identical audited query groups")
            # compare_methods correctly requires exact panel-label identity.
            # These copies normalize a verified legacy alias without changing
            # the saved summaries or the report's original input bindings.
            candidate = dict(candidate)
            control = dict(control)
            candidate["comparison_identity"] = {**candidate_identity, "reference_panel": panel}
            control["comparison_identity"] = {**control_identity, "reference_panel": panel}
            for budget in registration["primary_budgets"]:
                comparison = compare_methods(candidate, control, budget=int(budget),
                                             seed=20261019, n_boot=2000, groups=groups,
                                             cohort_labels=labels,
                                             cohort_min_queries=int(registration["cohorts"]["minimum_queries"]))
                comparisons.append({"training_rows": int(entry["training_rows"]),
                                    "query_role": entry["query_role"],
                                    "reference_panel": panel,
                                    "claim_scope": ("pipeline/pilot diagnostic only; below the registered comparative-claim training-size threshold"
                                                    if int(entry["training_rows"]) < int(registration.get("comparative_claim_min_training_rows", 0))
                                                    else "registered comparison"),
                                    **comparison})
    comparison_path = output_dir / "paired-comparisons.json"
    comparison_path.write_text(json.dumps(comparisons, indent=2, sort_keys=True) + "\n")

    fitted_gaps = _fitted_descriptive_gaps(loaded)
    fitted_gap_path = output_dir / "fitted-unseen-descriptive-gaps.json"
    fitted_gap_path.write_text(json.dumps(fitted_gaps, indent=2, sort_keys=True) + "\n")

    diagnostic_records = []
    for item in spec.get("diagnostics", []):
        kind = item["kind"]
        if kind == "geometry":
            paths = {key: Path(item[key]).resolve() for key in (
                "query_source_path", "reference_source_path", "query_map_path",
                "reference_map_path", "query_ids_path", "reference_ids_path")}
            expected = item.get("artifact_sha256")
            if not isinstance(expected, dict) or set(expected) != set(paths):
                raise ValueError("geometry diagnostics require expected SHA for every input artifact")
            if any(file_sha256(path) != expected[key] for key, path in paths.items()):
                raise ValueError("geometry input artifact SHA mismatch")
            if not spec.get("diagnostics_registration_sha256"):
                raise ValueError("geometry requires an expected diagnostics registration SHA")
            diagnostics_path = Path(spec["diagnostics_registration_path"]).resolve()
            if file_sha256(diagnostics_path) != spec["diagnostics_registration_sha256"]:
                raise ValueError("diagnostics registration expected SHA mismatch")
            arrays = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths.values()]
            qsrc, rsrc, qmap, rmap, qids, rids = arrays
            frozen_geometry = json.loads(diagnostics_path.read_text())["bounded_geometry"]
            registered_ids_value = role_manifest_value.get("role_id_arrays", {}).get("dev_queries")
            if not registered_ids_value:
                raise ValueError("geometry role manifest lacks ordered dev IDs")
            registered_ids_path = Path(registered_ids_value)
            if not registered_ids_path.is_absolute():
                registered_ids_path = role_manifest.parent / registered_ids_path
            registered_ids = np.load(registered_ids_path, mmap_mode="r", allow_pickle=False)
            if (item.get("query_role") != "dev_queries" or item.get("panel") != "all-dev-4096"
                    or frozen_geometry.get("query_count", 4096) != len(qids)
                    or frozen_geometry.get("reference_count", 4096) != len(rids)
                    or len(qids) != len(rids) or not np.array_equal(qids, rids)
                    or not np.array_equal(qids, registered_ids) or len(qids) != 4096
                    or qsrc.ndim != 2 or rsrc.ndim != 2 or qmap.ndim != 2 or rmap.ndim != 2
                    or qsrc.shape != rsrc.shape or qmap.shape != rmap.shape
                    or qsrc.shape[0] != len(qids) or qmap.shape[0] != len(qids)):
                raise ValueError("geometry inputs do not match the frozen all-dev same-ID panel")
            value = exact_geometry_diagnostics(*arrays, item["source_metric"])
            diagnostic_name = "bounded_geometry"
        elif kind == "collapse":
            paths = {key: Path(item[key]).resolve() for key in (
                "coordinates_path", "vector_digests_path", "stable_ids_path")}
            arrays = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths.values()]
            expected = item.get("artifact_sha256")
            if not isinstance(expected, dict) or set(expected) != set(paths):
                raise ValueError("collapse diagnostics require expected SHA for every input artifact")
            if any(file_sha256(path) != expected[key] for key, path in paths.items()):
                raise ValueError("collapse input artifact SHA mismatch")
            if not spec.get("diagnostics_registration_sha256"):
                raise ValueError("collapse requires an expected diagnostics registration SHA")
            diagnostics_path = Path(spec["diagnostics_registration_path"]).resolve()
            if file_sha256(diagnostics_path) != spec["diagnostics_registration_sha256"]:
                raise ValueError("diagnostics registration expected SHA mismatch")
            value = coordinate_collapse_diagnostics(*arrays)
            diagnostic_name = "collapse"
        else:
            raise ValueError(f"unknown registered diagnostic kind: {kind}")
        artifact_hashes = {key: file_sha256(path) for key, path in paths.items()}
        if not spec.get("diagnostics_registration_path"):
            raise ValueError("registered diagnostics require diagnostics_registration_path")
        value = bind_registered_diagnostics(
            value, spec["diagnostics_registration_path"], diagnostic=diagnostic_name,
            panel=item["panel"], artifact_sha256=artifact_hashes)
        value["diagnostic_binding"]["artifacts"] = {
            key: {"path": str(path), "sha256": artifact_hashes[key]}
            for key, path in paths.items()}
        diagnostic_path = Path(item["output_path"]).resolve()
        diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
        diagnostic_path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        diagnostic_records.append({"kind": kind, "path": str(diagnostic_path),
                                   "sha256": file_sha256(diagnostic_path)})

    planned = []
    for cell in spec.get("planned_cells", []):
        canonical_panel = _PANEL_ALIASES.get(cell["reference_panel"], cell["reference_panel"])
        if canonical_panel not in {"ref-train-512k", "ref_heldout_1000000", "train_union_proj_3x"}:
            raise ValueError(f"unregistered planned reference panel: {cell['reference_panel']!r}")
        key = (int(cell["training_rows"]), cell["method"], cell["query_role"], canonical_panel)
        present = key in loaded
        planned.append({**cell, "status": "complete" if present else cell.get("unavailable_status", "pending"),
                        "summary_path": str(loaded[key][3]) if present else None})
    planned_keys = {(int(row["training_rows"]), row["method"], row["query_role"],
                     _PANEL_ALIASES.get(row["reference_panel"], row["reference_panel"]))
                    for row in spec.get("planned_cells", [])}
    expected_pair_rows = 0
    planned_cells_by_panel = {(train, role, panel)
                              for train, method, role, panel in planned_keys}
    for training_rows, query_role, panel in planned_cells_by_panel:
        if query_role != registration.get("query_role"):
            continue
        for pair in registration.get("comparisons", []):
            if (pair.get("training_rows") is not None
                    and int(training_rows) not in [int(x) for x in pair["training_rows"]]):
                continue
            if ((training_rows, pair["candidate"], query_role, panel) in planned_keys
                    and (training_rows, pair["control"], query_role, panel) in planned_keys):
                expected_pair_rows += len(registration["primary_budgets"])
    pair_rows_complete = len(comparisons) == expected_pair_rows
    all_cells_complete = bool(planned) and all(row["status"] == "complete" for row in planned)
    completion = {
        "schema": "benchmark-report-completion-manifest-v1",
        "status": ("complete" if all_cells_complete and pair_rows_complete
                   else "partial" if any(row["status"] == "complete" for row in planned)
                   else "blocked_or_unavailable"),
        "all_planned_executed": all_cells_complete and pair_rows_complete,
        "paired_comparison_rows": {"actual": len(comparisons),
                                   "expected_from_planned_cells": expected_pair_rows,
                                   "complete": pair_rows_complete},
        "spec_path": str(spec_path), "spec_sha256": file_sha256(spec_path),
        "reporting_registration_path": str(registration_path),
        "reporting_registration_sha256": file_sha256(registration_path),
        "role_manifest_path": str(role_manifest), "role_manifest_sha256": role_manifest_sha,
        "raw_cohort_labels_path": str(labels_path) if labels_path else None,
        "raw_cohort_labels_sha256": file_sha256(labels_path) if labels_path else None,
        "cohort_receipt_path": str(cohort_receipt_path) if cohort_receipt_path else None,
        "cohort_receipt_sha256": file_sha256(cohort_receipt_path) if cohort_receipt_path else None,
        "inputs": input_records, "method_reports": reports,
        "paired_comparisons_path": str(comparison_path),
        "paired_comparisons_sha256": file_sha256(comparison_path),
        "fitted_unseen_descriptive_gaps_path": str(fitted_gap_path),
        "fitted_unseen_descriptive_gaps_sha256": file_sha256(fitted_gap_path),
        "diagnostics": diagnostic_records, "planned_cells": planned,
        "selection_policy": registration.get("selection"),
    }
    completion_path = output_dir / "completion-manifest.json"
    completion_path.write_text(json.dumps(completion, indent=2, sort_keys=True) + "\n")
    completion["completion_manifest_path"] = str(completion_path)
    completion["completion_manifest_sha256"] = file_sha256(completion_path)
    return completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    args = parser.parse_args()
    print(json.dumps(run_report_batch(args.spec), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
