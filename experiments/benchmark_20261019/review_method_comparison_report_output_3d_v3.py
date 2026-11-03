"""Independent arithmetic and provenance review for a v3 comparison report.

This reviewer checks accepted score inputs and the report output. It never
calls the reporting adapter's arithmetic; bootstrap checks use the retained
independent development-report reviewer implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from . import review_development_reports as independent
    from . import run_method_comparison_report_3d_v5 as input_runner
except ImportError:
    import review_development_reports as independent
    import run_method_comparison_report_3d_v5 as input_runner

EXPECTED_INDEPENDENT_REVIEWER_SHA256 = (
    "a78726c87992316704d1522eec04e356fec70c8e993d47f2b7f3cc76ad8cfd1e"
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_bound(record, label):
    path = Path(record["path"]).resolve()
    if not path.is_file() or sha(path) != record["sha256"]:
        raise ValueError(f"{label} binding mismatch: {path}")
    return path


def _array_records(panel):
    return panel.get("arrays", {})


def normalize_panel_identity(identity, expected_panel):
    """Normalize spelling only after proving identical ordered source roles."""
    from .metrics import _registered_reference_roles

    source_panel = identity.get("reference_panel")
    if _registered_reference_roles(source_panel) != _registered_reference_roles(
        expected_panel
    ):
        raise ValueError("report alias changes the ordered source population")
    return dict(identity, reference_panel=expected_panel)


def _load_panel(panel, expected_role, expected_panel):
    arrays = {}
    for name, rec in _array_records(panel).items():
        path = read_bound(rec, f"score array {name}")
        arrays[name] = np.load(path, allow_pickle=False)
    for key in input_runner.adapter.REQUIRED_SCORE_ARRAYS:
        if key not in arrays:
            raise ValueError(f"report panel lacks required saved array {key}")
    ids_path = read_bound(
        {"path": panel["query_ids_path"], "sha256": panel["query_ids_file_sha256"]},
        "query IDs",
    )
    ids = np.load(ids_path, allow_pickle=False)
    rows_path = read_bound(
        {"path": panel["query_rows_path"], "sha256": panel["query_rows_sha256"]},
        "query rows",
    )
    rows = np.load(rows_path, allow_pickle=False)
    if expected_role == "fitted_train_prefix4096":
        if ids.ndim != 1 or rows.shape != ids.shape or len(ids) < 4096:
            raise ValueError(
                "fitted train selectors do not contain the registered prefix"
            )
        ids, rows = ids[:4096], rows[:4096]
    if input_runner.query_ids_content_sha256(ids) != panel["query_ids_content_sha256"]:
        raise ValueError("query ID content identity mismatch")
    groups_path = read_bound(
        {"path": panel["groups_path"], "sha256": panel["groups_sha256"]}, "query groups"
    )
    groups = np.load(groups_path, allow_pickle=False)
    if groups.shape != ids.shape or len(ids) != len(arrays["recall"]):
        raise ValueError("query IDs/groups do not align with score rows")
    summary_path = read_bound(
        {"path": panel["summary_path"], "sha256": panel["summary_sha256"]},
        "score summary",
    )
    summary = json.loads(summary_path.read_text())
    identity = summary.get("comparison_identity")
    if not isinstance(identity, dict) or identity.get("query_role") != expected_role:
        raise ValueError("score summary lacks expected query-role identity")
    arrays["comparison_identity"] = normalize_panel_identity(identity, expected_panel)
    return arrays, groups


def _check_snapshot(snapshot, required):
    path = Path(snapshot["path"])
    if not path.is_file():
        raise ValueError("scheduler source snapshot identity mismatch")
    snapshot_record = json.loads(path.read_text())
    files = snapshot_record.get("files", {})
    identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if (
        identity != snapshot["identity_sha256"]
        or snapshot_record.get("identity_sha256") != identity
    ):
        raise ValueError("scheduler source snapshot content identity mismatch")
    objects = Path(snapshot_record["object_directory"])
    for source_name, digest in required.items():
        rel = (
            source_name
            if source_name.startswith("experiments/")
            else f"experiments/benchmark_20261019/{source_name}"
        )
        if files.get(rel) != digest:
            raise ValueError(f"scheduler snapshot lacks admitted source version: {rel}")
        obj = objects / digest
        if not obj.is_file() or sha(obj) != digest:
            raise ValueError(
                f"scheduler retained source object is missing/corrupt: {rel}"
            )
    return {"path": str(path), "sha256": snapshot["identity_sha256"]}


def _check_abs_intervals(abs_report, arrays, groups, labels):
    independent.check_method(
        abs_report, arrays, groups, labels, with_excess=False, with_uncertainty=False
    )
    recall = np.asarray(arrays["recall"], dtype=np.float64)
    budget_labels = [str(x) for x in np.asarray(arrays["budget_labels"]).tolist()]
    for column, label in enumerate(budget_labels):
        values = recall[:, column]
        expected = independent.bootstrap(values, groups)
        entry = abs_report["budgets"][label]
        independent.close(entry["absolute_mean_ci95_percentile"], expected)
        meta = entry.get("absolute_bootstrap", {})
        if (
            meta.get("replicates") != 2000
            or meta.get("seed") != 20261019
            or meta.get("resampling_unit") != "family"
        ):
            raise ValueError(
                "absolute interval metadata differs from registered family bootstrap"
            )
        if labels is None:
            if "absolute_budget_intervals" in abs_report:
                raise ValueError("cohort intervals emitted without cohort labels")
            continue
        cohort_rows = {str(x["cohort"]): x for x in abs_report.get("cohorts", [])}
        for cohort, row in cohort_rows.items():
            mask = labels == cohort
            if row["status"] != "scored":
                if label in row.get("absolute_budget_intervals", {}):
                    raise ValueError("unsupported cohort has an absolute interval")
                continue
            observed = row.get("absolute_budget_intervals", {}).get(label)
            if observed is None:
                raise ValueError(
                    "supported cohort lacks a registered absolute interval"
                )
            cohort_groups = groups[mask]
            ci = independent.bootstrap(values[mask], cohort_groups)
            independent.close(observed["mean_recall"], values[mask].mean())
            independent.close(observed["ci95_percentile"], ci)
            if (
                observed.get("bootstrap_replicates") != 2000
                or observed.get("seed") != 20261019
            ):
                raise ValueError("cohort absolute interval uses a different bootstrap")


def review(report_path, scheduler_receipt_path, spec_path, admission_path, output_path):
    report_path = Path(report_path).resolve()
    report = json.loads(report_path.read_text())
    if report.get("schema") != "benchmark-oa-3d-method-comparison-report-v5":
        raise ValueError("unexpected report schema")
    receipt = json.loads(Path(scheduler_receipt_path).read_text())
    spec = json.loads(Path(spec_path).read_text())
    admission_path = Path(admission_path).resolve()
    admission = json.loads(admission_path.read_text())
    if admission.get("status") != "admitted" or admission.get("failures"):
        raise ValueError("report job is not covered by a clean manager admission")
    entry = next(
        (
            x
            for x in admission["jobs"]
            if x["scheduler_spec"]["path"] == str(Path(spec_path).resolve())
        ),
        None,
    )
    if entry is None or sha(spec_path) != entry["scheduler_spec"]["sha256"]:
        raise ValueError("scheduler spec is not the exact admitted job")
    retained_spec_path = Path(scheduler_receipt_path).resolve().parent / "spec.json"
    retained_spec = json.loads(retained_spec_path.read_text())
    canonical_spec_sha = hashlib.sha256(
        json.dumps(spec, sort_keys=True).encode()
    ).hexdigest()
    if (
        retained_spec != spec
        or receipt.get("status") != "complete"
        or receipt.get("returncode") != 0
    ):
        raise ValueError("scheduler job did not complete successfully")
    if (
        receipt.get("id") != spec.get("id")
        or receipt.get("spec_sha256") != canonical_spec_sha
    ):
        raise ValueError("scheduler receipt is not bound to the admitted spec")
    if str(report_path) not in receipt.get("expected_outputs", []):
        raise ValueError("scheduler receipt does not name this report output")
    if not any(str(x) == str(report_path) for x in spec.get("expected_outputs", [])):
        raise ValueError("scheduler spec does not name this report output")
    bundle_record = report.get("input_bundle", {})
    bundle_path = Path(bundle_record.get("path", "")).resolve()
    if (
        bundle_path != Path(entry["bundle"]["path"]).resolve()
        or bundle_record.get("sha256") != entry["bundle"]["sha256"]
        or sha(bundle_path) != entry["bundle"]["sha256"]
    ):
        raise ValueError("report input bundle differs from manager-admitted bundle")
    report_required = dict(admission["qualified_source_sha256"])
    helper_path = Path(independent.__file__).resolve()
    helper_sha = sha(helper_path)
    if helper_sha != EXPECTED_INDEPENDENT_REVIEWER_SHA256:
        raise ValueError(
            "independent reviewer helper changed from the qualified source"
        )
    helper_rel = "experiments/benchmark_20261019/review_development_reports.py"
    report_required[helper_rel] = helper_sha
    snap_before = _check_snapshot(receipt["source_snapshot_before"], report_required)
    snap_after = _check_snapshot(receipt["source_snapshot_after"], report_required)
    expected_snapshot_paths = {
        name
        if name.startswith("experiments/")
        else f"experiments/benchmark_20261019/{name}"
        for name in report_required
    }
    for changed in receipt.get("source_files_changed_during_job", []):
        if changed in expected_snapshot_paths:
            raise ValueError(
                f"admitted report dependency changed during execution: {changed}"
            )

    # Re-run the frozen input binder in metadata mode, then compare every
    # panel and file identity named in the report. No score values are read
    # until these accepted source bindings pass.
    bundle, registration, validated = input_runner.validate_bundle(
        bundle_path, load_values=False
    )
    if any(cell["dataset_id"] != entry["dataset_id"] for cell in bundle["cells"]):
        raise ValueError("input bundle dataset differs from admission")
    if {cell["method"] for cell in bundle["cells"]} != set(entry["methods"]):
        raise ValueError("input bundle methods differ from admission")
    if len(validated) != len(report.get("validated_inputs", [])):
        raise ValueError("report omits an admitted method input")
    methods = {}
    for cell, reported_cell in zip(validated, report["validated_inputs"]):
        if (
            cell["cell"]["method"] != reported_cell["method"]
            or cell["cell"]["dataset_id"] != reported_cell["dataset_id"]
            or cell["cell"]["manifest_id"] != reported_cell["manifest_id"]
            or set(cell["panels"]) != set(reported_cell.get("panels", {}))
        ):
            raise ValueError("report method order/identity mismatch")
        method = cell["cell"]["method"]
        if method in methods:
            raise ValueError("duplicate method in report input")
        methods[method] = {}
        for key, expected_panel in cell["panels"].items():
            observed_panel = reported_cell.get("panels", {}).get(key)
            if observed_panel != expected_panel:
                raise ValueError(
                    "report panel bindings differ from accepted input binder"
                )
            role = key.split("::", 1)[0]
            arrays, groups = _load_panel(observed_panel, role, key.split("::", 1)[1])
            methods[method][key] = {"arrays": arrays, "groups": groups}
    if set(methods) != set(entry["methods"]):
        raise ValueError("report method set differs from admission")
    # Shared query identities, components, and frozen cohort values must stay
    # byte-order identical across all methods within each panel.
    for panel in bundle.get("reference_panels", []):
        first = methods[sorted(methods)[0]][f"dev_queries::{panel}"]
        for method in methods:
            other = methods[method][f"dev_queries::{panel}"]
            if not np.array_equal(first["groups"], other["groups"]):
                raise ValueError("method panels use different family-group order")
            if (
                first["arrays"]["comparison_identity"]["query_ids_sha256"]
                != other["arrays"]["comparison_identity"]["query_ids_sha256"]
            ):
                raise ValueError("method panels use different ordered query IDs")
    dimensions = list(bundle["cells"][0].get("cohorts", {}))
    cohort_values_by_method = {}
    for cell, reported_cell in zip(bundle["cells"], report["validated_inputs"]):
        method = cell["method"]
        cohort_values_by_method[method] = {}
        for dimension, cohort in cell.get("cohorts", {}).items():
            labels_path = read_bound(cohort["labels"], f"cohort labels {dimension}")
            labels = input_runner.canonicalize_report_cohort_labels(
                np.load(labels_path, allow_pickle=False)
            )
            cohort_values_by_method[method][dimension] = labels
    for dimension in dimensions:
        first = cohort_values_by_method[sorted(methods)[0]][dimension]
        for method in methods:
            if not np.array_equal(first, cohort_values_by_method[method][dimension]):
                raise ValueError("methods use different frozen cohort label order")

    if report.get("claims", {}).get("dimension") != 3:
        raise ValueError("3D report must explicitly bind map dimension 3")
    comparison_records = report.get("comparison_results", [])
    pairs = [("N3", "U3-d")] if set(methods) == {"N3", "U3-d"} else []
    if not pairs:
        raise ValueError("3D report method set must be exactly N3 and U3-d")
    panels = list(bundle.get("reference_panels", []))
    expected = {
        (a, b, panel, dim) for a, b in pairs for panel in panels for dim in dimensions
    }
    seen = set()
    paired_budget_count = 0
    cohort_effect_count = 0
    absolute_method_checks = {}
    for item in comparison_records:
        a, b, panel, dim = (
            item[k]
            for k in ("candidate", "control", "reference_panel", "cohort_dimension")
        )
        key = (a, b, panel, dim)
        if (
            key in seen
            or key not in expected
            or item.get("query_role") != "dev_queries"
        ):
            raise ValueError("unexpected or duplicate comparison cross-product cell")
        seen.add(key)
        part_key = f"dev_queries::{panel}"
        part_a, part_b = methods[a][part_key], methods[b][part_key]
        if not np.array_equal(part_a["groups"], part_b["groups"]):
            raise ValueError("paired methods use different query family groups")
        label_record = bundle["cells"][0]["cohorts"][dim]["labels"]
        labels_path = read_bound(label_record, f"cohort labels {dim}")
        labels = input_runner.canonicalize_report_cohort_labels(
            np.load(labels_path, allow_pickle=False)
        )
        if labels.shape != part_a["groups"].shape:
            raise ValueError("cohort labels do not align with paired queries")
        out = item["report"]
        if (
            out.get("claims", {}).get("winner_selection") is not False
            or out.get("claims", {}).get("practical_margin_claim") is not False
        ):
            raise ValueError("report contains an unregistered winner or margin claim")
        for method, part, absolute_key in (
            (a, part_a, "method_a_absolute"),
            (b, part_b, "method_b_absolute"),
        ):
            abs_key = (method, panel, dim)
            if abs_key not in absolute_method_checks:
                _check_abs_intervals(
                    out[absolute_key], part["arrays"], part["groups"], labels
                )
                absolute_method_checks[abs_key] = out[absolute_key]
            elif absolute_method_checks[abs_key] != out[absolute_key]:
                raise ValueError(
                    "repeated absolute method report differs across paired outputs"
                )
        paired = out.get("paired_comparisons", [])
        if len(paired) != 6:
            raise ValueError("paired report must include all six registered budgets")
        seen_labels = set()
        registered = input_runner.adapter.registered_budget_columns(
            registration, part_a["arrays"]["budget_labels"]
        )
        by_label = {x["score_label"]: x for x in registered}
        for result in paired:
            reg = result.get("registered_budget", {})
            label = reg.get("score_label")
            if label in seen_labels:
                raise ValueError("duplicate registered budget")
            if label not in by_label or reg != {
                "kind": by_label[label]["registration_kind"],
                "value": by_label[label]["registration_value"],
                "score_label": label,
            }:
                raise ValueError("paired result budget does not match registration")
            seen_labels.add(label)
            check_index = list(map(str, part_a["arrays"]["budget_labels"])).index(label)
            ia = part_a["arrays"]["recall"][:, check_index]
            ib = part_b["arrays"]["recall"][:, check_index]
            if result.get("method_a") != a or result.get("method_b") != b:
                raise ValueError("paired output method identity mismatch")
            identity_keys = (
                "query_ids_sha256",
                "reference_ids_set_sha256",
                "truth_identity_sha256",
                "map_dimensions",
                "reference_count",
                "training_rows",
                "reference_panel",
                "query_role",
            )
            identity_a = part_a["arrays"]["comparison_identity"]
            identity_b = part_b["arrays"]["comparison_identity"]
            identity_out = result.get("comparison_identity", {})
            if (
                identity_a.get("map_dimensions") != 3
                or identity_b.get("map_dimensions") != 3
            ):
                raise ValueError(
                    "3D report source panels do not both have three dimensions"
                )
            if any(
                identity_a.get(k) != identity_b.get(k)
                or identity_out.get(k) != identity_a.get(k)
                for k in identity_keys
            ):
                raise ValueError(
                    "paired output comparison identity differs from source panels"
                )
            independent.check_effect(result, ia, ib, part_a["groups"])
            if (
                result.get("uncertainty", {}).get("bootstrap_replicates") != 2000
                or result["uncertainty"].get("seed") != 20261019
                or result["uncertainty"].get("query_count") != len(ia)
                or result["uncertainty"].get("family_count")
                != len(np.unique(part_a["groups"]))
                or result["uncertainty"].get("largest_family_query_count")
                != int(np.unique(part_a["groups"], return_counts=True)[1].max())
            ):
                raise ValueError("overall paired uncertainty metadata is inconsistent")
            cohort_results = result.get("cohort_comparisons", [])
            cohort_names = [r["cohort"] for r in cohort_results]
            if len(cohort_names) != len(set(cohort_names)) or set(cohort_names) != set(
                map(str, np.unique(labels))
            ):
                raise ValueError("paired cohort set differs from registered labels")
            minimum = int(registration["cohorts"]["minimum_queries"])
            for cohort_result in cohort_results:
                cohort = cohort_result["cohort"]
                mask = labels == cohort
                n = int(mask.sum())
                unknown = cohort.strip().lower() in independent.UNKNOWN
                status = (
                    "unsupported_unknown"
                    if unknown
                    else "unsupported_minimum_queries"
                    if n < minimum
                    else "scored"
                )
                if (
                    cohort_result.get("query_count") != n
                    or cohort_result.get("status") != status
                ):
                    raise ValueError("paired cohort support status/count mismatch")
                if status == "scored":
                    independent.check_effect(
                        cohort_result["effect"],
                        ia[mask],
                        ib[mask],
                        part_a["groups"][mask],
                    )
                    _, cohort_counts = np.unique(
                        part_a["groups"][mask], return_counts=True
                    )
                    if cohort_result.get("family_count") != len(
                        cohort_counts
                    ) or cohort_result.get("largest_family_query_count") != int(
                        cohort_counts.max()
                    ):
                        raise ValueError("paired cohort family counts mismatch")
                    cohort_effect_count += 1
                elif "effect" in cohort_result:
                    raise ValueError("unsupported cohort has a paired effect")
            paired_budget_count += 1
    if seen != expected:
        raise ValueError("report comparison cross-product is incomplete")

    gaps = report.get("fitted_vs_dev_descriptive_gaps", [])
    expected_gaps = {(method, panel) for method in methods for panel in panels}
    found_gaps = set()
    for gap in gaps:
        key = (gap["method"], gap["reference_panel"])
        if key not in expected_gaps or key in found_gaps:
            raise ValueError("unexpected/duplicate fitted-versus-dev gap")
        found_gaps.add(key)
        dev = methods[key[0]][f"dev_queries::{key[1]}"]["arrays"]
        fitted = methods[key[0]][f"fitted_train_prefix4096::{key[1]}"]["arrays"]
        if list(map(str, dev["budget_labels"])) != list(
            map(str, fitted["budget_labels"])
        ):
            raise ValueError("fitted/dev gap budget labels differ")
        gap_rows = gap["budgets"]
        if not isinstance(gap_rows, list):
            raise ValueError(
                "fitted/dev gaps must use the registered ordered budget record list"
            )
        gap_by_label = {row["score_label"]: row for row in gap_rows}
        if (
            len(gap_rows) != 6
            or len(gap_by_label) != 6
            or set(gap_by_label) != set(map(str, dev["budget_labels"]))
        ):
            raise ValueError("fitted/dev gap omits a registered budget")
        for i, label in enumerate(map(str, dev["budget_labels"])):
            d = float(np.asarray(dev["recall"][:, i], dtype=np.float64).mean())
            f = float(np.asarray(fitted["recall"][:, i], dtype=np.float64).mean())
            g = gap_by_label[label]
            independent.close(g["dev_mean_recall"], d)
            independent.close(g["fitted_prefix_mean_recall"], f)
            independent.close(g["fitted_minus_dev_percentage_points"], 100 * (f - d))
    if found_gaps != expected_gaps:
        raise ValueError("fitted-versus-dev gap cross-product is incomplete")

    result = {
        "schema": "independent-oa-3d-method-comparison-report-review-v2",
        "status": "passed",
        "report": {"path": str(report_path), "sha256": sha(report_path)},
        "scheduler_receipt": {
            "path": str(Path(scheduler_receipt_path).resolve()),
            "sha256": sha(scheduler_receipt_path),
            "wall_seconds": receipt.get("wall_seconds"),
            "cpu_seconds": receipt.get("cpu_seconds"),
            "peak_sampled_rss_bytes": receipt.get("peak_sampled_rss_bytes"),
        },
        "scheduler_spec": {
            "path": str(Path(spec_path).resolve()),
            "sha256": sha(spec_path),
        },
        "manager_admission": {
            "path": str(admission_path),
            "sha256": sha(admission_path),
        },
        "source_snapshots": {"before": snap_before, "after": snap_after},
        "independent_reviewer_helper": {"path": str(helper_path), "sha256": helper_sha},
        "dataset_id": entry["dataset_id"],
        "training_rows": entry["training_rows"],
        "methods": sorted(methods),
        "panels": panels,
        "cohort_dimensions": dimensions,
        "paired_cross_product_cells": len(seen),
        "paired_budget_effects_checked": paired_budget_count,
        "paired_supported_cohort_effects_checked": cohort_effect_count,
        "absolute_method_panel_cohort_checks": len(absolute_method_checks),
        "fitted_dev_gaps_checked": len(found_gaps),
        "bootstrap": {
            "implementation": "review_development_reports.bootstrap/check_effect",
            "resampling_unit": "whole query family, pooled query-weighted mean",
            "replicates": 2000,
            "seed": 20261019,
        },
        "test_queries_or_vectors_opened": False,
        "claim_scope": entry["claim_scope"],
    }
    out = Path(output_path)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite review output: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--report", required=True)
    p.add_argument("--scheduler-receipt", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--admission", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    print(
        json.dumps(
            review(a.report, a.scheduler_receipt, a.spec, a.admission, a.output),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
