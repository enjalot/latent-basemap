"""Dimension-locked paired report adapter for the registered OA N3/U3-d pair.

This is a thin guard over the frozen six-budget v3 arithmetic. It does not
select score files, load source vectors, or calculate new scores. Production
use requires accepted N3 and U3-d score bundles and an admitted runner job.
"""

from __future__ import annotations

import json
from pathlib import Path

try:
    from . import method_comparison_report_adapter_v3 as six_budget
except ImportError:
    import method_comparison_report_adapter_v3 as six_budget

EXPECTED_DATASET = "openalex-denseon"
EXPECTED_METHODS = {"N3", "U3-d"}
EXPECTED_DIMENSIONS = 3
EXPECTED_PANELS = ("ref_heldout_1000000", "ref_train_2m", "train_union_proj_3x_2m")
REQUIRED_SCORE_ARRAYS = six_budget.REQUIRED_SCORE_ARRAYS
registered_budget_columns = six_budget.registered_budget_columns


def validate_pair_identity(result_n3, result_u3):
    """Fail closed unless ordered inputs form the registered 3D OA pair."""
    if not isinstance(result_n3, dict) or not isinstance(result_u3, dict):
        raise ValueError("score results must be mappings")
    a = result_n3.get("comparison_identity")
    b = result_u3.get("comparison_identity")
    if not isinstance(a, dict) or not isinstance(b, dict):
        raise ValueError("each score result needs a comparison identity")
    if a.get("method") != "N3" or b.get("method") != "U3-d":
        raise ValueError("pair order must be N3 as candidate and U3-d as control")
    for label, result, identity in (("N3", result_n3, a), ("U3-d", result_u3, b)):
        if result.get("dataset_id") != EXPECTED_DATASET:
            raise ValueError("3D report is registered only for OpenAlex")
        if identity.get("map_dimensions") != EXPECTED_DIMENSIONS:
            raise ValueError(f"{label} score dimension must be 3")
        if identity.get("training_rows") != 2_000_000:
            raise ValueError(f"{label} training dose must be exactly 2M")
        for field in (
            "query_role",
            "query_ids_sha256",
            "reference_panel",
            "reference_count",
            "reference_ids_set_sha256",
            "truth_identity_sha256",
        ):
            if identity.get(field) in (None, "", 0):
                raise ValueError(f"{label} score identity lacks {field}")
    if a.get("query_role") != "dev_queries":
        raise ValueError("paired report requires dev_queries")
    if a.get("reference_panel") not in EXPECTED_PANELS:
        raise ValueError("score reference panel is not registered")
    for field in (
        "training_rows",
        "query_role",
        "query_ids_sha256",
        "reference_panel",
        "reference_count",
        "reference_ids_set_sha256",
        "truth_identity_sha256",
    ):
        if a.get(field) != b.get(field):
            raise ValueError(f"N3/U3-d score identity differs for {field}")
    six_budget._check_score_result(result_n3, "N3")
    six_budget._check_score_result(result_u3, "U3-d")
    return True


def paired_report(
    result_n3, result_u3, registration, *, groups=None, cohort_labels=None
):
    """Return the existing registered six-budget report for one verified pair."""
    validate_pair_identity(result_n3, result_u3)
    if result_n3["comparison_identity"]["query_role"] != "dev_queries":
        raise ValueError(
            "paired report is restricted to the registered dev query cohort"
        )
    report = six_budget.report_pair(
        result_n3, result_u3, registration, groups=groups, cohort_labels=cohort_labels
    )
    if len(report.get("paired_comparisons", [])) != 6:
        raise ValueError("frozen reporter did not return all six registered budgets")
    return report


def validate_registered_bundle(bundle, cells):
    """Validate panel metadata even in load_values=False preflight."""
    if (
        bundle.get("dataset_id") != EXPECTED_DATASET
        or bundle.get("training_rows") != 2_000_000
    ):
        raise ValueError("bundle must be the registered OpenAlex 2M comparison")
    methods = {record["cell"]["method"] for record in cells}
    if methods != EXPECTED_METHODS or len(cells) != 2:
        raise ValueError("bundle must contain exactly N3 and U3-d")
    if tuple(bundle.get("reference_panels", ())) != EXPECTED_PANELS:
        raise ValueError("bundle reference panels differ from the registered 2M set")
    for record in cells:
        cell = record["cell"]
        method = cell["method"]
        required = {
            (role, panel)
            for role in ("dev_queries", "fitted_train_prefix4096")
            for panel in EXPECTED_PANELS
        }
        observed = [
            (p.get("query_role"), p.get("reference_panel"))
            for p in cell.get("panels", [])
        ]
        if len(observed) != 6 or set(observed) != required:
            raise ValueError(
                f"{method} bundle must bind dev and fitted-prefix rows for all three references"
            )
        if (
            cell.get("dataset_id") != EXPECTED_DATASET
            or cell.get("training_rows") != 2_000_000
        ):
            raise ValueError(
                "method cell differs from registered dataset or training size"
            )
        for panel in cell.get("panels", []):
            summary_path = panel["summary"]["path"]
            summary = json.loads(Path(summary_path).read_text())
            identity = summary.get("comparison_identity", {})
            if identity.get("map_dimensions") != 3:
                raise ValueError(
                    f"{method} summary is not a 3D score panel: {summary_path}"
                )
            if (
                identity.get("method") != method
                or identity.get("training_rows") != 2_000_000
            ):
                raise ValueError(
                    f"{method} summary identity differs from bundle: {summary_path}"
                )
            if identity.get("query_role") != panel.get("query_role"):
                raise ValueError(
                    f"{method} summary query role differs from bundle: {summary_path}"
                )
            source_panel = panel.get(
                "source_reference_panel", panel.get("reference_panel")
            )
            if identity.get("reference_panel") != source_panel:
                raise ValueError(
                    f"{method} summary reference role differs from bundle: {summary_path}"
                )
    return True
