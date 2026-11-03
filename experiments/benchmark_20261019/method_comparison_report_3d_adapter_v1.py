"""Dimension-locked paired report adapter for the registered OA N3/U3-d pair.

This is a thin guard over the frozen six-budget v3 arithmetic. It does not
select score files, load source vectors, or calculate new scores. Production
use requires accepted N3 and U3-d score bundles and an admitted runner job.
"""
from __future__ import annotations

import numpy as np

try:
    from . import method_comparison_report_adapter_v3 as six_budget
except ImportError:
    import method_comparison_report_adapter_v3 as six_budget

EXPECTED_DATASET = "openalex-denseon"
EXPECTED_METHODS = {"N3", "U3-d"}
EXPECTED_DIMENSIONS = 3
EXPECTED_PANELS = ("ref_heldout_1000000", "ref_train_2m", "train_union_proj_3x_2m")


def validate_pair_identity(result_n3, result_u3):
    """Fail closed unless both score results are the registered 3D OA pair."""
    identities = [result_n3.get("comparison_identity"), result_u3.get("comparison_identity")]
    if any(not isinstance(x, dict) for x in identities):
        raise ValueError("each score result needs a comparison identity")
    a, b = identities
    if {a.get("method"), b.get("method")} != EXPECTED_METHODS:
        raise ValueError("report requires exactly the N3 and U3-d method pair")
    for label, identity in (("N3", a), ("U3-d", b)):
        if identity.get("map_dimensions") != EXPECTED_DIMENSIONS:
            raise ValueError(f"{label} score dimension must be 3")
    for field in ("dataset_id",):
        if result_n3.get(field) != EXPECTED_DATASET or result_u3.get(field) != EXPECTED_DATASET:
            raise ValueError("3D report is registered only for OpenAlex")
    for field in ("training_rows", "query_role", "query_ids_sha256", "reference_panel",
                  "reference_count", "reference_ids_set_sha256", "truth_identity_sha256"):
        if a.get(field) != b.get(field):
            raise ValueError(f"N3/U3-d score identity differs for {field}")
    if not a.get("query_ids_sha256") or not a.get("truth_identity_sha256"):
        raise ValueError("query and truth identities must be nonempty")
    six_budget._check_score_result(result_n3, "N3")
    six_budget._check_score_result(result_u3, "U3-d")
    return True


def paired_report(result_n3, result_u3, registration, *, groups=None, cohort_labels=None):
    """Return the existing registered six-budget report for one verified pair."""
    validate_pair_identity(result_n3, result_u3)
    if result_n3["comparison_identity"]["query_role"] != "dev_queries":
        raise ValueError("paired report is restricted to the registered dev query cohort")
    report = six_budget.report_pair(result_n3, result_u3, registration,
                                    groups=groups, cohort_labels=cohort_labels)
    if len(report.get("paired_comparisons", [])) != 6:
        raise ValueError("frozen reporter did not return all six registered budgets")
    return report


def validate_registered_bundle(bundle, cells):
    """Validate the exact two-method, 2M, three-panel OA reporting scope."""
    if bundle.get("dataset_id") != EXPECTED_DATASET or bundle.get("training_rows") != 2_000_000:
        raise ValueError("bundle must be the registered OpenAlex 2M comparison")
    methods = {cell["cell"]["method"] for cell in cells}
    if methods != EXPECTED_METHODS or len(cells) != 2:
        raise ValueError("bundle must contain exactly N3 and U3-d")
    panels = tuple(bundle.get("reference_panels", ()))
    if panels != EXPECTED_PANELS:
        raise ValueError("bundle reference panels differ from the registered 2M set")
    for record in cells:
        if record["cell"].get("dataset_id") != EXPECTED_DATASET or record["cell"].get("training_rows") != 2_000_000:
            raise ValueError("method cell differs from registered dataset or training size")
        for key, item in record["loaded"].items():
            if item["result"]["comparison_identity"].get("map_dimensions") != EXPECTED_DIMENSIONS:
                raise ValueError(f"{record['cell']['method']} {key} is not a 3D score panel")
    return True
