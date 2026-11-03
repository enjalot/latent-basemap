"""Registered six-budget paired reports over frozen score arrays.

This adapter does not compute score arrays or bootstrap statistics. It binds
the reporting registration and score artifacts, then delegates report math to
the frozen ``report`` module. The adapter exists because the older batch
report entry point accepts only the three primary integer-budget panels.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from . import report as frozen_report
    from . import metrics as frozen_metrics
except ImportError:
    import report as frozen_report
    import metrics as frozen_metrics


SCHEMA = "benchmark-registered-six-budget-method-comparison-v2"
REGISTRATION_SCHEMA = "benchmark-development-reporting-v1"
REQUIRED_SCORE_ARRAYS = ("budget_labels", "budgets", "recall", "coverage",
                         "conditional_recall", "excluded_mass",
                         "eligible_but_missed", "rank_min_one_based",
                         "rank_max_one_based", "truth_offsets", "truth_ids", "truth_weights",
                         "categories_15_250_2000_beyond_excluded")
EXPECTED_FROZEN_AST = {
    "report.compare_methods": "1a32146c9f3ab9e6f8e8352ad99b5b01d25f0d15779deedae93c7bc3ebf8b990",
    "report.make_report": "5a763e55defe61c517e82bc2a01fe06a3e92ec6f0e58b2806099ac05b865ee43",
    "metrics.paired_query_bootstrap": "34b8d967c45d78052472876042c5eaea7e00d8fecbe8352fbfd1847282ec20b2",
    "metrics.score_cohorts": "8728de413dc60c364547df4ea85a45bae5eae1675545820d878a7d17a4edcbb7",
}


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def function_ast_sha256(path, function_name):
    """Hash one frozen function's normalized AST, independent of line numbers."""
    tree = ast.parse(Path(path).read_text())
    node = next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name == function_name), None)
    if node is None:
        raise ValueError(f"frozen function not found: {function_name}")
    payload = ast.dump(node, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def frozen_function_bindings():
    here = Path(__file__).resolve().parent
    report_path = here / "report.py"
    metrics_path = here / "metrics.py"
    functions = {
        "report.compare_methods": (report_path, "compare_methods"),
        "report.make_report": (report_path, "make_report"),
        "metrics.paired_query_bootstrap": (metrics_path, "paired_query_bootstrap"),
        "metrics.score_cohorts": (metrics_path, "score_cohorts"),
    }
    bindings = {
        name: {"path": str(path), "file_sha256": file_sha256(path),
              "function_ast_sha256": function_ast_sha256(path, function)}
        for name, (path, function) in functions.items()
    }
    for name, expected in EXPECTED_FROZEN_AST.items():
        if bindings[name]["function_ast_sha256"] != expected:
            raise ValueError(f"frozen report primitive changed: {name}")
    return bindings


def registered_budget_columns(registration, labels):
    """Map all three integer and three fraction registrations to score columns.

    The frozen scorer stores fixed budgets in ``budgets.npy`` but stores all
    six result columns in row-aligned ``budget_labels.npy``. Fraction labels
    are registration-keyed to avoid inferring a fraction from rounded counts.
    """
    if registration.get("schema") != REGISTRATION_SCHEMA:
        raise ValueError("unsupported reporting registration")
    primary = registration.get("primary_budgets", [])
    fractions = registration.get("fraction_budgets", [])
    if len(primary) != 3 or len(fractions) != 3:
        raise ValueError("six registered budgets are required")
    expected = [f"B{int(b)}" for b in primary]
    expected.extend(_fraction_label(float(f)) for f in fractions)
    labels = [str(v) for v in np.asarray(labels).tolist()]
    if len(set(labels)) != len(labels):
        raise ValueError("score budget labels must be unique")
    if labels != expected:
        raise ValueError(f"score budget columns differ from registration: {labels!r} != {expected!r}")
    return [{"registration_kind": "fixed", "registration_value": int(b),
             "score_label": label, "column": i}
            for i, (b, label) in enumerate(zip(primary, expected[:3]))] + [
            {"registration_kind": "fraction", "registration_value": float(f),
             "score_label": label, "column": i + 3}
            for i, (f, label) in enumerate(zip(fractions, expected[3:]))]


def _fraction_label(fraction):
    percent = fraction * 100.0
    # This spelling is emitted by the frozen scorer: fraction_0.01pct etc.
    return f"fraction_{percent:g}pct"


def _check_score_result(result, name):
    missing = [k for k in REQUIRED_SCORE_ARRAYS if k not in result]
    if missing:
        raise ValueError(f"{name} score arrays are incomplete: {missing}")
    labels = np.asarray(result["budget_labels"])
    recall = np.asarray(result["recall"])
    if labels.ndim != 1 or recall.ndim != 2 or recall.shape[1] != len(labels):
        raise ValueError(f"{name} budget labels and score columns are not aligned")
    n = recall.shape[0]
    offsets = np.asarray(result.get("truth_offsets"))
    truth_ids = np.asarray(result.get("truth_ids"))
    if offsets.shape != (n + 1,) or offsets.dtype.kind not in "iu":
        raise ValueError(f"{name}.truth_offsets must have one boundary per query plus endpoint")
    if offsets[0] != 0 or offsets[-1] != len(truth_ids) or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError(f"{name} truth CSR offsets do not align to truth IDs")
    ragged_n = len(truth_ids)
    for key in REQUIRED_SCORE_ARRAYS:
        value = np.asarray(result[key])
        if key in {"budget_labels", "budgets", "truth_offsets", "truth_ids", "truth_weights"}:
            continue
        if key in {"rank_min_one_based", "rank_max_one_based"}:
            if value.shape != (ragged_n,):
                raise ValueError(f"{name}.{key} must align to ragged truth members")
            continue
        if value.ndim < 1 or value.shape[0] != n:
            raise ValueError(f"{name}.{key} query axis is not aligned")
    for key in ("truth_ids", "truth_weights"):
        if key not in result or np.asarray(result[key]).shape != (ragged_n,):
            raise ValueError(f"{name}.{key} must align to ragged truth offsets")
    identity = result.get("comparison_identity")
    if not isinstance(identity, dict):
        raise ValueError(f"{name} lacks comparison identity")
    return n


def _one_column_view(result, column):
    """Create the one-column view expected by frozen compare_methods."""
    view = dict(result)
    for key in REQUIRED_SCORE_ARRAYS:
        value = np.asarray(result[key])
        if key == "budget_labels":
            view[key] = value[column:column + 1]
        elif key == "budgets":
            # compare_methods selects by an integer key. Use a stable adapter
            # ordinal while retaining the original registered key separately.
            view[key] = np.asarray([column], dtype=np.int64)
        elif value.ndim >= 2 and value.shape[1] == len(result["budget_labels"]):
            view[key] = value[:, column:column + 1]
    return view


def compare_six_budgets(result_a, result_b, registration, *, groups=None,
                        cohort_labels=None):
    """Call frozen paired math for every registered budget, including fractions."""
    na = _check_score_result(result_a, "method_a")
    nb = _check_score_result(result_b, "method_b")
    if na != nb:
        raise ValueError("paired score arrays have different query counts")
    mapping = registered_budget_columns(registration, result_a["budget_labels"])
    registered_budget_columns(registration, result_b["budget_labels"])
    cfg = registration.get("uncertainty", {})
    if (cfg.get("bootstrap_replicates") != 2000 or cfg.get("seed") != 20261019
            or cfg.get("paired") is not True):
        raise ValueError("reporting bootstrap does not match frozen registration")
    out = []
    for item in mapping:
        column = item["column"]
        compared = frozen_report.compare_methods(
            _one_column_view(result_a, column), _one_column_view(result_b, column),
            budget=column, seed=int(cfg["seed"]), n_boot=int(cfg["bootstrap_replicates"]),
            groups=groups, cohort_labels=cohort_labels,
            cohort_min_queries=int(registration.get("cohorts", {}).get("minimum_queries", 30)))
        compared["registered_budget"] = {
            "kind": item["registration_kind"], "value": item["registration_value"],
            "score_label": item["score_label"],
        }
        out.append(compared)
    return out


def report_pair(result_a, result_b, registration, *, groups=None, cohort_labels=None):
    """Build absolute method summaries and six paired contrasts.

    The caller supplies verified role/group/cohort bindings and already
    reviewed score arrays. This function deliberately does not select a winner
    or apply a practical-margin threshold.
    """
    _check_score_result(result_a, "method_a")
    _check_score_result(result_b, "method_b")
    if groups is not None and np.asarray(groups).shape != (len(result_a["recall"]),):
        raise ValueError("query-group sidecar is not aligned to score rows")
    if cohort_labels is not None and np.asarray(cohort_labels).shape != (len(result_a["recall"]),):
        raise ValueError("cohort labels are not aligned to score rows")
    absolute_a = _absolute_with_intervals(result_a, registration, groups, cohort_labels)
    absolute_b = _absolute_with_intervals(result_b, registration, groups, cohort_labels)
    return {
        "schema": SCHEMA,
        "method_a_absolute": absolute_a,
        "method_b_absolute": absolute_b,
        "paired_comparisons": compare_six_budgets(
            result_a, result_b, registration, groups=groups, cohort_labels=cohort_labels),
        "claims": {
            "interval": "95% pointwise percentile; conditional on trained models and fixed references",
            "winner_selection": False,
            "practical_margin_claim": False,
        },
        "frozen_function_bindings": frozen_function_bindings(),
    }


def _absolute_with_intervals(result, registration, groups, cohort_labels):
    """Augment frozen absolute summaries with registered bootstrap intervals."""
    minimum = int(registration.get("cohorts", {}).get("minimum_queries", 30))
    out = frozen_report.make_report(result, cohort_labels=cohort_labels,
                                    cohort_min_queries=minimum)
    uncertainty = registration.get("uncertainty", {})
    n_boot, seed = int(uncertainty["bootstrap_replicates"]), int(uncertainty["seed"])
    scores = np.asarray(result["recall"], dtype=np.float64)
    labels = [str(x) for x in np.asarray(result["budget_labels"]).tolist()]
    group_arr = None if groups is None else np.asarray(groups)
    for col, label in enumerate(labels):
        values = scores[:, col]
        overall = frozen_metrics.paired_query_bootstrap(
            values, np.zeros_like(values), n_boot=n_boot, seed=seed, groups=group_arr)
        out["budgets"][label]["absolute_mean_ci95_percentile"] = overall["ci95_percentile"]
        out["budgets"][label]["absolute_bootstrap"] = {
            "replicates": n_boot, "seed": seed,
            "resampling_unit": "family" if group_arr is not None else "query",
            "conditional_on": "trained model and fixed reference panel"}
        if cohort_labels is None:
            continue
        cohort_rows = {str(row["cohort"]): row for row in out.get("cohorts", [])}
        labels_arr = np.asarray(cohort_labels)
        for cohort, row in cohort_rows.items():
            if row.get("status") != "scored":
                continue
            mask = labels_arr == cohort
            cohort_groups = None if group_arr is None else group_arr[mask]
            boot = frozen_metrics.paired_query_bootstrap(
                values[mask], np.zeros(int(mask.sum()), dtype=np.float64),
                n_boot=n_boot, seed=seed, groups=cohort_groups)
            per_cohort = row.setdefault("absolute_budget_intervals", {})
            per_cohort[label] = {
                "mean_recall": float(values[mask].mean()),
                "ci95_percentile": boot["ci95_percentile"],
                "bootstrap_replicates": n_boot,
                "seed": seed,
                "resampling_unit": "family" if cohort_groups is not None else "query",
                "query_count": int(mask.sum()),
            }
    return out


def fitted_vs_dev_descriptive_gap(dev_result, fitted_result):
    """Return unpaired descriptive fitted-query minus dev-query means.

    The fitted prefix and development queries are different populations, so
    this intentionally emits no bootstrap interval or significance language.
    """
    _check_score_result(dev_result, "dev")
    _check_score_result(fitted_result, "fitted")
    a, b = dev_result["comparison_identity"], fitted_result["comparison_identity"]
    for key in ("method", "map_dimensions", "reference_ids_set_sha256",
                "reference_count", "training_rows", "reference_panel"):
        if a.get(key) != b.get(key):
            raise ValueError(f"dev/fitted descriptive comparison differs on {key}")
    if dev_result.get("dataset_id") != fitted_result.get("dataset_id"):
        raise ValueError("dev/fitted descriptive comparison differs on dataset_id")
    if dev_result.get("model_identity_sha256") != fitted_result.get("model_identity_sha256"):
        raise ValueError("dev/fitted descriptive comparison differs on model identity")
    if not isinstance(dev_result.get("dataset_id"), str) or not dev_result["dataset_id"].strip():
        raise ValueError("dev/fitted descriptive comparison requires a nonempty dataset_id")
    model_identity = dev_result.get("model_identity_sha256")
    if (not isinstance(model_identity, str) or len(model_identity) != 64
            or any(c not in "0123456789abcdef" for c in model_identity.lower())):
        raise ValueError("dev/fitted descriptive comparison requires a nonempty model_identity_sha256")
    if a.get("query_role") != "dev_queries" or b.get("query_role") != "fitted_train_prefix4096":
        raise ValueError("descriptive gap requires dev and fitted-prefix score panels")
    if a.get("query_ids_sha256") == b.get("query_ids_sha256"):
        raise ValueError("dev and fitted-prefix query role identities must be distinct")
    if not np.array_equal(np.asarray(dev_result["budget_labels"]),
                          np.asarray(fitted_result["budget_labels"])):
        raise ValueError("dev and fitted panels have different registered budgets")
    out = []
    for j, label in enumerate(np.asarray(dev_result["budget_labels"]).tolist()):
        dev_mean = float(np.asarray(dev_result["recall"])[:, j].mean())
        fit_mean = float(np.asarray(fitted_result["recall"])[:, j].mean())
        out.append({"score_label": str(label), "dev_mean_recall": dev_mean,
                    "fitted_prefix_mean_recall": fit_mean,
                    "fitted_minus_dev_percentage_points": 100.0 * (fit_mean - dev_mean),
                    "interpretation": "descriptive_only; distinct query populations"})
    return out


def preflight_score_metadata(summary_paths, *, bundle_review_path, execution_review_path,
                             registration):
    """Validate reviewed score headers and ragged truth dimensions, without reading score values."""
    bundle = json.loads(Path(bundle_review_path).read_text())
    execution = json.loads(Path(execution_review_path).read_text())
    for label, review in (("bundle", bundle), ("execution", execution)):
        if review.get("status") != "passed" or review.get("failures"):
            raise ValueError(f"{label} review is not a clean pass")
    bundle_panels = {}
    for panel in bundle.get("panels", []):
        summary = panel.get("summary", {})
        bundle_panels[str(Path(summary.get("path", "")).resolve())] = panel
    output = []
    for summary_value in summary_paths:
        summary_path = Path(summary_value).resolve()
        panel = bundle_panels.get(str(summary_path))
        if panel is None:
            raise ValueError(f"summary is not listed by accepted bundle review: {summary_path}")
        summary_sha = file_sha256(summary_path)
        if panel.get("summary", {}).get("sha256") != summary_sha:
            raise ValueError("score summary changed since accepted bundle review")
        execution_sha = execution.get("checked_files", {}).get(str(summary_path))
        if execution_sha != summary_sha:
            raise ValueError("score summary is not bound by execution closure review")
        summary = json.loads(summary_path.read_text())
        labels = []
        arrays = {}
        for key, relative in summary.get("arrays", {}).items():
            path = (summary_path.parent / relative).resolve()
            declared = panel.get("score_array_files", {}).get(key, {})
            if declared.get("path") != str(path):
                raise ValueError(f"bundle array path mismatch for {key}")
            if execution.get("checked_files", {}).get(str(path)) != declared.get("sha256"):
                raise ValueError(f"array is not bound by execution closure: {key}")
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            arrays[key] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "bytes": int(path.stat().st_size)}
            if key == "budget_labels":
                labels = np.asarray(arr).tolist()
        mapping = registered_budget_columns(registration, labels)
        recall_shape = arrays.get("recall", {}).get("shape")
        coverage_shape = arrays.get("coverage", {}).get("shape")
        offsets_shape = arrays.get("truth_offsets", {}).get("shape")
        truth_shape = arrays.get("truth_ids", {}).get("shape")
        rank_min_shape = arrays.get("rank_min_one_based", {}).get("shape")
        rank_max_shape = arrays.get("rank_max_one_based", {}).get("shape")
        if (not recall_shape or len(recall_shape) != 2 or recall_shape[1] != 6
                or coverage_shape != [recall_shape[0]]
                or offsets_shape != [recall_shape[0] + 1]
                or not truth_shape or len(truth_shape) != 1
                or rank_min_shape != truth_shape or rank_max_shape != truth_shape
                or arrays.get("truth_weights", {}).get("shape") != truth_shape):
            raise ValueError("score array headers do not match query-axis/ragged-truth schema")
        identity = summary.get("comparison_identity", {})
        user = summary.get("identity", {}).get("config", {}).get("user", {})
        output.append({"summary_path": str(summary_path), "summary_sha256": summary_sha,
                       "method": identity.get("method"), "query_role": identity.get("query_role"),
                       "dataset_id": user.get("dataset_id"), "training_rows": identity.get("training_rows"),
                       "reference_panel": identity.get("reference_panel"),
                       "query_count": recall_shape[0], "truth_member_count": truth_shape[0],
                       "budget_columns": mapping, "array_headers": arrays})
    return output
