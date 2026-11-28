"""Stage 2M three-method reports from accepted review metadata.

Public report staging verifies the accepted public summaries and their lineage.
Sealed staging reads only the accepted execution-review JSON and copies its
summary/array bindings into the existing test-report request schema; it never
opens a sealed summary or score array. Root admission remains responsible for
checking those bytes before any report execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
REPO = Path("/home/enjalot/code/latent-basemap")
SIZE = 2_000_000
METHODS = ("N2", "U2-d", "U2-n60")
PUBLIC_QUERY_ROLES = {"dev_queries", "fitted_train_prefix4096"}
PUBLIC_REFERENCES = {"ref_train_2m", "ref_heldout_1000000", "train_union_proj_3x_2m"}
TEST_REFERENCES = {"ref_train_2m", "ref_heldout_1000000", "train_union_proj_3x_2m"}

# Paths are the currently reviewed role lineages. Cohort field names here are
# the exact manifest dimensions; required labels come from evaluation-freeze.
DATASETS = {
    "jina-multilingual": {
        "manifest": "datasets/jina-multilingual/roles-rowwise-v3/manifest.json",
        "audit": "reports/jina-multilingual-rowwise-role-independent-audit-v3.json",
        "cohort": "datasets/jina-multilingual/cohorts-rowwise-v3-axes-v1/cohort-receipt.json",
        "dimensions": {"language": "language", "original corpus source": "original_corpus"},
        "optional_dimensions": {"source_register"},
    },
    "monet-clip": {
        "manifest": "datasets/monet-clip/roles-rowwise-v1/manifest-source-index-receipt-corrected-v2.json",
        "audit": "reports/monet-clip-source-receipt-derivative-audit-v1.json",
        "cohort": "datasets/monet-clip/cohorts-rowwise-v2-source-index-corrected-v1/cohort-receipt.json",
        "pilot_input_bundle": "reports/method-comparison/input-bundles-512k-v4/monet-clip-512k-input-bundle-v1.json",
        "pilot_report_review": "reports/method-comparison/draft-inputs/monet-clip-524k-method-comparison-report-v1-review-v2.json",
        "dimensions": {"source collection": "source_collection"},
        "optional_dimensions": set(),
    },
    "minilm-mix": {
        "manifest": "datasets/minilm-mix/roles-v5/manifest.json",
        "audit": "reports/minilm-mix-role-independent-audit-v5d.json",
        "cohort": "datasets/minilm-mix/cohorts-rowwise-v5/cohort-receipt.json",
        "dimensions": {"original corpus source": "corpus"},
        "optional_dimensions": set(),
    },
    "monet-dino-full": {
        "manifest": "datasets/monet-dino-full/roles-paired-assignment-rowwise-v3/manifest.json",
        "audit": "reports/dino-paired-rowwise-role-independent-audit-v1.json",
        "cohort": "datasets/monet-dino-full/cohorts-paired-v3/cohort-receipt.json",
        "dimensions": {"source collection": "source_collection"},
        "optional_dimensions": set(),
    },
}

REPORTING = ROOT / "registrations/reporting-v1.json"
FREEZE = ROOT / "registrations/evaluation-freeze-v1.json"
PUBLIC_RUNNER = REPO / "experiments/benchmark_20261019/run_method_comparison_report_v3.py"
PUBLIC_REVIEWER = REPO / "experiments/benchmark_20261019/review_method_comparison_report_output_v2.py"
TEST_RUNNER = REPO / "experiments/benchmark_20261019/test_report_v2.py"
TEST_REPORT = REPO / "experiments/benchmark_20261019/report.py"
METRICS = REPO / "experiments/benchmark_20261019/metrics.py"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def bind(path: Path) -> dict[str, str]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha(path)}


def require_clean_review(path: Path, expected_panels: int) -> dict[str, Any]:
    review = read(path)
    if review.get("status") != "passed" or review.get("failures"):
        raise ValueError(f"review is not a clean pass: {path}")
    panels = review.get("panels")
    if not isinstance(panels, list) or len(panels) != expected_panels:
        raise ValueError(f"expected exactly {expected_panels} reviewed panels: {path}")
    return review


def validate_dimensions(dataset: str, freeze: dict[str, Any], cohort: dict[str, Any]) -> dict[str, str]:
    config = DATASETS[dataset]
    registered = freeze.get("cohorts", {}).get("fields", {}).get(dataset)
    expected_labels = list(config["dimensions"])
    if not isinstance(registered, list) or set(registered) != set(expected_labels) or len(registered) != len(expected_labels):
        raise ValueError(f"frozen cohort axes do not match required axes for {dataset}")
    dimensions = cohort.get("roles", {}).get("dev_queries", {}).get("dimensions", {})
    if not isinstance(dimensions, dict):
        raise ValueError(f"cohort dimensions missing for {dataset}")
    required = set(config["dimensions"].values())
    allowed = required | set(config["optional_dimensions"])
    present = set(dimensions)
    if not required <= present or present - allowed:
        raise ValueError(f"required/unknown cohort dimensions for {dataset}: missing={required-present}, unknown={present-allowed}")
    return dict(config["dimensions"])


def validate_lineage(dataset: str, manifest_path: Path, audit_path: Path, cohort_path: Path,
                     freeze: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    manifest, audit, cohort = read(manifest_path), read(audit_path), read(cohort_path)
    manifest_sha = sha(manifest_path)
    if manifest.get("dataset_id") != dataset or manifest.get("identity_status") != "verified":
        raise ValueError(f"role manifest dataset/identity mismatch: {manifest_path}")
    if manifest.get("role_sizes", {}).get("train_2m") != SIZE:
        raise ValueError(f"role manifest is not the registered 2M training family: {manifest_path}")
    if (audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_id") != manifest.get("manifest_id")
            or audit.get("manifest_sha256") != manifest_sha):
        raise ValueError(f"role audit does not bind exact manifest: {audit_path}")
    role_manifest = cohort.get("role_manifest", {})
    if (cohort.get("status") != "complete" or cohort.get("dataset_id") != dataset
            or role_manifest.get("manifest_id") != manifest.get("manifest_id")
            or role_manifest.get("sha256") != manifest_sha):
        raise ValueError(f"source cohort receipt does not bind exact manifest: {cohort_path}")
    checks = cohort.get("checks", {})
    if (checks.get("dev_and_test_query_roles_only") is not True
            or checks.get("query_order_matches_role_manifest") is not True
            or any(checks.get(key) is not False for key in
                   ("embedding_values_opened", "model_outputs_opened", "scores_or_outcomes_opened"))):
        raise ValueError(f"source cohort receipt is not metadata-only: {cohort_path}")
    validate_dimensions(dataset, freeze, cohort)
    if dataset == "monet-clip":
        validate_clip_pilot_derivative_link(manifest, cohort_path)
    return manifest, audit, cohort, manifest_sha


def validate_clip_pilot_derivative_link(manifest: dict[str, Any], cohort_path: Path) -> dict[str, Any]:
    """Check the CLIP cohort derivative through its accepted 512K report bundle."""
    config = DATASETS["monet-clip"]
    bundle_path = ROOT / config["pilot_input_bundle"]
    review_path = ROOT / config["pilot_report_review"]
    report_review = require_clean_review(review_path, 3)
    if report_review.get("dataset_id") != "monet-clip" or report_review.get("training_rows") != 524288:
        raise ValueError("CLIP pilot report review has the wrong dataset or training size")
    spec_binding = report_review.get("scheduler_spec", {})
    spec_path = Path(spec_binding.get("path", ""))
    if not spec_path.is_file() or sha(spec_path) != spec_binding.get("sha256"):
        raise ValueError("CLIP pilot report scheduler spec is not bound")
    spec = read(spec_path)
    argv = spec.get("argv", [])
    try:
        bundle_arg = Path(argv[argv.index("--input-bundle") + 1]).resolve()
    except (ValueError, IndexError) as exc:
        raise ValueError("CLIP pilot report spec lacks its input bundle") from exc
    if bundle_arg != bundle_path.resolve() or not bundle_path.is_file():
        raise ValueError("CLIP pilot report spec points to another input bundle")
    bundle = read(bundle_path)
    if (bundle.get("dataset_id") != "monet-clip" or bundle.get("training_rows") != 524288
            or bundle.get("methods") != list(METHODS)):
        raise ValueError("CLIP pilot input bundle has incorrect report identity")
    cells = bundle.get("cells", [])
    by_method = {item.get("method"): item for item in cells
                 if item.get("dataset_id") == "monet-clip" and item.get("training_rows") == 524288}
    if len(cells) != 3 or set(by_method) != set(METHODS):
        raise ValueError("CLIP pilot input bundle is not the exact three-method report")
    cohort_binding = bind(cohort_path)
    for method, cell in by_method.items():
        receipt = cell.get("cohorts", {}).get("source_collection", {}).get("receipt", {})
        if cell.get("manifest_id") != manifest.get("manifest_id") or receipt != cohort_binding:
            raise ValueError(f"CLIP pilot report does not bind derivative cohort lineage for {method}")
    return {"pilot_input_bundle": bind(bundle_path), "pilot_report_review": bind(review_path),
            "pilot_report_spec": bind(spec_path), "cohort_receipt": cohort_binding}


def _identity(summary: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    identity = summary.get("comparison_identity") or summary.get("identity", {}).get("comparison_identity") or {}
    user = summary.get("identity", {}).get("config", {}).get("user", {})
    return identity, user


def _panel_summary(record: dict[str, Any], *, dataset: str, method: str,
                   manifest_path: Path, manifest_sha: str, query_roles: set[str],
                   reference_panels: set[str], verify_bytes: bool,
                   accepted_identity: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    summary_binding = record.get("summary")
    if not isinstance(summary_binding, dict) or not summary_binding.get("path") or not summary_binding.get("sha256"):
        raise ValueError("review panel lacks a summary binding")
    summary_path = Path(summary_binding["path"]).resolve()
    if verify_bytes and sha(summary_path) != summary_binding["sha256"]:
        raise ValueError(f"summary hash differs from accepted review: {summary_path}")
    # Test mode is deliberately metadata-only: the execution closure is the
    # authoritative source of panel and array hashes, and summary files stay closed.
    if not verify_bytes:
        expected = accepted_identity or {}
        if (expected.get("dataset_id") != dataset or expected.get("method") != method
                or expected.get("training_rows") != SIZE or expected.get("query_role") != "test_queries"
                or expected.get("reference_panel") not in reference_panels
                or expected.get("role_manifest_id") != read(manifest_path).get("manifest_id")
                or Path(expected.get("role_manifest_path", "")).resolve() != manifest_path.resolve()):
            raise ValueError(f"test execution metadata identity mismatch: {summary_path}")
        arrays = record.get("output_arrays")
        if not isinstance(arrays, dict) or not arrays:
            raise ValueError("test execution panel lacks accepted output-array bindings")
        arrays_sha = {}
        for name, item in arrays.items():
            if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
                raise ValueError(f"test array binding incomplete: {name}")
            if Path(item["path"]).resolve().parent != summary_path.parent:
                raise ValueError(f"test array is outside the bound score panel: {name}")
            arrays_sha[name] = item["sha256"]
        return {"summary_path": str(summary_path), "summary_sha256": summary_binding["sha256"],
                "method": method, "reference_panel": expected["reference_panel"],
                "arrays_sha256": arrays_sha}, {}

    summary = read(summary_path)
    identity, user = _identity(summary)
    source = summary.get("source_role_identity", {})
    if (identity.get("training_rows") != SIZE or identity.get("method") != method
            or user.get("dataset_id") != dataset
            or identity.get("query_role") not in query_roles
            or identity.get("reference_panel") not in reference_panels
            or source.get("manifest_id") != read(manifest_path).get("manifest_id")
            or Path(source.get("manifest_path", "")).resolve() != manifest_path.resolve()
            or source.get("manifest_sha256") != manifest_sha):
        raise ValueError(f"public summary identity is mismatched: {summary_path}")
    return summary, {"path": str(summary_path), "sha256": summary_binding["sha256"]}


def _test_execution_identity(panel: dict[str, Any], dataset: str, method: str, manifest: dict[str, Any],
                             manifest_path: Path) -> dict[str, Any]:
    executions = [item for item in panel.get("executions", []) if item.get("kind") == "score"]
    if len(executions) != 1:
        raise ValueError("accepted test panel must bind exactly one score execution")
    execution = executions[0]
    spec_binding, receipt_binding = execution.get("spec", {}), execution.get("receipt", {})
    spec_path, receipt_path = Path(spec_binding.get("path", "")), Path(receipt_binding.get("path", ""))
    if not spec_path.is_file() or sha(spec_path) != spec_binding.get("sha256"):
        raise ValueError("test execution scheduler spec is missing or changed")
    if not receipt_path.is_file() or sha(receipt_path) != receipt_binding.get("sha256"):
        raise ValueError("test execution scheduler receipt is missing or changed")
    receipt = read(receipt_path)
    if receipt.get("status") != "complete" or receipt.get("returncode") != 0:
        raise ValueError("test score scheduler receipt did not complete successfully")
    spec = read(spec_path)
    canonical_spec_sha = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    if receipt.get("spec_sha256") != canonical_spec_sha:
        raise ValueError("test scheduler receipt does not bind the retained canonical spec")
    argv = spec.get("argv", [])
    try:
        config_text = argv[argv.index("--config") + 1]
        config = json.loads(config_text)
        role_manifest_arg = Path(argv[argv.index("--role-manifest") + 1]).resolve()
    except (ValueError, IndexError, json.JSONDecodeError) as exc:
        raise ValueError("test score execution spec lacks parseable identity inputs") from exc
    if role_manifest_arg != manifest_path.resolve():
        raise ValueError("test score execution spec uses a different role manifest")
    if (config.get("dataset_id") != dataset or config.get("method") != method
            or config.get("dataset_id") != manifest.get("dataset_id")
            or config.get("role_manifest_id") != manifest.get("manifest_id")
            or config.get("training_rows") != SIZE
            or config.get("query_role") != "test_queries"
            or config.get("reference_panel") not in TEST_REFERENCES):
        raise ValueError("test score execution spec identity does not match registered cell")
    config["role_manifest_path"] = str(role_manifest_arg)
    return config


def validate_public_cell(dataset: str, method: str, cell: dict[str, Any],
                         manifest: dict[str, Any], manifest_path: Path, manifest_sha: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if cell.get("dataset") != dataset or cell.get("method") != method or cell.get("size") != SIZE:
        raise ValueError("board cell dataset/method/training size mismatch")
    if cell.get("accepted_public_panels") != 6:
        raise ValueError(f"public panels incomplete for {dataset}/{method}")
    review_path = Path(cell.get("public_review") or cell.get("dev_arithmetic_review") or "")
    execution_path = Path(cell.get("public_execution_review", ""))
    coordinate_path = Path(cell.get("coordinate_review") or cell.get("dev_coordinate_review") or "")
    if not review_path.is_file() or not execution_path.is_file() or not coordinate_path.is_file():
        raise ValueError(f"accepted public arithmetic/coordinate/execution review paths missing for {dataset}/{method}")
    review = require_clean_review(review_path, 6)
    coordinate = require_clean_review(coordinate_path, 6)
    execution = require_clean_review(execution_path, 6)
    reviews = {}
    coordinate_panels = {}
    expected_keys = set()
    for panel in review["panels"]:
        summary_path = Path(panel["summary"]["path"]).resolve()
        if sha(summary_path) != panel["summary"]["sha256"]:
            raise ValueError(f"public summary hash changed: {summary_path}")
        summary = read(summary_path)
        identity, user = _identity(summary)
        source = summary.get("source_role_identity", {})
        if (identity.get("training_rows") != SIZE or identity.get("method") != method
                or user.get("dataset_id") != dataset
                or identity.get("query_role") not in PUBLIC_QUERY_ROLES
                or identity.get("reference_panel") not in PUBLIC_REFERENCES
                or source.get("manifest_id") != manifest.get("manifest_id")
                or Path(source.get("manifest_path", "")).resolve() != manifest_path.resolve()
                or source.get("manifest_sha256") != manifest_sha):
            raise ValueError(f"public score identity mismatch: {summary_path}")
        fit_path = Path(user.get("fit_receipt", "")).resolve()
        fit_sha = user.get("fit_receipt_sha256")
        if not fit_sha or not fit_path.is_file() or sha(fit_path) != fit_sha:
            raise ValueError(f"public score does not bind current fit receipt: {summary_path}")
        key = (identity["query_role"], identity["reference_panel"])
        if key in expected_keys:
            raise ValueError(f"duplicate public panel: {key}")
        expected_keys.add(key)
        reviews[str(summary_path)] = (summary, key)
    for panel in coordinate["panels"]:
        binding = panel.get("summary", {})
        path = str(Path(binding.get("path", "")).resolve())
        if not binding.get("sha256") or path in coordinate_panels:
            raise ValueError("coordinate review has duplicate or incomplete summary bindings")
        role_manifest = panel.get("role_manifest", {})
        if (Path(role_manifest.get("path", "")).resolve() != manifest_path.resolve()
                or role_manifest.get("sha256") != manifest_sha):
            raise ValueError("coordinate review is bound to a different role manifest")
        coordinate_panels[path] = (binding["sha256"], panel)
    if len(expected_keys) != 6 or {role for role, _ in expected_keys} != PUBLIC_QUERY_ROLES or {panel for _, panel in expected_keys} != PUBLIC_REFERENCES:
        raise ValueError(f"public bundle is not exact 2×3 panel grid: {dataset}/{method}")
    execution_summaries = {}
    for panel in execution["panels"]:
        binding = panel.get("summary", {})
        key = str(Path(binding.get("path", "")).resolve())
        if key not in reviews or reviews[key][0] is None:
            raise ValueError("public execution closure summary does not match bundle review")
        if binding.get("sha256") != sha(Path(key)):
            raise ValueError("public execution closure summary hash mismatch")
        arrays = panel.get("output_arrays", {})
        if not arrays:
            raise ValueError("public execution closure lacks output-array bindings")
        for entry in arrays.values():
            path = Path(entry["path"])
            if not path.is_file() or sha(path) != entry.get("sha256"):
                raise ValueError(f"public score array binding changed: {path}")
        execution_summaries[key] = panel
        arithmetic_binding = panel.get("arithmetic_review", {})
        if (Path(arithmetic_binding.get("path", "")).resolve() != review_path.resolve()
                or arithmetic_binding.get("sha256") != sha(review_path)):
            raise ValueError("public execution panel is bound to another arithmetic review")
        coord_binding = panel.get("coordinate_review", {})
        if (Path(coord_binding.get("path", "")).resolve() != coordinate_path.resolve()
                or coord_binding.get("sha256") != sha(coordinate_path)):
            raise ValueError("public execution panel is bound to another coordinate review")
    if set(execution_summaries) != set(reviews):
        raise ValueError("public execution closure does not cover exact reviewed summaries")
    if set(coordinate_panels) != set(reviews):
        raise ValueError("coordinate review does not cover exact arithmetic summaries")
    for path, (summary, _) in reviews.items():
        coordinate_sha, coordinate_panel = coordinate_panels[path]
        if coordinate_sha != sha(Path(path)):
            raise ValueError("coordinate review summary hash differs from current accepted summary")
        user = summary.get("identity", {}).get("config", {}).get("user", {})
        fit = coordinate_panel.get("fit", {})
        if fit.get("path") != user.get("fit_receipt") or fit.get("sha256") != user.get("fit_receipt_sha256"):
            raise ValueError("coordinate review does not bind the exact scored model")
    return {"review_path": review_path, "coordinate_path": coordinate_path,
            "execution_path": execution_path, "review": review,
            "coordinate": coordinate, "execution": execution}, [
        {"summary_path": path, "summary": item[0], "query_role": item[1][0], "reference_panel": item[1][1],
         "execution_panel": execution_summaries[path]} for path, item in reviews.items()]


def validate_test_cell(dataset: str, method: str, cell: dict[str, Any],
                       manifest: dict[str, Any], manifest_path: Path,
                       reference_panels: set[str] = TEST_REFERENCES) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    if cell.get("dataset") != dataset or cell.get("method") != method or cell.get("size") != SIZE:
        raise ValueError("board cell dataset/method/training size mismatch")
    if cell.get("accepted_test_panels") != 3:
        raise ValueError(f"test panels incomplete for {dataset}/{method}")
    review_path = Path(cell.get("test_review", ""))
    execution_path = Path(cell.get("test_execution_review", ""))
    if not execution_path.is_file() or not review_path.is_file():
        raise ValueError(f"accepted test review paths missing for {dataset}/{method}")
    bundle = require_clean_review(review_path, 3)
    execution = require_clean_review(execution_path, 3)
    panel_rows = []
    seen = set()
    bundle_by_path = {str(Path(p.get("summary", {}).get("path", "")).resolve()): p for p in bundle["panels"]}
    for panel in execution["panels"]:
        accepted_identity = _test_execution_identity(panel, dataset, method, manifest, manifest_path)
        coordinate_binding = panel.get("coordinate_review", {})
        arithmetic_binding = panel.get("arithmetic_review", {})
        if (not coordinate_binding.get("path") or not coordinate_binding.get("sha256")
                or not Path(coordinate_binding["path"]).is_file()
                or sha(Path(coordinate_binding["path"])) != coordinate_binding["sha256"]):
            raise ValueError("test execution panel lacks its accepted coordinate review binding")
        coordinate_review = read(Path(coordinate_binding["path"]))
        checked_files = coordinate_review.get("checked_files", {})
        if (coordinate_review.get("status") != "passed" or coordinate_review.get("failures")
                or coordinate_review.get("dataset") != dataset
                or coordinate_review.get("method") != method
                or coordinate_review.get("training_size") != SIZE
                or len(coordinate_review.get("panels", [])) != 3
                or checked_files.get(str(manifest_path.resolve())) != sha(manifest_path)):
            raise ValueError("test coordinate review is not a passed exact dataset/method/manifest review")
        coord_panels = {p.get("panel") for p in coordinate_review["panels"]}
        if coord_panels != TEST_REFERENCES:
            raise ValueError("test coordinate review does not cover the exact three reference panels")
        if (Path(arithmetic_binding.get("path", "")).resolve() != review_path.resolve()
                or arithmetic_binding.get("sha256") != sha(review_path)):
            raise ValueError("test execution panel is bound to another arithmetic review")
        record, _ = _panel_summary(panel, dataset=dataset, method=method,
                                   manifest_path=manifest_path, manifest_sha="",
                                   query_roles=set(), reference_panels=reference_panels,
                                   verify_bytes=False, accepted_identity=accepted_identity)
        key = record["reference_panel"]
        if key in seen or key not in reference_panels:
            raise ValueError(f"duplicate/unregistered test panel: {dataset}/{method}/{key}")
        summary_path = record["summary_path"]
        bundle_panel = bundle_by_path.get(summary_path)
        if bundle_panel is None or bundle_panel.get("summary", {}).get("sha256") != record["summary_sha256"]:
            raise ValueError("test arithmetic bundle and execution closure summary bindings differ")
        seen.add(key)
        panel_rows.append(record)
    if seen != reference_panels or len(panel_rows) != 3:
        raise ValueError(f"test closure is not exact three-panel set: {dataset}/{method}")
    return execution_path, execution, panel_rows


def reference_count(manifest: dict[str, Any], panel: str) -> int:
    roles = {
        "ref_train_2m": ("train_2m",),
        "ref_heldout_1000000": ("ref_heldout",),
        "train_union_proj_3x_2m": ("train_2m", "proj_4m"),
    }[panel]
    sizes = manifest.get("role_sizes", {})
    if any(role not in sizes for role in roles):
        raise ValueError(f"manifest lacks registered roles for {panel}")
    return sum(int(sizes[role]) for role in roles)


def dataset_config(dataset: str) -> dict[str, Any]:
    if dataset not in DATASETS:
        raise ValueError(f"unregistered dataset: {dataset}")
    cfg = DATASETS[dataset]
    return {key: ROOT / value for key, value in cfg.items() if key in {"manifest", "audit", "cohort"}}


def inspect_dataset(dataset: str, board: dict[str, Any]) -> dict[str, Any]:
    """Return readiness without reading score arrays or sealed summaries."""
    cfg = DATASETS[dataset]
    cells = {(c.get("dataset"), c.get("method")): c for c in board.get("cells", [])
             if c.get("size") == SIZE}
    rows = []
    for method in METHODS:
        cell = cells.get((dataset, method))
        if cell is None:
            rows.append({"method": method, "ready_public": False, "ready_test": False,
                         "reason": "board cell missing"})
            continue
        rows.append({"method": method, "status": cell.get("status"),
                     "ready_public": cell.get("accepted_public_panels") == 6
                                    and bool(cell.get("public_review") or cell.get("dev_arithmetic_review"))
                                    and bool(cell.get("coordinate_review") or cell.get("dev_coordinate_review"))
                                    and bool(cell.get("public_execution_review")),
                     "ready_test": cell.get("accepted_test_panels") == 3
                                  and bool(cell.get("test_review"))
                                  and bool(cell.get("test_execution_review")),
                     "public_review": cell.get("public_review") or cell.get("dev_arithmetic_review"),
                     "coordinate_review": cell.get("coordinate_review") or cell.get("dev_coordinate_review"),
                     "public_execution_review": cell.get("public_execution_review"),
                     "test_review": cell.get("test_review"),
                     "test_execution_review": cell.get("test_execution_review")})
    required_axes = list(cfg["dimensions"])
    return {"dataset": dataset, "training_rows": SIZE, "methods": rows,
            "all_public_ready": all(row.get("ready_public") for row in rows),
            "all_test_ready": all(row.get("ready_test") for row in rows),
            "required_cohort_axes": required_axes}


def _report_role_bindings(manifest: dict[str, Any], manifest_path: Path, audit: dict[str, Any]) -> dict[str, Any]:
    role_bindings = {}
    for output_role, manifest_role, audit_role in (
        ("dev_queries", "dev_queries", "dev_queries"),
        ("fitted_train_prefix4096", "train_512k", "fitted_queries")):
        ids_path = Path(manifest["role_id_arrays"][manifest_role])
        rows_path = Path(manifest["role_arrays"][manifest_role])
        if not ids_path.is_absolute(): ids_path = manifest_path.parent / ids_path
        if not rows_path.is_absolute(): rows_path = manifest_path.parent / rows_path
        group = audit["query_identity_groups"][audit_role]
        group_path = Path(group["path"])
        if not group_path.is_absolute(): group_path = ROOT / group_path
        group_path = group_path.resolve()
        if sha(group_path) != group["sha256"]:
            raise ValueError(f"audited family sidecar changed: {group_path}")
        role_bindings[output_role] = {"manifest_role": manifest_role,
            "prefix_rows": 4096 if output_role == "fitted_train_prefix4096" else None,
            "ids": bind(ids_path), "rows": bind(rows_path), "groups": bind(group_path)}
    return role_bindings


def build_public_cell_record(dataset: str, method: str, manifest: dict[str, Any],
                             audit: dict[str, Any], cohort: dict[str, Any],
                             manifest_path: Path, audit_path: Path, cohort_path: Path,
                             manifest_sha: str, cohort_axes: dict[str, str],
                             validated: dict[str, Any], summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Build exactly the production cell record from validated accepted reviews."""
    panels = []
    for item in summaries:
        user = item["summary"].get("identity", {}).get("config", {}).get("user", {})
        panels.append({"query_role": item["query_role"],
            "reference_panel": item["reference_panel"],
            "source_reference_panel": item["reference_panel"],
            "summary": bind(Path(item["summary_path"])),
            "fit_receipt_sha256": user["fit_receipt_sha256"]})
    cohort_dims = cohort["roles"]["dev_queries"]["dimensions"]
    cohort_bindings = {}
    for label, dimension in cohort_axes.items():
        dimension_record = cohort_dims[dimension]
        labels_path = Path(dimension_record["labels"]["path"]).resolve()
        if sha(labels_path) != dimension_record["labels"]["sha256"]:
            raise ValueError(f"cohort label binding changed: {labels_path}")
        cohort_bindings[dimension] = {"labels": bind(labels_path),
                                      "receipt": bind(cohort_path),
                                      "registered_axis": label}
    return {"dataset_id": dataset, "method": method, "training_rows": SIZE,
            "manifest_id": manifest["manifest_id"], "role_manifest": bind(manifest_path),
            "role_audit": bind(audit_path), "bundle_review": bind(validated["review_path"]),
            "coordinate_review": bind(validated["coordinate_path"]),
            "execution_review": bind(validated["execution_path"]),
            **({"cohort_derivative_lineage": validate_clip_pilot_derivative_link(manifest, cohort_path)}
               if dataset == "monet-clip" else {}),
            "query_roles": _report_role_bindings(manifest, manifest_path, audit),
            "cohorts": cohort_bindings, "panels": panels}


def build_public_bundle_document(dataset: str, manifest: dict[str, Any],
                                manifest_path: Path, cells: list[dict[str, Any]],
                                reference_panels: set[str]) -> dict[str, Any]:
    """Build the exact bundle document consumed by the frozen report runner."""
    if manifest.get("dataset_id") != dataset or any(
            cell.get("manifest_id") != manifest.get("manifest_id")
            or Path(cell.get("role_manifest", {}).get("path", "")).resolve() != manifest_path.resolve()
            for cell in cells):
        raise ValueError("public bundle cells do not share the exact bound manifest")
    return {"schema": "benchmark-method-comparison-input-bundle-v1",
        "campaign_root": str(ROOT), "dataset_id": dataset, "training_rows": SIZE,
        "methods": [cell["method"] for cell in cells],
        "reference_panels": sorted(reference_panels),
        "reporting_registration": bind(REPORTING), "cells": cells,
        "status": "draft_for_manager_review",
        "numerical_report_execution": "not authorized by this staging artifact"}


def stage_public(dataset: str, board: dict[str, Any], output_root: Path) -> dict[str, Any]:
    paths = dataset_config(dataset)
    freeze = read(FREEZE)
    manifest, audit, cohort, manifest_sha = validate_lineage(
        dataset, paths["manifest"], paths["audit"], paths["cohort"], freeze)
    cells_by_method = {(c.get("dataset"), c.get("method")): c for c in board.get("cells", [])
                       if c.get("size") == SIZE}
    cohort_axes = validate_dimensions(dataset, freeze, cohort)
    cells = []
    common_refs = None
    for method in METHODS:
        cell = cells_by_method.get((dataset, method))
        if cell is None:
            raise ValueError(f"missing board cell: {dataset}/{method}")
        result, summaries = validate_public_cell(dataset, method, cell, manifest,
                                                 paths["manifest"], manifest_sha)
        refs = {item["reference_panel"] for item in summaries}
        if common_refs is None:
            common_refs = refs
        elif refs != common_refs:
            raise ValueError(f"methods use different public reference panels: {dataset}")
        cells.append(build_public_cell_record(dataset, method, manifest, audit, cohort,
            paths["manifest"], paths["audit"], paths["cohort"], manifest_sha,
            cohort_axes, result, summaries))
    outdir = output_root / dataset
    bundle_path = outdir / "development.input-bundle.json"
    report_path = outdir / "development.report.json"
    job_path = outdir / "development.job.json"
    request_path = outdir / "development.request.json"
    index_path = outdir / "development.index.json"
    for path in (bundle_path, report_path, job_path, request_path, index_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    bundle = build_public_bundle_document(dataset, manifest, paths["manifest"], cells,
                                         common_refs or set())
    outdir.mkdir(parents=True, exist_ok=True)
    bundle_path.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n")
    job_id = f"{dataset}-2m-three-method-development-v1"
    job = {"id": job_id, "argv": [str(REPO / ".venv/bin/python"), "-m",
        "experiments.benchmark_20261019.run_method_comparison_report_v3", "--input-bundle",
        str(bundle_path.resolve()), "--output", str(report_path.resolve())],
        "threads": 2, "memory_gib": 1, "seconds": 900, "disk_gib": 0.02,
        "gpu": False, "is_fit": False, "env": {},
        "expected_outputs": [str(report_path.resolve())]}
    job_path.write_text(json.dumps(job, indent=2, sort_keys=True) + "\n")
    request = {"schema": "benchmark-method-comparison-report-request-v1",
        "status": "draft_for_manager_admission", "dataset_id": dataset,
        "training_rows": SIZE, "methods": list(METHODS),
        "query_roles": ["dev_queries", "fitted_train_prefix4096"],
        "references": sorted(common_refs or []),
        "bootstrap": {"replicates": 2000, "seed": 20261019,
                      "resampling_unit": "audited query identity family"},
        "input_bundle": bind(bundle_path), "scheduler_spec": bind(job_path),
        "expected_output": str(report_path.resolve()),
        "registered_cohort_dimensions": list(cohort_axes.values())}
    request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n")
    index = {"schema": "remaining-2m-development-report-index-v1",
        "dataset_id": dataset, "training_rows": SIZE, "status": "draft_for_manager_review",
        "input_bundle": bind(bundle_path), "request": bind(request_path),
        "scheduler_spec": bind(job_path), "expected_output": str(report_path.resolve())}
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    return index


def stage_test_request(dataset: str, board: dict[str, Any], output_root: Path) -> dict[str, Any]:
    paths = dataset_config(dataset)
    freeze = read(FREEZE)
    manifest, audit, cohort, manifest_sha = validate_lineage(
        dataset, paths["manifest"], paths["audit"], paths["cohort"], freeze)
    cells_by_method = {(c.get("dataset"), c.get("method")): c for c in board.get("cells", [])
                       if c.get("size") == SIZE}
    scores, accepted_reviews = [], []
    for method in METHODS:
        cell = cells_by_method.get((dataset, method))
        if cell is None:
            raise ValueError(f"missing board cell: {dataset}/{method}")
        execution_path, execution, rows = validate_test_cell(dataset, method, cell, manifest, paths["manifest"])
        accepted_reviews.append(bind(execution_path))
        for record in rows:
            scores.append({**record, "reference_count": reference_count(manifest, record["reference_panel"])})
    expected = {(method, panel) for method in METHODS for panel in TEST_REFERENCES}
    seen = {(entry["method"], entry["reference_panel"]) for entry in scores}
    if len(scores) != 9 or seen != expected:
        raise ValueError("sealed report requires exact three methods × three test panels")
    freeze_path, registration_path = FREEZE, REPORTING
    code = {str(path.resolve()): sha(path) for path in (TEST_RUNNER, TEST_REPORT, METRICS)}
    outdir = output_root / dataset / "test-pooled"
    spec_path, job_path, request_path, dependency_path = (
        outdir / "test-report.spec.json", outdir / "test-report.job.json",
        outdir / "test-report.request.json", outdir / "cohort-followup-plan.json")
    report_dir = outdir / "output"
    completion_path = report_dir / "completion-manifest.json"
    for path in (spec_path, job_path, request_path, dependency_path, report_dir):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    spec = {"schema": "benchmark-test-report-spec-v2", "dataset_id": dataset,
        "training_rows": SIZE, "evaluation_freeze_path": str(freeze_path),
        "evaluation_freeze_sha256": sha(freeze_path),
        "reporting_registration_path": str(registration_path),
        "reporting_registration_sha256": sha(registration_path),
        "role_manifest_path": str(paths["manifest"]), "role_manifest_sha256": manifest_sha,
        "role_manifest_id": manifest["manifest_id"],
        "role_audit_path": str(paths["audit"]), "role_audit_sha256": sha(paths["audit"]),
        "scores": [{"method": item["method"], "reference_panel": item["reference_panel"],
                    "summary_path": item["summary_path"], "summary_sha256": item["summary_sha256"],
                    "arrays_sha256": item["arrays_sha256"], "reference_count": item["reference_count"]}
                   for item in scores], "reporter_code_sha256": code,
        "output_dir": str(report_dir.resolve())}
    job = {"schema": "benchmark-scheduled-job-v1", "id": f"{dataset}-2m-test-report-staged-v1",
        "argv": [str(REPO / ".venv/bin/python"), "-m",
                 "experiments.benchmark_20261019.test_report_v2", "--spec", str(spec_path.resolve())],
        "threads": 1, "memory_gib": 2, "seconds": 1800, "disk_gib": 0.25,
        "gpu": False, "is_fit": False, "expected_outputs": [str(completion_path.resolve())]}
    request = {"schema": "benchmark-test-report-admission-request-v2",
        "report_spec": {"path": str(spec_path.resolve()), "sha256": None},
        "scheduler_spec": {"path": str(job_path.resolve()), "sha256": None},
        "accepted_test_execution_reviews": accepted_reviews,
        "source_scope": f"sealed test report for accepted {dataset} 2M N2/U2-d/U2-n60 panels; pooled descriptive comparisons and registered family bootstrap only",
        "numerical_report_run": False}
    axis_human = list(DATASETS[dataset]["dimensions"])
    dependency = {"schema": "benchmark-test-cohort-report-pending-base-v1",
        "status": "awaiting_root_test_report_admission_execution_and_review",
        "dataset_id": dataset, "training_rows": SIZE,
        "base_completion_expected": str(completion_path.resolve()),
        "base_review_required": True, "required_axes": axis_human,
        "cohort_receipt": bind(paths["cohort"]), "role_manifest": bind(paths["manifest"]),
        "role_audit": bind(paths["audit"]), "cohort_reports_are_not_staged_or_executable": True}
    outdir.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    job_path.write_text(json.dumps(job, indent=2, sort_keys=True) + "\n")
    request["report_spec"]["sha256"] = sha(spec_path)
    request["scheduler_spec"]["sha256"] = sha(job_path)
    request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n")
    dependency_path.write_text(json.dumps(dependency, indent=2, sort_keys=True) + "\n")
    return {"dataset_id": dataset, "report_spec": bind(spec_path),
            "scheduler_spec": bind(job_path), "request": bind(request_path),
            "cohort_followup_plan": bind(dependency_path),
            "sealed_summaries_or_arrays_opened": False}


def stage_cohort_reports(dataset: str, base_completion_path: Path,
                         base_review_path: Path, output_root: Path) -> list[dict[str, Any]]:
    """Stage registered cohort requests after pooled report completion/review.

    This adapter consumes only the base completion/review metadata and frozen
    source-label bindings. It does not open test summaries or score arrays.
    """
    paths = dataset_config(dataset)
    freeze = read(FREEZE)
    manifest, audit, cohort, manifest_sha = validate_lineage(
        dataset, paths["manifest"], paths["audit"], paths["cohort"], freeze)
    completion = read(base_completion_path)
    base_review = read(base_review_path)
    if (completion.get("schema") != "benchmark-test-report-completion-v1"
            or completion.get("status") != "complete"
            or completion.get("dataset_id") != dataset
            or completion.get("training_rows") != SIZE
            or completion.get("role_manifest_path") != str(paths["manifest"])
            or completion.get("role_manifest_sha256") != manifest_sha
            or completion.get("role_audit_path") != str(paths["audit"])
            or completion.get("role_audit_sha256") != sha(paths["audit"])):
        raise ValueError(f"pooled completion does not bind exact dataset/manifest: {base_completion_path}")
    spec_path = Path(completion.get("spec_path", "")).resolve()
    if not spec_path.is_file() or sha(spec_path) != completion.get("spec_sha256"):
        raise ValueError("pooled completion report-spec binding is missing or stale")
    base_review_rec = bind(base_review_path)
    if base_review.get("status") != "passed" or base_review.get("failures"):
        raise ValueError(f"pooled report review is not a clean pass: {base_review_path}")
    matched = [item for item in base_review.get("reports", [])
               if item.get("dataset") == dataset
               and item.get("completion") == bind(base_completion_path)
               and item.get("status") == "passed"
               and item.get("method_panels") == 9]
    if len(matched) != 1:
        raise ValueError("pooled review does not uniquely accept the exact nine-panel completion")
    axes = validate_dimensions(dataset, freeze, cohort)
    expected_labels = set(axes)
    if set(completion.get("cohort_axes", {})) != expected_labels:
        raise ValueError("pooled completion cohort axis list differs from frozen registration")
    role = cohort.get("roles", {}).get("test_queries", {})
    if not role:
        raise ValueError("frozen source receipt lacks test-query cohort labels")
    role_rows = Path(manifest["role_arrays"]["test_queries"])
    role_ids = Path(manifest["role_id_arrays"]["test_queries"])
    if not role_rows.is_absolute(): role_rows = paths["manifest"].parent / role_rows
    if not role_ids.is_absolute(): role_ids = paths["manifest"].parent / role_ids
    role_rows, role_ids = role_rows.resolve(), role_ids.resolve()
    group = audit["query_identity_groups"]["test_queries"]
    group_path = Path(group["path"])
    if not group_path.is_absolute(): group_path = ROOT / group_path
    group_path = group_path.resolve()
    if sha(group_path) != group["sha256"]:
        raise ValueError("test query identity-family sidecar changed")
    out_root = output_root / dataset / "test-cohorts"
    code = {str(path.resolve()): sha(path) for path in
            (REPO / "experiments/benchmark_20261019/test_cohort_report_v2.py",
             TEST_RUNNER, TEST_REPORT, METRICS)}
    staged = []
    for human_axis, dimension in axes.items():
        axis_record = role.get("dimensions", {}).get(dimension)
        if not isinstance(axis_record, dict):
            raise ValueError(f"registered test cohort dimension missing: {dataset}/{dimension}")
        label_binding = axis_record.get("labels", {})
        labels_path = Path(label_binding.get("path", ""))
        if not labels_path.is_absolute(): labels_path = paths["cohort"].parent / labels_path
        labels_path = labels_path.resolve()
        if not labels_path.is_file() or sha(labels_path) != label_binding.get("sha256"):
            raise ValueError(f"frozen cohort-label binding changed: {labels_path}")
        out_dir = out_root / dimension
        binding_path = out_dir / "cohort-label-binding-v1.json"
        cohort_spec_path = out_dir / "cohort-report.spec.json"
        job_path = out_dir / "cohort-report.job.json"
        request_path = out_dir / "cohort-report.request.json"
        output_dir = out_dir / "output"
        for target in (binding_path, cohort_spec_path, job_path, request_path, output_dir):
            if target.exists(): raise FileExistsError(f"refusing to overwrite {target}")
        out_dir.mkdir(parents=True, exist_ok=True)
        binding_doc = {
            "schema": "benchmark-report-cohort-label-binding-v1", "status": "complete",
            "dataset_id": dataset, "role_manifest_id": manifest["manifest_id"],
            "role_manifest_sha256": manifest_sha, "role": "test_queries",
            "dimension": dimension, "cohort_axis": human_axis,
            "source_cohort_receipt": bind(paths["cohort"]), "role_audit": bind(paths["audit"]),
            "dev_role_path": str(role_rows), "dev_role_sha256": sha(role_rows),
            "ordered_ids_path": str(role_ids), "ordered_ids_sha256": sha(role_ids),
            "source_candidate_pool_complete_sha256": None, "source_vector_receipt_sha256": None,
            "outputs": {labels_path.name: {"sha256": sha(labels_path)}},
            "labels": {"path": str(labels_path), "sha256": sha(labels_path),
                       "dtype": label_binding.get("dtype"), "shape": label_binding.get("shape")},
            "raw_counts": axis_record.get("raw_counts"),
            "minimum_queries": axis_record.get("minimum_queries"),
            "missing_label": axis_record.get("missing_label"),
            "unsupported_cohorts_are_missing": axis_record.get("unsupported_cohorts_are_missing"),
            "checks": cohort.get("checks"), "test_metadata_labels_accessed": True,
            "outcomes_opened": False,
            "policy": {"membership": cohort.get("membership_policy"), "dimension": dimension},
            "extractor_code_sha256": cohort.get("extractor_code_sha256")}
        binding_path.write_text(json.dumps(binding_doc, indent=2, sort_keys=True) + "\n")
        cohort_spec = {
            "schema": "benchmark-test-cohort-report-spec-v1", "dataset_id": dataset,
            "training_rows": SIZE, "cohort_axis": human_axis, "cohort_dimension": dimension,
            "test_report_completion_path": str(base_completion_path.resolve()),
            "test_report_completion_sha256": sha(base_completion_path),
            "evaluation_freeze_path": str(FREEZE), "evaluation_freeze_sha256": sha(FREEZE),
            "role_manifest_path": str(paths["manifest"]), "role_manifest_sha256": manifest_sha,
            "role_manifest_id": manifest["manifest_id"],
            "role_audit_path": str(paths["audit"]), "role_audit_sha256": sha(paths["audit"]),
            "cohort_binding_path": str(binding_path.resolve()),
            "cohort_binding_sha256": sha(binding_path),
            "identity_group_ids_path": str(group_path), "identity_group_ids_sha256": sha(group_path),
            "output_dir": str(output_dir.resolve()), "reporter_code_sha256": code}
        cohort_spec_path.write_text(json.dumps(cohort_spec, indent=2, sort_keys=True) + "\n")
        job_id = f"{dataset}-2m-test-cohort-{dimension}-v1"
        job = {"schema": "benchmark-scheduled-job-v1", "id": job_id,
            "argv": [str(REPO / ".venv/bin/python"), "-m",
                     "experiments.benchmark_20261019.test_cohort_report_v2", "--spec",
                     str(cohort_spec_path.resolve())], "threads": 1, "memory_gib": 2,
            "seconds": 1200, "disk_gib": 0.25, "gpu": False, "is_fit": False,
            "expected_outputs": [str((output_dir / "completion-manifest.json").resolve())]}
        job_path.write_text(json.dumps(job, indent=2, sort_keys=True) + "\n")
        request = {"schema": "benchmark-test-cohort-report-admission-request-v2",
            "status": "draft_for_manager_admission", "dataset_id": dataset,
            "training_rows": SIZE, "cohort_axis": human_axis,
            "cohort_dimension": dimension,
            "base_test_report_completion": bind(base_completion_path),
            "base_test_report_review": base_review_rec,
            "cohort_binding": bind(binding_path), "report_spec": bind(cohort_spec_path),
            "scheduler_spec": bind(job_path),
            "expected_output": str((output_dir / "completion-manifest.json").resolve()),
            "claim_scope": f"registered held-out {human_axis} cohorts; categories below 30 queries remain unsupported",
            "numerical_cohort_report_run": False}
        request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n")
        staged.append({"dataset_id": dataset, "cohort_axis": human_axis,
            "dimension": dimension, "binding": bind(binding_path),
            "report_spec": bind(cohort_spec_path), "scheduler_spec": bind(job_path),
            "request": bind(request_path), "expected_output": str((output_dir / "completion-manifest.json").resolve())})
    return staged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", type=Path, default=ROOT / "reviews.json")
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "reports/remaining-2m-report-staging-v1")
    parser.add_argument("--dataset", choices=tuple(DATASETS), action="append")
    parser.add_argument("--readiness-only", action="store_true")
    parser.add_argument("--stage-public", action="store_true")
    parser.add_argument("--stage-sealed-request", action="store_true")
    parser.add_argument("--stage-cohort-reports", action="store_true")
    parser.add_argument("--base-completion", type=Path)
    parser.add_argument("--base-review", type=Path)
    args = parser.parse_args()
    board = read(args.board)
    datasets = args.dataset or list(DATASETS)
    results = []
    if args.stage_cohort_reports:
        if len(datasets) != 1 or args.base_completion is None or args.base_review is None:
            parser.error("--stage-cohort-reports requires one --dataset, --base-completion, and --base-review")
        dataset = datasets[0]
        results.append({"cohorts": stage_cohort_reports(dataset, args.base_completion,
            args.base_review, args.output_root)})
        print(json.dumps(results, indent=2, sort_keys=True))
        return
    for dataset in datasets:
        if args.readiness_only:
            results.append(inspect_dataset(dataset, board))
            continue
        if args.stage_public:
            results.append({"public": stage_public(dataset, board, args.output_root)})
        if args.stage_sealed_request:
            results.append({"sealed": stage_test_request(dataset, board, args.output_root)})
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
