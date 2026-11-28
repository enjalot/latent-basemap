"""Metadata-only admission check for remaining 2M three-method reports.

This adapter binds one staged v3 report bundle to a captured accepted-board
snapshot and the frozen report consumer. It never loads score values or runs
report arithmetic. Root review is still required before the report job runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from . import run_method_comparison_report_v3 as consumer

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
REPO = Path("/home/enjalot/code/latent-basemap")
STAGER = REPO / "experiments/benchmark_20261019/stage_remaining_2m_reports_v3.py"
RUNNER = REPO / "experiments/benchmark_20261019/run_method_comparison_report_v3.py"
ADAPTER = REPO / "experiments/benchmark_20261019/method_comparison_report_adapter_v3.py"
METRICS = REPO / "experiments/benchmark_20261019/metrics.py"
REPORT = REPO / "experiments/benchmark_20261019/report.py"
REPORTING_REGISTRATION = ROOT / "registrations/reporting-v1.json"
EVALUATION_FREEZE = ROOT / "registrations/evaluation-freeze-v1.json"
REPORTING_REGISTRATION_SHA256 = "59d55f7b5762fb23c07405301a9b117a3feeecada95fb55123185d7de7f3ca7c"
EVALUATION_FREEZE_SHA256 = "794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09"
METHODS = ("N2", "U2-d", "U2-n60")
SIZE = 2_000_000
DATASETS = frozenset({"jina-multilingual", "monet-clip", "minilm-mix", "monet-dino-full"})
COHORT_DIMENSIONS = {
    "jina-multilingual": frozenset({"language", "original_corpus"}),
    "monet-clip": frozenset({"source_collection"}),
    "minilm-mix": frozenset({"corpus"}),
    "monet-dino-full": frozenset({"source_collection"}),
}
COHORT_LABELS = {
    "jina-multilingual": ("language", "original corpus source"),
    "monet-clip": ("source collection",),
    "minilm-mix": ("original corpus source",),
    "monet-dino-full": ("source collection",),
}
COHORT_DIMENSION_KEYS = {
    "jina-multilingual": ("language", "original_corpus"),
    "monet-clip": ("source_collection",),
    "minilm-mix": ("corpus",),
    "monet-dino-full": ("source_collection",),
}
EXPECTED_REFS = frozenset({"ref_train_2m", "ref_heldout_1000000", "train_union_proj_3x_2m"})
EXPECTED_QUERIES = frozenset({"dev_queries", "fitted_train_prefix4096"})
DEPENDENCIES = {
    "experiments/benchmark_20261019/run_method_comparison_report_v3.py": "cbe93d7623a9ee721ae0f9acd24278a03e7119f8ec0de4ccc0073903794c8a99",
    "experiments/benchmark_20261019/method_comparison_report_adapter_v3.py": "9a8472ca11a9b801f10b3680b8401df8f139db0aff70e0e8aa1fdbdf71e09ee7",
    "experiments/benchmark_20261019/metrics.py": "14ffca9867a32dcc68cb9732dc3d4cf7bbd83f8a14f623ef4de5b25f16627a69",
    "experiments/benchmark_20261019/report.py": "9f9497f96359a96812460a26cbd9664c6e4384e5d816fc93f5fbadcbbc1c5354",
}
STAGER_SHA256 = "8c5a64911867f621451a4bd586736229688eeba9e6d1f87b6c28497807891b29"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def binding(path: Path) -> dict[str, str]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha(path)}


def verify_binding(record: dict[str, Any], label: str) -> Path:
    if not isinstance(record, dict) or not record.get("path") or not record.get("sha256"):
        raise ValueError(f"{label} binding is incomplete")
    path = Path(record["path"]).resolve()
    if not path.is_file() or sha(path) != record["sha256"]:
        raise ValueError(f"{label} binding changed: {path}")
    return path


def _review(path: Path, count: int, label: str) -> dict[str, Any]:
    item = json.loads(path.read_text())
    if item.get("status") != "passed" or item.get("failures"):
        raise ValueError(f"{label} is not a clean accepted review")
    panels = item.get("panels")
    if not isinstance(panels, list) or len(panels) != count:
        raise ValueError(f"{label} must contain exactly {count} panels")
    return item


def _board_cell(board: dict[str, Any], dataset: str, method: str) -> dict[str, Any]:
    matches = [cell for cell in board.get("cells", [])
               if cell.get("dataset") == dataset and cell.get("size") == SIZE
               and cell.get("method") == method]
    if len(matches) != 1:
        raise ValueError(f"board must contain exactly one {dataset}/{SIZE}/{method} cell")
    return matches[0]


def _validate_request_metadata(request_path: Path, board_path: Path) -> dict[str, Any]:
    request_path, board_path = Path(request_path).resolve(), Path(board_path).resolve()
    if board_path == (ROOT / "reviews.json").resolve():
        raise ValueError("admission requires an immutable captured board snapshot")
    request = json.loads(request_path.read_text())
    if request.get("schema") != "benchmark-method-comparison-report-request-v1":
        raise ValueError("unexpected report request schema")
    if request.get("status") != "draft_for_manager_admission":
        raise ValueError("report request is not a draft awaiting admission")
    dataset, size = request.get("dataset_id"), request.get("training_rows")
    if dataset not in DATASETS or size != SIZE:
        raise ValueError("request dataset or training size is outside the 2M completion scope")
    if request.get("methods") != list(METHODS):
        raise ValueError("request method order/set differs from frozen three-method panel")
    if request.get("query_roles") != ["dev_queries", "fitted_train_prefix4096"]:
        raise ValueError("request query roles differ from frozen development comparison")
    if set(request.get("references", [])) != EXPECTED_REFS or len(request.get("references", [])) != 3:
        raise ValueError("request references differ from registered 2M populations")
    if request.get("bootstrap") != {"replicates": 2000, "seed": 20261019,
                                      "resampling_unit": "audited query identity family"}:
        raise ValueError("request bootstrap differs from registered report")
    if request.get("registered_cohort_dimensions") != list(COHORT_DIMENSION_KEYS[dataset]):
        raise ValueError("request cohort dimensions differ from frozen registration")

    bundle_path = verify_binding(request.get("input_bundle"), "report input bundle")
    job_path = verify_binding(request.get("scheduler_spec"), "report scheduler spec")
    job = json.loads(job_path.read_text())
    report_output = Path(request.get("expected_output", "")).resolve()
    if not report_output.is_absolute() or report_output.exists():
        raise ValueError("report output path must be fresh and absent")
    if (job.get("argv") != [str(REPO / ".venv/bin/python"), "-m",
                            "experiments.benchmark_20261019.run_method_comparison_report_v3",
                            "--input-bundle", str(bundle_path), "--output", str(report_output)]
            or job.get("expected_outputs") != [str(report_output)]):
        raise ValueError("scheduler command/output does not bind the staged report request")
    if (job.get("threads"), job.get("memory_gib"), job.get("seconds"),
            job.get("disk_gib"), job.get("gpu"), job.get("is_fit")) != (2, 1, 900, .02, False, False):
        raise ValueError("scheduler resource settings differ from the reviewed report envelope")
    if (ROOT / "jobs" / str(job.get("id", ""))).exists():
        raise ValueError("scheduler job ID has already been used")

    board = json.loads(board_path.read_text())
    bundle, registration, validated_cells = consumer.validate_bundle(bundle_path, load_values=False)
    if sha(REPORTING_REGISTRATION) != REPORTING_REGISTRATION_SHA256:
        raise ValueError("frozen reporting registration changed")
    reporting_binding = bundle.get("reporting_registration", {})
    if reporting_binding != binding(REPORTING_REGISTRATION):
        raise ValueError("bundle does not bind the frozen reporting registration")
    if (registration.get("schema") != "benchmark-development-reporting-v1"
            or registration.get("comparative_claim_min_training_rows") != SIZE):
        raise ValueError("consumer reporting registration differs from the frozen 2M contract")
    if sha(EVALUATION_FREEZE) != EVALUATION_FREEZE_SHA256:
        raise ValueError("frozen evaluation registration changed")
    freeze = json.loads(EVALUATION_FREEZE.read_text())
    if freeze.get("cohorts", {}).get("fields", {}).get(dataset) != list(COHORT_LABELS[dataset]):
        raise ValueError("frozen cohort axes differ from the supported dataset contract")
    if (bundle.get("status") != "draft_for_manager_review" or bundle.get("dataset_id") != dataset
            or bundle.get("training_rows") != size or bundle.get("methods") != list(METHODS)
            or set(bundle.get("reference_panels", [])) != EXPECTED_REFS
            or len(bundle.get("reference_panels", [])) != 3):
        raise ValueError("consumer-validated bundle identity differs from report request")
    cell_methods = [cell.get("method") for cell in bundle.get("cells", [])]
    validated_methods = [row["cell"].get("method") for row in validated_cells]
    if cell_methods != list(METHODS) or validated_methods != list(METHODS):
        raise ValueError("consumer-validated bundle method order/set differs from the exact three methods")
    if len(bundle.get("cells", [])) != 3 or len(validated_cells) != 3:
        raise ValueError("bundle must contain exactly three validated method cells")

    for record, validated in zip(bundle["cells"], validated_cells):
        method = record.get("method")
        cell = _board_cell(board, dataset, method)
        if cell.get("accepted_public_panels") != 6:
            raise ValueError(f"board has not accepted six public panels for {dataset}/{method}")
        expected_review = cell.get("public_review") or cell.get("dev_arithmetic_review")
        expected_coordinate = cell.get("coordinate_review") or cell.get("dev_coordinate_review")
        expected_execution = cell.get("public_execution_review")
        if not expected_review or not expected_coordinate or not expected_execution:
            raise ValueError(f"board lacks public arithmetic/coordinate/execution reviews for {method}")
        if (record.get("bundle_review") != binding(Path(expected_review))
                or record.get("coordinate_review") != binding(Path(expected_coordinate))
                or record.get("execution_review") != binding(Path(expected_execution))):
            raise ValueError(f"bundle review bindings differ from accepted board for {method}")
        if validated["cell"].get("dataset_id") != dataset or validated["cell"].get("training_rows") != SIZE:
            raise ValueError(f"consumer-validated cell identity differs for {method}")
        if set(record.get("cohorts", {})) != COHORT_DIMENSIONS[dataset]:
            raise ValueError(f"bundle cohort axes differ from frozen registration for {dataset}/{method}")
        manifest_binding = record.get("role_manifest", {})
        manifest_path = verify_binding(manifest_binding, f"{method} role manifest")
        manifest = json.loads(manifest_path.read_text())
        for dimension, cohort_binding in record["cohorts"].items():
            receipt_path = verify_binding(cohort_binding.get("receipt", {}),
                                          f"{method}/{dimension} cohort receipt")
            receipt = json.loads(receipt_path.read_text())
            if (receipt.get("status") != "complete" or receipt.get("dataset_id") != dataset
                    or receipt.get("role_manifest", {}).get("manifest_id") != manifest.get("manifest_id")
                    or receipt.get("role_manifest", {}).get("sha256") != manifest_binding.get("sha256")):
                raise ValueError(f"source cohort receipt does not bind exact dataset/manifest for {method}/{dimension}")
            label_binding = cohort_binding.get("labels", {})
            label_path = verify_binding(label_binding, f"{method}/{dimension} cohort labels")
            label_record = (receipt.get("roles", {}).get("dev_queries", {})
                            .get("dimensions", {}).get(dimension, {}).get("labels", {}))
            if (Path(label_record.get("path", "")).resolve() != label_path
                    or label_record.get("sha256") != label_binding.get("sha256")):
                raise ValueError(f"cohort labels are not bound by the source receipt for {method}/{dimension}")
        panels = validated.get("panels", {})
        expected_keys = {f"{query}::{ref}" for query in EXPECTED_QUERIES for ref in EXPECTED_REFS}
        if len(panels) != 6 or set(panels) != expected_keys:
            raise ValueError(f"consumer-validated panel grid is incomplete for {method}")
        fit_review_path = Path(cell.get("fit_review", "")).resolve()
        if not fit_review_path.is_file():
            raise ValueError(f"accepted fit review is missing for {method}")
        fit_review = json.loads(fit_review_path.read_text())
        if fit_review.get("status") != "passed" or fit_review.get("failures"):
            raise ValueError(f"fit review is not a clean accepted review for {method}")
        fit_record = fit_review.get("fit_receipt", {})
        if not fit_record.get("path") or not fit_record.get("sha256"):
            raise ValueError(f"accepted fit review lacks fit receipt for {method}")
        fit_path = verify_binding(fit_record, f"{method} fit receipt")
        for output in panels.values():
            if (Path(output.get("fit_receipt_path", "")).resolve() != fit_path
                    or output.get("fit_receipt_sha256") != fit_record["sha256"]):
                raise ValueError(f"score panel does not bind accepted fit receipt for {method}")

    dependencies = {}
    for relative, path in zip(DEPENDENCIES, (RUNNER, ADAPTER, METRICS, REPORT)):
        digest = sha(path)
        expected = DEPENDENCIES[relative]
        if digest != expected:
            raise ValueError(f"qualified report dependency changed: {relative}")
        dependencies[relative] = digest
    stager_binding = binding(STAGER)
    if stager_binding["sha256"] != STAGER_SHA256:
        raise ValueError("qualified report stager changed")
    return {
        "request": binding(request_path), "board_snapshot": binding(board_path),
        "input_bundle": binding(bundle_path), "scheduler_spec": binding(job_path),
        "dataset_id": dataset, "training_rows": SIZE, "methods": list(METHODS),
        "report_output": str(report_output), "fit_reviews": [
            {"method": method, **binding(Path(_board_cell(board, dataset, method)["fit_review"]))}
            for method in METHODS],
        "validated_public_cells": 3, "validated_public_panels": 18,
        "registered_cohort_dimensions": list(COHORT_LABELS[dataset]),
        "reporting_registration": binding(REPORTING_REGISTRATION),
        "evaluation_freeze": binding(EVALUATION_FREEZE),
        "qualified_source_sha256": dependencies,
        "stager_source": stager_binding,
        "score_values_read": False,
    }


def review(request_path: Path, board_path: Path, output_path: Path) -> dict[str, Any]:
    output_path = Path(output_path).resolve()
    if output_path.exists():
        raise FileExistsError(output_path)
    checked = _validate_request_metadata(request_path, board_path)
    result = {"schema": "manager-remaining-2m-three-method-report-admission-v2",
              "status": "admitted", "failures": [],
              "jobs": [{"scheduler_spec": checked["scheduler_spec"],
                        "bundle": checked["input_bundle"],
                        "dataset_id": checked["dataset_id"],
                        "methods": checked["methods"],
                        "training_rows": checked["training_rows"],
                        "claim_scope": "registered_comparison"}],
              "qualified_source_sha256": checked["qualified_source_sha256"],
              "request": checked["request"],
              "board_snapshot": checked["board_snapshot"],
              "stager_source": checked["stager_source"],
              "metadata_preflight": {"status": "passed", "bundle": checked["input_bundle"],
                                     "validated_cells": checked["validated_public_cells"],
                                     "validated_panels": checked["validated_public_panels"],
                                     "score_values_read": False},
              "score_values_read": False,
              "final_independent_output_review_required": True}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--board", type=Path, required=True,
                        help="immutable captured accepted-board snapshot")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(review(args.request, args.board, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
