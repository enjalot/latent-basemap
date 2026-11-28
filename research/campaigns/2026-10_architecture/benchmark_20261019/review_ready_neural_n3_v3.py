"""Metadata-only N3 ready-admission adapter derived from accepted N2 readiness.

This checker does not open vector arrays or run model code. It confirms that a
fresh N3 fit configuration keeps the accepted N2 role/gather/graph/fuzzy
lineage and numerical recipe, changes only the registered dimension/method
label/output path, and matches the frozen N3 template.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

FREEZE_SHA = "794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09"
N2_VARIANT_FIELDS = {"dataset", "dimension", "output_dir"}
N3_JOB_VARIANT_FIELDS = {
    "id", "argv", "expected_outputs", "threads", "memory_gib", "disk_gib", "seconds",
}
N3_TEMPLATE_OPERATIONAL_FIELDS = {
    "dataset", "dimension", "output_dir", "edges_path", "edges_receipt_path",
    "expected_horizon_updates", "upstream_artifacts",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bind(path: Path) -> dict[str, str]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha(path)}


def read(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def check_binding(record: dict[str, Any], label: str) -> Path:
    if not isinstance(record, dict) or not record.get("path") or not record.get("sha256"):
        raise ValueError(f"missing {label} binding")
    path = Path(record["path"]).resolve()
    if not path.is_file() or sha(path) != record["sha256"]:
        raise ValueError(f"{label} binding is missing or changed: {path}")
    return path


def _without(data: dict[str, Any], keys: set[str]) -> dict[str, Any]:
    return {key: value for key, value in data.items() if key not in keys}


def _normalized_upstream_bindings(artifacts: dict[str, Any]) -> dict[str, Any]:
    normalized = {key.removesuffix("_receipt"): value for key, value in artifacts.items()}
    if set(normalized) != {"gather", "graph", "fuzzy"}:
        raise ValueError("N2 admission does not bind the exact gather/graph/fuzzy trio")
    return normalized


def review_cell(root: Path, cell: dict[str, Any], freeze: dict[str, Any]) -> dict[str, Any]:
    dataset = cell.get("dataset")
    if not isinstance(dataset, str) or not dataset:
        raise ValueError("dataset must be explicitly bound")

    admission_path = check_binding(cell.get("n2_ready_admission"), "accepted N2 ready admission")
    admission = read(admission_path)
    if (admission.get("schema") != "manager-parametric-ready-admission-v1"
            or admission.get("status") != "admitted"
            or admission.get("source_vector_values_loaded") is not False
            or admission.get("test_values_read") is not False):
        raise ValueError("N2 readiness evidence is not an accepted metadata-only admission")
    if admission.get("freeze", {}).get("sha256") != FREEZE_SHA:
        raise ValueError("N2 admission uses a different frozen evaluation registration")
    matches = [item for item in admission.get("cells", [])
               if item.get("dataset") == dataset and item.get("method") == "N2"
               and item.get("training_rows") == 2_000_000]
    if len(matches) != 1:
        raise ValueError("N2 admission does not uniquely bind the same 2M dataset")
    n2_cell = matches[0]

    n2_fit_path = check_binding(n2_cell.get("fit_spec"), "accepted N2 fit config")
    n2_job_path = check_binding(n2_cell.get("scheduler_spec"), "accepted N2 scheduler spec")
    n2_cfg = read(n2_fit_path)
    n2_job = read(n2_job_path)
    if (n2_cfg.get("dimension") != 2 or not str(n2_cfg.get("dataset", "")).endswith("-N2")
            or n2_cfg.get("roles", {}).get("train", {}).get("rows") != 2_000_000):
        raise ValueError("accepted N2 config has the wrong method, dimension, or training dose")

    manifest_path = check_binding(n2_cell.get("manifest"), "accepted role manifest")
    audit_path = check_binding(n2_cell.get("role_audit"), "accepted role audit")
    manifest = read(manifest_path)
    audit = read(audit_path)
    if (manifest.get("dataset_id") != dataset
            or manifest.get("manifest_id") != n2_cfg.get("role_manifest_id")
            or manifest.get("role_sizes", {}).get("train_2m") != 2_000_000
            or n2_cfg.get("role_manifest_path") != str(manifest_path)
            or n2_cfg.get("role_manifest_sha256") != sha(manifest_path)
            or audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_id") != manifest.get("manifest_id")
            or audit.get("manifest_sha256") != sha(manifest_path)):
        raise ValueError("accepted N2 manifest/audit lineage is inconsistent")
    if n2_cfg.get("source_manifest_id") != manifest.get("manifest_id"):
        raise ValueError("N2 source manifest differs from the accepted role manifest")

    template_path = check_binding(cell.get("n3_template"), "frozen N3 template")
    n3_template = read(template_path)
    n3_job_path = check_binding(cell.get("n3_scheduler_spec"), "N3 scheduler spec")
    n3_job = read(n3_job_path)
    if (n3_job.get("gpu") is not True or n3_job.get("is_fit") is not True
            or n3_job.get("threads", 0) < 1 or n3_job.get("threads", 0) > 4
            or n3_job.get("memory_gib", 0) <= 0 or n3_job.get("disk_gib", 0) < 0
            or n3_job.get("seconds", 0) <= 0):
        raise ValueError("N3 scheduler resource envelope is invalid")
    for field in ("threads", "memory_gib", "disk_gib", "seconds"):
        if n3_job.get(field, 0) > n2_job.get(field, 0):
            raise ValueError(f"N3 {field} budget exceeds accepted N2 job")
    argv = n3_job.get("argv", [])
    if (len(argv) != 3 or Path(argv[1]).name != "parametric_fit.py"):
        raise ValueError("N3 scheduler must invoke frozen parametric_fit.py with one config")
    n2_argv = n2_job.get("argv", [])
    if (len(n2_argv) != 3 or argv[:2] != n2_argv[:2]
            or _without(n2_job, N3_JOB_VARIANT_FIELDS) != _without(n3_job, N3_JOB_VARIANT_FIELDS)):
        raise ValueError("N3 scheduler changes the accepted N2 execution recipe")
    n3_fit_path = Path(argv[2]).resolve()
    if not n3_fit_path.is_file():
        raise ValueError("N3 fit config is missing")
    n3_cfg = read(n3_fit_path)

    if (n3_cfg.get("dataset") != n3_template.get("dataset")
            or not str(n3_cfg.get("dataset", "")).endswith("-N3")
            or n3_cfg.get("dimension") != 3
            or n3_template.get("dimension") != 3
            or n3_cfg.get("roles", {}).get("train", {}).get("rows") != 2_000_000):
        raise ValueError("N3 config does not represent the exact frozen 3D 2M template")
    expected_n3_dataset = n2_cfg["dataset"][:-len("-N2")] + "-N3"
    if n3_cfg.get("dataset") != expected_n3_dataset:
        raise ValueError("N3 dataset label is not the exact N2-to-N3 suffix change")
    output_dir = Path(n3_cfg.get("output_dir", "")).resolve()
    if not output_dir.is_absolute() or output_dir.exists():
        raise ValueError("N3 output directory must be fresh and absent")
    expected_output = str(output_dir / "fit_receipt.json")
    if n3_job.get("expected_outputs") != [expected_output]:
        raise ValueError("N3 scheduler expected output differs from its fresh fit directory")
    job_dir = root.resolve() / "jobs" / n3_job.get("id", "")
    if job_dir.exists():
        raise ValueError("N3 scheduler job directory or receipt already exists")

    # Relative to accepted N2, only the explicitly registered method/dimension
    # and fresh output directory may differ. Graph, fuzzy, horizon, roles,
    # gather, model settings and all numerical options remain byte-structure equal.
    if _without(n2_cfg, N2_VARIANT_FIELDS) != _without(n3_cfg, N2_VARIANT_FIELDS):
        raise ValueError("N3 config changes accepted N2 recipe, role, or graph lineage")
    # Relative to frozen N3, recipe fields are exact; only N2-approved graph
    # bindings and the fresh output/horizon fields may be populated.
    if _without(n3_template, N3_TEMPLATE_OPERATIONAL_FIELDS) != _without(n3_cfg, N3_TEMPLATE_OPERATIONAL_FIELDS):
        raise ValueError("N3 config differs from frozen N3 numerical template")

    horizon = n2_cell.get("full_successful_updates")
    n2_upstream = _normalized_upstream_bindings(n2_cell.get("upstream_artifacts", {}))
    cfg_upstream = _normalized_upstream_bindings(n2_cfg.get("upstream_artifacts", {}))
    n3_upstream = _normalized_upstream_bindings(n3_cfg.get("upstream_artifacts", {}))
    for name, binding in n2_upstream.items():
        check_binding(binding, f"accepted N2 {name} receipt")
    if (not isinstance(horizon, int) or horizon <= 0
            or n2_cfg.get("expected_horizon_updates") != horizon
            or n3_cfg.get("expected_horizon_updates") != horizon
            or n3_upstream != cfg_upstream
            or n3_cfg.get("edges_path") != n2_cfg.get("edges_path")
            or n3_cfg.get("edges_receipt_path") != n2_cfg.get("edges_receipt_path")
            or n2_cfg.get("edges_receipt_path") != n2_upstream["fuzzy"].get("path")
            or n2_upstream != cfg_upstream):
        raise ValueError("N3 must retain the accepted N2 graph, fuzzy edges, and full update horizon")
    freeze_cells = freeze.get("cells", [])
    if {"dataset": dataset, "method": "N3", "training_size": 2_000_000} not in freeze_cells:
        raise ValueError("N3 2M cell is not registered in the frozen matrix")
    return {
        "dataset": dataset, "method": "N3", "training_rows": 2_000_000,
        "n2_ready_admission": bind(admission_path),
        "accepted_n2_fit_config": bind(n2_fit_path),
        "accepted_n2_scheduler_spec": bind(n2_job_path),
        "n3_template": bind(template_path), "n3_fit_config": bind(n3_fit_path),
        "n3_scheduler_spec": bind(n3_job_path),
        "manifest": bind(manifest_path), "role_audit": bind(audit_path),
        "upstream_artifacts": n2_upstream,
        "full_successful_updates": horizon,
        "fresh_output_dir": str(output_dir),
        "resource_envelope": {key: n3_job[key] for key in ("threads", "memory_gib", "disk_gib", "seconds")},
        "source_vector_values_loaded": False, "fit_executed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze_path = args.root / "registrations/evaluation-freeze-v1.json"
    if sha(freeze_path) != FREEZE_SHA:
        raise ValueError("frozen evaluation registration hash mismatch")
    freeze = read(freeze_path)
    request = read(args.request)
    if request.get("schema") != "manager-parametric-n3-ready-admission-request-v1":
        raise ValueError("unsupported N3 readiness request schema")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    cells = [review_cell(args.root, cell, freeze) for cell in request.get("cells", [])]
    if not cells:
        raise ValueError("N3 readiness request has no cells")
    result = {"schema": "manager-parametric-n3-ready-admission-v1", "status": "ready",
        "issued_utc": datetime.now(timezone.utc).isoformat(),
        "request": bind(args.request), "freeze": bind(freeze_path),
        "reviewer": bind(Path(__file__)), "source_vector_values_loaded": False,
        "fit_executed": False, "test_values_read": False, "cells": cells,
        "scope": "metadata readiness only; numerical N3 fits remain separately gated"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
    print(json.dumps({"output": str(args.output.resolve()), "sha256": sha(args.output), "status": result["status"]}))


if __name__ == "__main__":
    main()
