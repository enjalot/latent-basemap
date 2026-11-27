"""Audited adapter for the registered 2M-to-4M growth/stability diagnostic.

This module reads only public development and fitted-training coordinate roles.
It requires accepted fit reviews and binds every coordinate and ID file to the
audited manifest and fit receipt before calling the frozen report arithmetic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .report import bind_registered_diagnostics, growth_stability_diagnostics

DIAGNOSTICS_REGISTRATION_SHA256 = "1ff4c0b78de98c951959402eda7c0c8356b307d6b3e91280e62901eb20bd1f23"
MATRIX_FREEZE_SHA256 = "794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09"
REPORT_SOURCE_SHA256 = "9f9497f96359a96812460a26cbd9664c6e4384e5d816fc93f5fbadcbbc1c5354"
REGISTERED_METHODS = {"N2", "U2-d", "U2-n60"}


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _resolve(path: str | Path, parent: Path) -> Path:
    p = Path(path)
    return (p if p.is_absolute() else parent / p).resolve()


def _bound(item: dict, parent: Path, label: str) -> tuple[Path, str]:
    if not isinstance(item, dict) or not {"path", "sha256"}.issubset(item):
        raise ValueError(f"{label} must bind a path and SHA256")
    path = _resolve(item["path"], parent)
    expected = item["sha256"]
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA256 mismatch: {path}")
    return path, actual


def _read_json(item: dict, parent: Path, label: str) -> tuple[dict, dict]:
    path, digest = _bound(item, parent, label)
    value = json.loads(path.read_text())
    return value, {"path": str(path), "sha256": digest}


def _role_paths(manifest: dict, manifest_path: Path, role: str) -> tuple[Path, str]:
    if role not in manifest.get("role_id_arrays", {}) or role not in manifest.get("role_id_sha256", {}):
        raise ValueError(f"manifest lacks stable IDs for registered role {role}")
    path = _resolve(manifest["role_id_arrays"][role], manifest_path.parent)
    digest = sha256(path)
    if digest != manifest["role_id_sha256"][role]:
        raise ValueError(f"manifest role ID sidecar changed: {role}")
    return path, digest


def _read_ids(path: Path, expected_sha: str, role: str, *, require_unique: bool = True) -> np.ndarray:
    if sha256(path) != expected_sha:
        raise ValueError(f"stable-ID artifact changed for {role}")
    ids = np.load(path, mmap_mode="r", allow_pickle=False)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError(f"invalid ordered stable-ID sidecar for {role}")
    if require_unique and len(np.unique(ids)) != len(ids):
        raise ValueError(f"duplicate stable IDs in {role}")
    return ids


def _accepted_fit(fit_binding: dict, review_binding: dict, parent: Path,
                  manifest: dict, manifest_sha: str, size: int, method: str,
                  dimension: int, role_audit_binding: dict) -> tuple[dict, dict, dict]:
    fit, fit_ref = _read_json(fit_binding, parent, f"{size} fit receipt")
    review, review_ref = _read_json(review_binding, parent, f"{size} fit review")
    if fit.get("status") != "complete":
        raise ValueError(f"{size} fit did not complete")
    if review.get("status") != "passed" or review.get("failures"):
        raise ValueError(f"{size} fit review is not an accepted passing review")
    if review.get("schema") not in {
        "benchmark-parametric-fit-manager-review-v1",
        "benchmark-manager-umap-fit-review-v1",
        "benchmark-native-fit-manager-review-v1",
    }:
        raise ValueError(f"unsupported {size} manager fit review schema")
    no_test = (review.get("sealed_test_values_read") is False
               if review.get("schema") == "benchmark-manager-umap-fit-review-v1"
               else review.get("test_queries_opened") is False)
    if not no_test:
        raise ValueError("fit review does not attest that sealed test values stayed closed")
    reviewed_fit = review.get("fit_receipt")
    if not isinstance(reviewed_fit, dict):
        raise ValueError("fit review does not bind its fit receipt")
    reviewed_path = _resolve(reviewed_fit.get("path", ""), parent)
    if reviewed_path != Path(fit_ref["path"]) or reviewed_fit.get("sha256") != fit_ref["sha256"]:
        raise ValueError("fit review binds a different fit receipt")
    binding = fit.get("binding", {})
    recipe = binding.get("recipe", {})
    fit_size = fit.get("training_size", fit.get("training_rows", fit.get("rows", binding.get("training_size", binding.get("train_rows", recipe.get("dataset_rows"))))))
    fit_dim = fit.get("dimension", binding.get("dimension", fit.get("parameters", {}).get("dimension")))
    fit_method = fit.get("method") or binding.get("method") or fit.get("parameters", {}).get("method")
    if fit_method is None:
        fit_method = str(fit.get("dataset", binding.get("dataset", ""))).rsplit("-", 1)[-1]
    manifest_id = fit.get("role_manifest_id", binding.get("role_manifest_id"))
    fit_manifest_sha = fit.get("role_manifest_sha256", binding.get("role_manifest_sha256"))
    if (int(fit_size or -1) != size or int(fit_dim or -1) != dimension
            or fit_method != method or manifest_id != manifest.get("manifest_id")
            or fit_manifest_sha != manifest_sha):
        raise ValueError(f"{size} fit does not match registered dataset/method/size/dimension/manifest")
    for key, expected in (("method", method), ("training_size", size), ("dimension", dimension)):
        if key not in review:
            continue
        actual = review[key] if key == "method" else int(review[key])
        if actual != expected:
            raise ValueError(f"fit review {key} differs from registered cell")
    reviewed_audit = review.get("role_audit")
    if not isinstance(reviewed_audit, dict):
        raise ValueError("fit review lacks its role-audit binding")
    if (_resolve(reviewed_audit.get("path", ""), parent) != Path(role_audit_binding["path"])
            or reviewed_audit.get("sha256") != role_audit_binding["sha256"]):
        raise ValueError("fit review uses a different role audit")
    return fit, review, {"fit_receipt": fit_ref, "fit_review": review_ref}


def _review_coordinate(review: dict, role: str, record_binding: dict) -> None:
    summaries = review.get("coordinates", {})
    summary = summaries.get(role)
    if review.get("schema") == "benchmark-manager-umap-fit-review-v1":
        if role != "train" or review.get("saved_train_coordinate_sha256") != record_binding["sha256"]:
            raise ValueError(f"UMAP review does not bind the saved training coordinates for {role}")
    else:
        if not isinstance(summary, dict) or summary.get("finite") is not True:
            raise ValueError(f"accepted fit review lacks finite-coordinate witness for {role}")
        if (summary.get("sha256") != record_binding["sha256"]
                or summary.get("shape") != record_binding["shape"]):
            raise ValueError(f"fit review coordinate witness differs for {role}")
    checked = review.get("checked_files", [])
    if isinstance(checked, dict):
        entries = [{"path": path, "sha256": digest} for path, digest in checked.items()]
    else:
        entries = checked
    if not any(Path(x.get("path", "")).resolve() == Path(record_binding["path"]).resolve()
               and x.get("sha256") == record_binding["sha256"] for x in entries):
        raise ValueError(f"fit review does not hash-bind the coordinate file for {role}")


def _coordinate_record(fit: dict, role: str, method: str) -> dict:
    if method in {"U2-d", "U2-n60", "U3-d"}:
        if role == "train":
            record = fit.get("coordinates", {}).get("train")
        else:
            raise ValueError("UMAP development coordinates must come from an accepted projection receipt")
    else:
        record = fit.get("inference_roles", {}).get(role, {}).get("coordinates")
    if not isinstance(record, dict):
        raise ValueError(f"fit receipt lacks coordinates for {role}")
    return record


def _checked_coordinates(record: dict, parent: Path, expected_rows: int,
                         dimension: int, label: str) -> tuple[np.ndarray, dict]:
    path = _resolve(record.get("path", ""), parent)
    expected_sha = record.get("sha256")
    if not expected_sha or sha256(path) != expected_sha:
        raise ValueError(f"coordinate file hash mismatch: {label}")
    coords = np.load(path, mmap_mode="r", allow_pickle=False)
    if coords.dtype != np.float32 or coords.shape != (expected_rows, dimension):
        raise ValueError(f"coordinate shape/dtype mismatch: {label}")
    if not np.isfinite(coords).all():
        raise ValueError(f"nonfinite coordinates: {label}")
    declared = record.get("shape")
    if declared is not None and list(declared) != [expected_rows, dimension]:
        raise ValueError(f"coordinate receipt shape mismatch: {label}")
    return coords, {"path": str(path), "sha256": expected_sha,
                    "shape": [expected_rows, dimension], "dtype": "float32"}


def _fit_role_identity(fit: dict, role: str, method: str) -> tuple[str | None, str | None]:
    identity = fit.get("role_identity", {}).get(role, {})
    if not identity:
        identity = fit.get("inference_roles", {}).get(role, {})
    path = identity.get("ids_path")
    digest = identity.get("ids_sha256") or identity.get("ordered_ids_sha256")
    return path, digest


def _umap_dev_projection(entry: dict, parent: Path, fit_ref: dict,
                         manifest: dict, manifest_ref: dict, manifest_sha: str, size: int,
                         method: str, dimension: int, fit_review_ref: dict,
                         audit_ref: dict,
                         fit: dict, dev_ids_path: Path,
                         dev_ids_sha: str) -> tuple[np.ndarray, dict]:
    projection_entry = entry.get("projection", {})
    projection, projection_ref = _read_json(projection_entry.get("receipt", {}), parent,
                                             f"{size} UMAP public projection receipt")
    if (projection.get("projection_only") is not True
            or projection.get("status") != "complete"
            or projection.get("method") != method
            or int(projection.get("training_size", -1)) != size
            or int(projection.get("dimension", -1)) != dimension
            or projection.get("role_manifest_id") != manifest.get("manifest_id")
            or projection.get("role_manifest_sha256") != manifest_sha
            or _resolve(projection.get("fit_receipt_path", ""), parent) != Path(fit_ref["path"])
            or projection.get("fit_receipt_sha256") != fit_ref["sha256"]):
        raise ValueError("UMAP projection receipt is not tied to this fit and manifest")
    qual = projection.get("insertion_batch_permutation_qualification", {})
    if qual.get("passed") is not True:
        raise ValueError("UMAP projection insertion qualification did not pass")
    # Projection output has no independent ID sidecar in some accepted receipts.
    # Its role identity is inherited from the exact fit spec; verify it against
    # the manifest and the projection role declaration before loading coords.
    fit_dev_ids_path, fit_dev_ids_sha = _fit_role_identity(fit, "dev_queries", method)
    if (not fit_dev_ids_path
            or _resolve(fit_dev_ids_path, Path(fit_ref["path"]).parent) != dev_ids_path
            or fit_dev_ids_sha != dev_ids_sha):
        raise ValueError("UMAP fit does not bind the registered dev query IDs")
    role_identity = projection.get("role_identity", {}).get("dev_queries", {})
    if role_identity:
        ipath = _resolve(role_identity.get("ids_path", ""), parent)
        idsha = role_identity.get("ordered_ids_sha256") or role_identity.get("ids_sha256")
        if ipath != dev_ids_path or idsha != dev_ids_sha:
            raise ValueError("UMAP projection development IDs differ from manifest order")
    record = projection.get("projection_roles", {}).get("dev_queries")
    if not isinstance(record, dict):
        raise ValueError("UMAP projection receipt lacks dev_queries coordinates")
    coords, coord_binding = _checked_coordinates(record, parent, 4096, dimension,
                                                 f"{size}/dev_queries")
    admission, admission_ref = _read_json(projection_entry.get("admission", {}), parent,
                                           f"{size} UMAP projection admission")
    if (admission.get("schema") != "benchmark-manager-public-projection-admission-v1"
            or admission.get("status") != "admitted" or admission.get("failures")
            or admission.get("test_values_read") is not False):
        raise ValueError("UMAP projection lacks accepted public-projection admission")
    cell_matches = [c for c in admission.get("cells", [])
                    if c.get("dataset") == manifest.get("dataset_id")
                    and c.get("method") == method and int(c.get("training_size", -1)) == size
                    and c.get("fit_review") == fit_review_ref]
    if not cell_matches:
        raise ValueError("projection admission does not include this method/size/dataset cell")
    if len(cell_matches) != 1:
        raise ValueError("projection admission has ambiguous matching cells")
    cell = cell_matches[0]
    dev_projection_record = projection.get("projection_roles", {}).get("dev_queries", {})
    projection_search = dev_projection_record.get("projection", {})
    search_ref = {"path": projection_search.get("search_receipt_path"),
                  "sha256": projection_search.get("search_receipt_sha256")}
    if cell.get("source_search") != search_ref:
        raise ValueError("projection admission does not bind this exact dev source-search receipt")
    job_spec, job_spec_ref = _read_json(cell.get("job", {}), parent,
                                        f"{size} UMAP normalized projection job spec")
    if (len(job_spec.get("argv", [])) != 3
            or Path(job_spec["argv"][1]).name != "projection_only.py"
            or job_spec.get("gpu") is not False or job_spec.get("is_fit") is not False
            or job_spec.get("expected_outputs") != [projection_ref["path"]]):
        raise ValueError("projection job spec does not describe this public projection output")
    config, config_ref = _read_json(cell.get("config", {}), parent,
                                    f"{size} UMAP public projection config")
    if (config.get("fit_receipt_sha256") != fit_ref["sha256"]
            or _resolve(config.get("fit_receipt_path", ""), Path(cell["config"]["path"]).parent)
            != Path(fit_ref["path"])):
        raise ValueError("projection config does not bind the accepted fit")
    if config.get("fit_review") != fit_review_ref:
        raise ValueError("projection config does not bind the accepted fit review")
    if (config.get("role_manifest", {}).get("path") is None
            or _resolve(config["role_manifest"]["path"], Path(cell["config"]["path"]).parent)
            != Path(manifest_ref["path"])
            or config["role_manifest"].get("sha256") != manifest_sha):
        raise ValueError("projection config does not bind the audited role manifest")
    config_search = config.get("source_search_receipt", {})
    if config_search != search_ref:
        raise ValueError("projection config does not bind the receipt's exact source search")
    if config.get("role_audit") != audit_ref:
        raise ValueError("projection config does not bind the accepted role audit")
    # A successful scheduler receipt ties the accepted public projection job to
    # this exact output receipt. It is metadata only; no extra projection runs.
    job_binding = projection_entry.get("scheduler_receipt")
    if job_binding:
        job, job_ref = _read_json(job_binding, parent, f"{size} projection job receipt")
        expected = job.get("expected_outputs", [])
        normalized_spec_path = Path(job_ref["path"]).parent / "spec.json"
        if not normalized_spec_path.is_file():
            raise ValueError("scheduler receipt does not bind its normalized spec file")
        normalized_spec = json.loads(normalized_spec_path.read_text())
        if normalized_spec != job_spec:
            raise ValueError("executed normalized projection spec differs from admitted spec")
        normalized_sha = hashlib.sha256(json.dumps(normalized_spec, sort_keys=True).encode()).hexdigest()
        if normalized_sha != job.get("spec_sha256"):
            raise ValueError("scheduler normalized spec digest differs from admission")
        if (job.get("status") != "complete" or job.get("returncode") != 0
                or job.get("id") != job_spec.get("id")
                or projection_ref["path"] not in expected
                or len(job_spec.get("argv", [])) != 3):
            raise ValueError("UMAP projection execution does not bind this completed receipt")
        before = _snapshot_files(job.get("source_snapshot_before"), parent)
        after = _snapshot_files(job.get("source_snapshot_after"), parent)
        for relative, digest in (("experiments/benchmark_20261019/projection_only.py", None),
                                 ("experiments/benchmark_20261019/run.py", None),
                                 ("experiments/benchmark_20261019/methods.py", None),
                                 ("experiments/hierarchy/umap_frozen_transform.py", None)):
            if relative not in before or relative not in after or before[relative] != after[relative]:
                raise ValueError(f"projection execution source snapshot is incomplete or changed: {relative}")
        frozen_sha = dev_projection_record.get("projection", {}).get("frozen_insert_source_sha256")
        if before.get("experiments/hierarchy/umap_frozen_transform.py") != frozen_sha:
            raise ValueError("projection receipt frozen-transform source differs from executed snapshot")
        coord_binding["projection_job_receipt"] = job_ref
        coord_binding["projection_job_spec"] = job_spec_ref
        coord_binding["projection_config"] = config_ref
    else:
        raise ValueError("UMAP growth requires a bound successful public projection job receipt")
    coord_binding["projection_receipt"] = projection_ref
    coord_binding["projection_admission"] = admission_ref
    return coords, coord_binding


def _snapshot_files(snapshot_value: dict | None, parent: Path) -> dict:
    if not isinstance(snapshot_value, dict) or not isinstance(snapshot_value.get("path"), str):
        raise ValueError("scheduler receipt lacks a bound source snapshot")
    identity = snapshot_value.get("identity_sha256") or snapshot_value.get("sha256")
    path = _resolve(snapshot_value["path"], parent)
    snapshot, _ = _read_json({"path": str(path), "sha256": sha256(path)}, parent,
                             "projection execution source snapshot")
    if snapshot.get("identity_sha256") != identity:
        raise ValueError("projection source snapshot identity digest mismatch")
    if snapshot.get("schema") != "benchmark-source-snapshot-v1":
        raise ValueError("unsupported projection execution source snapshot schema")
    files = snapshot.get("files", {})
    calculated = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if calculated != identity:
        raise ValueError("projection source snapshot identity does not match its file map")
    return files


def build_growth_stability(spec_path: str | Path, output_path: str | Path) -> dict:
    """Validate accepted public 2M/4M artifacts and emit registered diagnostics."""
    spec_path, output_path = Path(spec_path).resolve(), Path(output_path).resolve()
    if output_path.exists():
        raise FileExistsError(output_path)
    spec = json.loads(spec_path.read_text())
    if spec.get("schema") != "benchmark-growth-stability-input-v1":
        raise ValueError("unsupported growth/stability input spec")
    allowed_spec_keys = {"schema", "dataset_id", "method", "dimension", "registration",
                         "matrix_freeze", "role_manifest", "role_audit", "fits"}
    if set(spec) != allowed_spec_keys:
        raise ValueError("growth input spec has unregistered keys or query-role overrides")
    registration, registration_ref = _read_json(spec["registration"], spec_path.parent,
                                                "diagnostics registration")
    if registration_ref["sha256"] != DIAGNOSTICS_REGISTRATION_SHA256:
        raise ValueError("growth adapter requires the exact frozen diagnostics-v1 registration")
    if registration.get("schema") != "benchmark-diagnostics-registration-v1":
        raise ValueError("unsupported frozen diagnostics registration")
    matrix, matrix_ref = _read_json(spec["matrix_freeze"], spec_path.parent,
                                    "frozen evaluation matrix")
    if (matrix_ref["sha256"] != MATRIX_FREEZE_SHA256
            or matrix.get("schema") != "benchmark-frozen-evaluation-recipes-v1"
            or matrix.get("status") != "frozen"
            or matrix.get("test_outcomes_accessed_before_freeze") is not False):
        raise ValueError("growth requires the exact frozen evaluation matrix")
    method = spec.get("method")
    if method not in REGISTERED_METHODS:
        raise ValueError("growth method is outside the registered comparison family")
    dimension = int(spec.get("dimension", -1))
    if dimension != 2:
        raise ValueError("growth method/dimension mismatch")
    growth_spec = registration["growth_stability"]
    if (growth_spec.get("training_sizes") != [2_000_000, 4_000_000]
            or growth_spec.get("panels") != ["all 4096 dev_queries", "first 4096 train_512k stable IDs"]
            or growth_spec.get("distance_spearman") != {
                "pairs": 100_000, "seed": 20261019,
                "selection": "seeded random distinct row index pairs; identical pairs in compared maps",
                "source_metric": "Euclidean distance in each map"}):
        raise ValueError("growth registration differs from the frozen 2M-to-4M specification")
    manifest, manifest_ref = _read_json(spec["role_manifest"], spec_path.parent, "role manifest")
    if manifest.get("identity_status") != "verified" or manifest.get("dataset_id") != spec.get("dataset_id"):
        raise ValueError("growth requires the requested verified role manifest")
    role_audit, audit_ref = _read_json(spec["role_audit"], spec_path.parent, "role audit")
    if role_audit.get("status") != "passed" or role_audit.get("failures"):
        raise ValueError("role audit is not passing")
    if (role_audit.get("manifest_sha256") != manifest_ref["sha256"]
            or role_audit.get("manifest_id") != manifest.get("manifest_id")):
        raise ValueError("role audit does not bind this exact manifest")
    registration_ref.update({"path": registration_ref["path"], "sha256": registration_ref["sha256"]})
    matrix_cells = {(c.get("dataset"), c.get("method"), int(c.get("training_size", -1)))
                    for c in matrix.get("cells", [])}
    for size in (2_000_000, 4_000_000):
        if (spec.get("dataset_id"), method, size) not in matrix_cells:
            raise ValueError(f"dataset/method/size is absent from the frozen matrix: {size}")
    if set(spec.get("fits", {})) != {"2000000", "4000000"}:
        raise ValueError("growth input must bind exactly the 2M and 4M fits")

    dev_path, dev_sha = _role_paths(manifest, manifest_ref_path := Path(manifest_ref["path"]), "dev_queries")
    fitted_path, fitted_sha = _role_paths(manifest, manifest_ref_path, "train_512k")
    dev_ids = _read_ids(dev_path, dev_sha, "dev_queries")
    fitted_ids = _read_ids(fitted_path, fitted_sha, "train_512k")
    if (len(dev_ids) != 4096 or len(fitted_ids) != 524_288
            or int(manifest.get("role_sizes", {}).get("dev_queries", -1)) != 4096
            or int(manifest.get("role_sizes", {}).get("train_512k", -1)) != 524_288):
        raise ValueError("registered growth query panels need 4096 stable IDs")
    panels = {"dev_queries": {"ids": np.asarray(dev_ids), "ids_binding": {"path": str(dev_path), "sha256": dev_sha}},
              "fitted_train_prefix4096": {"ids": np.asarray(fitted_ids[:4096]),
                                          "ids_binding": {"path": str(fitted_path), "sha256": fitted_sha,
                                                          "prefix_rows": 4096}}}
    checked_fit_refs = {}
    for label, size in (("2000000", 2_000_000), ("4000000", 4_000_000)):
        entry = spec["fits"][label]
        fit, fit_review, refs = _accepted_fit(entry.get("fit_receipt", {}), entry.get("fit_review", {}),
                                              spec_path.parent, manifest, manifest_ref["sha256"],
                                              size, method, dimension, audit_ref)
        checked_fit_refs[label] = refs
        train_role = f"train_{'2m' if size == 2_000_000 else '4m'}"
        if int(manifest.get("role_sizes", {}).get(train_role, -1)) != size:
            raise ValueError(f"manifest lacks exact fitted role {train_role}")
        train_manifest_ids_path, train_manifest_ids_sha = _role_paths(manifest, manifest_ref_path, train_role)
        fit_train_ids_path, fit_train_ids_sha = _fit_role_identity(fit, "train", method)
        if not fit_train_ids_path:
            raise ValueError(f"{size} fit receipt lacks ordered training stable-ID identity")
        fit_train_ids_path = _resolve(fit_train_ids_path, Path(refs["fit_receipt"]["path"]).parent)
        if fit_train_ids_path != train_manifest_ids_path or fit_train_ids_sha != train_manifest_ids_sha:
            raise ValueError(f"{size} fit training role IDs differ from manifest")
        fit_train_ids = _read_ids(fit_train_ids_path, train_manifest_ids_sha, train_role,
                                  require_unique=False)
        if len(fit_train_ids) != size or not np.array_equal(fit_train_ids[:4096], panels["fitted_train_prefix4096"]["ids"]):
            raise ValueError(f"{size} training fit does not contain the exact first train_512k IDs")
        train_coord_record = _coordinate_record(fit, "train", method)
        train_coords, train_coord_binding = _checked_coordinates(train_coord_record,
                                                                 Path(refs["fit_receipt"]["path"]).parent,
                                                                 size, dimension, f"{size}/train")
        _review_coordinate(fit_review, "train", train_coord_binding)
        train_prefix = np.asarray(train_coords[:4096], dtype=np.float64)
        if method in {"U2-d", "U2-n60", "U3-d"}:
            dev_coords, dev_coord_binding = _umap_dev_projection(
                entry, spec_path.parent, refs["fit_receipt"], manifest,
                manifest_ref, manifest_ref["sha256"], size, method, dimension, refs["fit_review"],
                audit_ref, fit, dev_path, dev_sha)
        else:
            dev_record = fit.get("inference_roles", {}).get("dev_queries", {})
            fit_dev_ids_path = _resolve(dev_record.get("ids_path", ""), Path(refs["fit_receipt"]["path"]).parent)
            fit_dev_ids_sha = dev_record.get("ids_sha256") or dev_record.get("ordered_ids_sha256")
            if fit_dev_ids_path != dev_path or fit_dev_ids_sha != dev_sha:
                raise ValueError(f"{size} fit dev IDs differ from manifest")
            dev_coords, dev_coord_binding = _checked_coordinates(
                _coordinate_record(fit, "dev_queries", method),
                Path(refs["fit_receipt"]["path"]).parent, 4096, dimension,
                f"{size}/dev_queries")
            _review_coordinate(fit_review, "dev_queries", dev_coord_binding)
        panels["fitted_train_prefix4096"][label] = train_prefix
        panels["fitted_train_prefix4096"].setdefault("coordinate_bindings", {})[label] = train_coord_binding
        panels["dev_queries"][label] = np.asarray(dev_coords, dtype=np.float64)
        panels["dev_queries"].setdefault("coordinate_bindings", {})[label] = dev_coord_binding

    results = {}
    report_path = Path(__file__).with_name("report.py").resolve()
    report_sha = sha256(report_path)
    if report_sha != REPORT_SOURCE_SHA256:
        raise ValueError("frozen report arithmetic source changed")
    input_bindings = {"registration": registration_ref, "matrix_freeze": matrix_ref,
                      "role_manifest": manifest_ref, "role_audit": audit_ref,
                      "fits": checked_fit_refs,
                      "diagnostic_code": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__)},
                      "report_source": {"path": str(report_path), "sha256": report_sha}}
    for panel_name, panel in panels.items():
        result = growth_stability_diagnostics(
            panel["2000000"], panel["ids"], panel["4000000"], panel["ids"],
            pair_count=100_000, seed=20261019)
        bound = bind_registered_diagnostics(
            result, registration_ref["path"], diagnostic="growth_stability",
            panel=("all 4096 dev_queries" if panel_name == "dev_queries"
                   else "first 4096 train_512k stable IDs"),
            artifact_sha256={"role_manifest": manifest_ref["sha256"],
                             "role_audit": audit_ref["sha256"]})
        bound["panel"] = panel_name
        bound["query_ids_artifact"] = panel["ids_binding"]
        bound["coordinate_artifacts"] = panel["coordinate_bindings"]
        results[panel_name] = bound
    output = {"schema": "benchmark-growth-stability-adapter-result-v2",
              "status": "complete", "dataset_id": manifest["dataset_id"],
              "method": method, "dimension": dimension,
              "training_sizes": [2_000_000, 4_000_000],
              "input_bindings": input_bindings, "panels": results,
              "sealed_test_values_read": False}
    output["result_sha256"] = hashlib.sha256(json.dumps(
        output, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = build_growth_stability(args.spec, args.out)
    print(json.dumps({"status": result["status"], "result_sha256": result["result_sha256"]}))


if __name__ == "__main__":
    main()
