"""Build inert, manifest-driven truth/scoring templates for the frozen matrix.

The output is a planning artifact, not a scheduler spec. In particular sealed
test templates contain no runnable argv: they remain blocked until an immutable
manager gate binds the exact manifest, recipe, coordinate receipt and consumed
artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
FREEZE = ROOT / "registrations/evaluation-freeze-v1.json"
REPORTING = ROOT / "registrations/reporting-v1.json"
DIAGNOSTICS = ROOT / "registrations/diagnostics-v1.json"
TEMPLATE_V1 = ROOT / "registrations/fresh-manifest-job-templates-v1.json"
TEMPLATE_V1_SHA256 = "f7351c233663810e75d0624f50b0de50b141ff339d7bd4b84785fbb3e4047f63"
TEMPLATE_V2_PATH = ROOT / "registrations/fresh-manifest-job-templates-v2.json"
TEMPLATE_V2_FIRST_SHA_REPORTED = "400c4233…75a88db"
TEMPLATE_V3_PATH = ROOT / "registrations/fresh-manifest-job-templates-v3.json"
PANELS = (
    ("ref-train-512k", "ref-train-512k", ("train_512k",), 524288),
    ("ref-train-2m", "ref_train_2m", ("train_2m",), 2000000),
    ("ref-train-4m", "ref_train_4m", ("train_4m",), 4000000),
    ("ref-heldout", "ref_heldout_1000000", ("ref_heldout",), 0),
    ("3x-train-512k", "train_union_proj_3x", ("train_512k", "proj_1m"), 524288),
    ("3x-train-2m", "train_union_proj_3x_2m", ("train_2m", "proj_4m"), 2000000),
    ("3x-train-4m", "train_union_proj_3x_4m", ("train_4m", "proj_8m"), 4000000),
)
SIZE_ROLES = {524288: "train_512k", 2000000: "train_2m", 4000000: "train_4m"}
PROJECTION_ROLES = {524288: "proj_1m", 2000000: "proj_4m", 4000000: "proj_8m"}
ROLE_COUNTS = {"train_512k": 524288, "train_2m": 2000000, "train_4m": 4000000,
               "dev_queries": 4096, "test_queries": 4096, "ref_heldout": 1000000,
               "proj_1m": 1048576, "proj_4m": 4000000, "proj_8m": 8000000}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(manifest_path: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (manifest_path.parent / path).resolve()


def _load_manifest(dataset: str, path_text: str | None) -> dict[str, Any]:
    if path_text is None:
        return {"dataset_id": dataset, "manifest_path": f"${{ROLE_MANIFESTS[{dataset}]}}",
                "manifest_sha256": None, "manifest_id": None, "identity_status": "unbound_fresh_manifest",
                "schema": "latent-basemap-benchmark-role-manifest-v1",
                "available_training_sizes": [524288, 2000000, 4000000],
                "unavailable_training_sizes": [], "missing_roles": [],
                "role_identity_component_arrays": {
                    role: {"path": f"@ROLE_IDENTITY_COMPONENTS:{role}@", "sha256": None}
                    for role in ("dev_queries", "test_queries")},
                "role_artifacts": {role: {"rows_path": f"@ROLE_ROWS:{role}@", "rows_sha256": None,
                                          "ids_path": f"@ROLE_IDS:{role}@", "ids_sha256": None}
                                   for role in ROLE_COUNTS},
                "fitted_query_identity_components": {
                    "path": "@ROLE_AUDIT.query_identity_groups.fitted_queries.path@",
                    "sha256": "@ROLE_AUDIT.query_identity_groups.fitted_queries.sha256@",
                    "source_role": "train_512k", "prefix_count": 4096,
                    "parent_selector_sha256": "@ROLE_AUDIT.query_identity_groups.fitted_queries.parent_selector_sha256@",
                    "parent_ids_sha256": "@ROLE_AUDIT.query_identity_groups.fitted_queries.parent_ids_sha256@"},
                "cohort_bindings": {"dev_queries": "@FROZEN_RAW_DEV_COHORT_LABELS@",
                                    "test_queries": "@SEALED_TEST_COHORT_LABELS_BOUND_BY_GATE@"}}
    path = Path(path_text).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("dataset_id") != dataset:
        raise ValueError(f"manifest dataset {manifest.get('dataset_id')!r} does not match {dataset!r}")
    partial = manifest.get("schema") == "latent-basemap-benchmark-partial-roles-v1"
    components = manifest.get("role_identity_component_arrays", {})
    component_hashes = manifest.get("role_identity_component_sha256", {})
    for role in ("dev_queries", "test_queries"):
        if role not in components or role not in component_hashes:
            raise ValueError(f"fresh manifest lacks family-component binding for {role}")
        sidecar = _resolve(path, components[role])
        if _sha(sidecar) != component_hashes[role]:
            raise ValueError(f"identity-component sidecar SHA mismatch for {dataset}/{role}")
    all_sizes = [524288, 2000000, 4000000]
    available_sizes = ([int(x) for x in manifest.get("available_benchmark_training_sizes", [])]
                       if partial else all_sizes)
    if not available_sizes or any(size not in (524288, 2000000, 4000000) for size in available_sizes):
        raise ValueError(f"partial manifest has invalid available training sizes for {dataset}")
    base_roles = {"dev_queries", "test_queries", "ref_heldout"}
    frozen_roles = base_roles | {role for size in all_sizes
                                 for role in (SIZE_ROLES[size], PROJECTION_ROLES[size])}
    needed = base_roles | {role for size in available_sizes
                           for role in (SIZE_ROLES[size], PROJECTION_ROLES[size])}
    if partial:
        declared_missing = set(manifest.get("missing_roles", []))
        actually_missing = frozen_roles - set(manifest.get("role_arrays", {}))
        if declared_missing != actually_missing:
            raise ValueError("partial manifest missing_roles does not match its registered role arrays")
        unavailable = {int(x) for x in manifest.get("unavailable_training_sizes", [])}
        if set(all_sizes) - set(available_sizes) != unavailable:
            raise ValueError("partial manifest unavailable training sizes disagree with available sizes")
        for size in available_sizes:
            if PROJECTION_ROLES[size] in declared_missing:
                raise ValueError(f"available training size {size} lacks its registered projection role")
    else:
        unavailable = set()
    if not needed.issubset(manifest.get("role_arrays", {})):
        raise ValueError(f"fresh manifest is missing registered roles: {sorted(needed - set(manifest.get('role_arrays', {})))}")
    role_sizes = manifest.get("role_sizes", {})
    expected_roles = (frozen_roles & set(manifest.get("role_arrays", {}))
                      if partial else needed)
    for role in expected_roles:
        count = ROLE_COUNTS[role]
        if int(role_sizes.get(role, -1)) != count:
            raise ValueError(f"fresh manifest role size differs from registration: {dataset}/{role}")
    role_artifacts = {}
    for role in expected_roles:
        rows_path = _resolve(path, manifest["role_arrays"][role])
        ids_path = _resolve(path, manifest["role_id_arrays"][role])
        rows_sha = manifest.get("role_array_sha256", {}).get(role)
        ids_sha = manifest.get("role_id_sha256", {}).get(role)
        if not rows_sha or not ids_sha or _sha(rows_path) != rows_sha or _sha(ids_path) != ids_sha:
            raise ValueError(f"fresh manifest role selector/ID artifacts fail their SHA binding: {dataset}/{role}")
        role_artifacts[role] = {"rows_path": str(rows_path), "rows_sha256": rows_sha,
                                "ids_path": str(ids_path), "ids_sha256": ids_sha}
    return {"dataset_id": dataset, "manifest_path": str(path), "manifest_sha256": _sha(path),
            "manifest_id": manifest.get("manifest_id"),
            "identity_status": manifest.get("identity_status"),
            "schema": manifest.get("schema"),
            "available_training_sizes": available_sizes,
            "unavailable_training_sizes": sorted(unavailable),
            "missing_roles": sorted(set(manifest.get("missing_roles", []))),
            "role_sizes": {role: int(role_sizes[role]) for role in expected_roles},
            "role_artifacts": role_artifacts,
            "role_identity_component_arrays": {
                role: {"path": str(_resolve(path, components[role])),
                       "sha256": component_hashes[role]} for role in components},
            "fitted_query_identity_components": {
                "path": "@ROLE_AUDIT.query_identity_groups.fitted_queries.path@",
                "sha256": "@ROLE_AUDIT.query_identity_groups.fitted_queries.sha256@",
                "source_role": "train_512k", "prefix_count": 4096,
                "parent_selector_sha256": "@ROLE_AUDIT.query_identity_groups.fitted_queries.parent_selector_sha256@",
                "parent_ids_sha256": "@ROLE_AUDIT.query_identity_groups.fitted_queries.parent_ids_sha256@"},
            "cohort_bindings": manifest.get("cohort_artifacts", {})}


def _reference_count(roles: tuple[str, ...], size: int) -> int:
    if roles == ("ref_heldout",):
        return ROLE_COUNTS["ref_heldout"]
    return sum(ROLE_COUNTS.get(role, size if role.startswith("train_") else 0)
               for role in roles)


def _truth_template(dataset: str, manifest: dict[str, Any], query_role: str,
                    query_prefix: int | None = None,
                    available_sizes=(524288, 2000000, 4000000)) -> dict[str, Any]:
    panels = [panel for panel in PANELS if panel[3] == 0 or panel[3] in available_sizes]
    template = {"dataset": dataset, "manifest": manifest["manifest_path"],
            "manifest_sha256": manifest["manifest_sha256"], "query_role": query_role,
            "query_prefix_rows": query_prefix,
            "panels": [{"label": label, "canonical_panel": canonical, "reference_roles": list(roles),
                        "reference_count": _reference_count(roles, size),
                        "training_context_rows": size}
                        for label, canonical, roles, size in panels],
            "source_truth": {"metric": "manifest.source.metric", "arithmetic": "exact FP32 with TF32 disabled",
                             "k": 15, "fractional_boundary_ties": True,
                             "reference_order": "physical source-row order; stable-ID joins"},
            "output_template": f"${{ARTIFACT_ROOT}}/truth/{manifest['manifest_id'] or '{manifest_id}'}/{dataset}/{query_role}__<panel>/",
            "executable": False, "status": "template_only"}
    if query_role != "test_queries":
        template["argv_template"] = ["python", "-m", "experiments.benchmark_20261019.truth_roles",
                                     "--manifest", manifest["manifest_path"], "--out", "@TRUTH_OUTPUT_ROOT@",
                                     "--query-role", query_role]
        if query_prefix is not None:
            template["argv_template"] += ["--query-prefix-rows", str(query_prefix)]
    else:
        template["argv_template"] = None
    return template


def _score_template(cell: dict[str, Any], manifest: dict[str, Any], panel,
                    query_role: str, *, fitted=False, cohort_axes=()) -> dict[str, Any]:
    label, canonical, roles, context_size = panel
    model_size = int(cell["training_size"])
    method = cell["method"]
    components = list(roles)
    role_artifacts = manifest.get("role_artifacts", {})
    map_ref_roles = ["ref_heldout"] if roles == ("ref_heldout",) else [
        "train_512k" if context_size == 524288 else "train_2m" if context_size == 2000000 else "train_4m"
    ]
    if len(roles) == 2:
        map_ref_roles.append(PROJECTION_ROLES[context_size])
    query_coord_role = "train" if fitted else query_role
    cohort_role = "dev_queries" if query_role == "dev_queries" else query_role
    cohort_binding = manifest.get("cohort_bindings", {}).get(
        cohort_role, f"@FROZEN_RAW_COHORT_LABELS:{cell['dataset']}:{cohort_role}@")
    config = {"dataset_id": cell["dataset"], "method": method,
              "training_rows": model_size, "reference_panel": canonical,
              "query_role": "fitted_train_prefix4096" if fitted else query_role}
    score = {
        "dataset": cell["dataset"], "method": method, "training_rows": model_size,
        "query_role": config["query_role"], "reference_panel": canonical,
        "reference_panel_label": label, "reference_roles": components,
        "reference_count": _reference_count(roles, context_size),
        "map_reference_coordinate_roles": map_ref_roles,
        "query_coordinate_role": query_coord_role,
        "query_identity_component_binding": (manifest.get("fitted_query_identity_components") if fitted else
                                              manifest.get("role_identity_component_arrays", {}).get(query_role)),
        "cohort_label_binding": cohort_binding,
        "family_bootstrap": {"resampling_unit": "full identity component; query-weighted pooled component contributions",
                             "replicates": 2000, "seed": 20261019,
                             "component_path": (manifest.get("fitted_query_identity_components") if fitted else
                                                manifest.get("role_identity_component_arrays", {}).get(query_role))},
        "cohort_axes": list(cohort_axes),
        "score_config": config,
        "argv_template": None if query_role == "test_queries" else [
            "python", "-m", "experiments.benchmark_20261019.metrics",
            "--query-map", "@GATED_QUERY_COORDINATE_ARTIFACT@",
            "--reference-map", "@CONCATENATED_REFERENCE_COORDINATE_ARTIFACT@",
            "--query-ids", "@ALIGNED_QUERY_IDS@", "--reference-ids", "@CONCATENATED_REFERENCE_IDS@",
            "--truth-dir", f"${{ARTIFACT_ROOT}}/truth/{cell['dataset']}/${{MANIFEST_ID}}/"
                            f"{'train_512k__first4096' if fitted else query_role}/{label}/",
            "--out", "@SCORE_OUTPUT_DIR@", "--query-identity", "@QUERY_IDENTITY_SHA256@",
            "--reference-identity", "@REFERENCE_IDENTITY_SHA256@", "--code-id", "@SCORER_CODE_ID@",
            "--config", json.dumps(config, sort_keys=True), "--map-device", "tree",
            "--query-source", "@BOUND_QUERY_SOURCE_VIEW_NPY@",
            "--reference-source", "@BOUND_REFERENCE_SOURCE_VIEW_NPY@",
            "--source-metric", "@MANIFEST_SOURCE_METRIC@"],
        "inputs": {"query_coordinates": "@METHOD_RECEIPT[inference_roles.<role>.coordinates]",
                   "query_ids": role_artifacts.get(query_role, {}).get("ids_path", "@METHOD_RECEIPT[aligned_role_ids_path]"),
                   "query_source_rows": role_artifacts.get(query_role, {}).get("rows_path", "@ROLE_ROWS:<query_role>@"),
                   "reference_coordinates": {"operation": "concatenate role coordinate arrays in reference_roles order",
                                             "roles": map_ref_roles},
                   "reference_ids": {"operation": "concatenate ordered manifest role-ID arrays in reference_roles order",
                                     "roles": list(roles),
                                     "artifacts": [role_artifacts.get(role, {}).get("ids_path", f"@ROLE_IDS:{role}@")
                                                   for role in roles]},
                   "reference_source_rows": [role_artifacts.get(role, {}).get("rows_path", f"@ROLE_ROWS:{role}@")
                                             for role in roles],
                   "truth_dir": f"${{ARTIFACT_ROOT}}/truth/${{MANIFEST_ID}}/{cell['dataset']}/{('train_512k' if fitted else query_role)}__{label}/",
                   "source_vectors": "verified source-store reads by bound role selectors for false-neighbor distance excess"},
        "report": {"absolute_metrics": ["B15", "B250", "B2000", "fraction budgets 0.01%, 0.1%, 1%",
                                         "coverage", "conditional recovery", "rank-category masses",
                                         "tails", "top15 source-distance excess"],
                   "cohort_axes": "reporting-v1 by dataset; raw labels, no post-score merging",
                   "cohort_label_artifact": cohort_binding,
                   "paired_comparisons": "reporting-v1 candidates/controls at same IDs/panel/size/dimension",
                   "family_bootstrap_required": True},
        "executable": False, "status": "template_only"}
    if query_role == "test_queries":
        panel_training_context = 0 if canonical == "ref_heldout_1000000" else model_size
        score["sealed_test"] = {
            "status": "blocked_until_manager_gate",
            "gate_purpose": "score", "dataset": cell["dataset"],
            "context": {"reference_panel": canonical, "training_size": panel_training_context,
                         "method": method},
            "required_gate_artifacts": ["query_coordinates", "reference_coordinates", "query_ids",
                                        "reference_ids", "coordinate_receipt", "truth_manifest",
                                        "truth_offsets", "truth_ids", "truth_weights",
                                        "truth_eligible_counts", "truth_source_cutoff"],
            "requires_gated_inference_receipt": True,
            "requires_matching_truth_gate_receipt": True,
            "no_argv_until_gate_grant": True}
    return score


def build_template_matrix(freeze_path=FREEZE, reporting_path=REPORTING,
                          diagnostics_path=DIAGNOSTICS, manifest_paths=None):
    freeze_path, reporting_path, diagnostics_path = map(Path, (freeze_path, reporting_path, diagnostics_path))
    freeze = json.loads(freeze_path.read_text())
    reporting = json.loads(reporting_path.read_text())
    diagnostics = json.loads(diagnostics_path.read_text())
    manifest_paths = manifest_paths or {}
    cells = freeze.get("cells", [])
    if len(cells) != int(freeze.get("cell_count", -1)):
        raise ValueError("evaluation freeze cell count does not match its registration")
    datasets = sorted({str(cell["dataset"]) for cell in cells})
    frozen_cohorts = freeze.get("cohorts", {}).get("fields", {})
    manifests = {dataset: _load_manifest(dataset, manifest_paths.get(dataset)) for dataset in datasets}
    dev_truth, fitted_truth, test_truth = [], [], []
    unavailable_cells = []
    dev_scores, fitted_scores, test_scores = [], [], []
    density_dev_truth, density_test_truth = [], []
    density_dev_scores, density_test_scores = [], []
    for dataset, manifest in manifests.items():
        available_sizes = manifest.get("available_training_sizes", [524288, 2000000, 4000000])
        dev_truth.append(_truth_template(dataset, manifest, "dev_queries", available_sizes=available_sizes))
        fitted_truth.append(_truth_template(dataset, manifest, "train_512k", query_prefix=4096,
                                            available_sizes=available_sizes))
        for label, canonical, roles, size in PANELS:
            if size and size not in available_sizes:
                continue
            panel = (label, canonical, roles, size)
            gate_size = 0 if canonical == "ref_heldout_1000000" else size
            test_truth.append({"dataset": dataset, "manifest": manifest["manifest_path"],
                               "manifest_sha256": manifest["manifest_sha256"],
                               "query_role": "test_queries", "panel": label,
                               "canonical_panel": canonical, "reference_roles": list(roles),
                               "training_context_rows": gate_size,
                               "output_template": f"${{ARTIFACT_ROOT}}/truth/${{MANIFEST_ID}}/{dataset}/test_queries__{label}/",
                               "status": "blocked_until_manager_gate",
                               "gate_purpose": "truth", "required_gate_context": {
                                   "reference_panel": canonical, "training_size": gate_size},
                               "gate_artifact_bindings_template": "@EXACT_MANAGER_GATE_ARTIFACT_PATH_SHA_MAP@",
                               "executable": False, "argv_template": None, "no_argv_until_gate_grant": True,
                               "source_vectors_must_remain_unopened_until_gate": True})
        for cell in (item for item in cells if item["dataset"] == dataset):
            if int(cell["training_size"]) not in available_sizes:
                unavailable_cells.append({"dataset": dataset, "method": cell["method"],
                                          "training_rows": int(cell["training_size"]),
                                          "status": "unavailable_in_partial_role_manifest",
                                          "missing_roles": manifest.get("missing_roles", []),
                                          "reason": "frozen role population is incomplete; no projection-count substitution"})
                continue
            cell_panels = [panel for panel in PANELS
                           if panel[3] == int(cell["training_size"]) or
                           panel[1] == "ref_heldout_1000000"]
            for panel in cell_panels:
                axes = frozen_cohorts.get(dataset, [])
                dev_scores.append(_score_template(cell, manifest, panel, "dev_queries", cohort_axes=axes))
                fitted_scores.append(_score_template(cell, manifest, panel, "train_512k", fitted=True,
                                                     cohort_axes=axes))
                test_scores.append(_score_template(cell, manifest, panel, "test_queries", cohort_axes=axes))

    density_registration = reporting.get("additional_density_panel", {})
    density_counts = [int(x) for x in density_registration.get("nested_reference_counts", [])]
    density_methods = [cell for cell in cells if int(cell["training_size"]) == 2000000]
    for dataset, manifest in manifests.items():
        if 2000000 not in manifest.get("available_training_sizes", [524288, 2000000, 4000000]):
            continue
        for count in density_counts:
            panel_name = f"proj_4m_prefix_{count}"
            base = {"dataset": dataset, "training_rows": 2000000,
                    "query_role": "dev_queries", "reference_panel": panel_name,
                    "reference_role": "proj_4m", "reference_prefix_rows": count,
                    "reference_count": count, "status": "template_only_requires_prefix_selector_support",
                    "source_truth": "exact FP32; ties fractional; same source metric as manifest"}
            density_dev_truth.append({**base, "executable": False,
                                      "output_template": f"${{ARTIFACT_ROOT}}/truth/${{MANIFEST_ID}}/{dataset}/dev_queries__{panel_name}/"})
            density_test_truth.append({**base, "query_role": "test_queries",
                                       "status": "blocked_until_manager_gate_and_prefix_selector_support",
                                       "executable": False, "argv_template": None,
                                       "gate_purpose": "truth",
                                       "required_gate_context": {"reference_panel": panel_name,
                                                                  "training_size": 2000000},
                                       "output_template": f"${{ARTIFACT_ROOT}}/truth/${{MANIFEST_ID}}/{dataset}/test_queries__{panel_name}/"})
            for cell in (x for x in density_methods if x["dataset"] == dataset):
                panel = (panel_name, panel_name, ("proj_4m",), 2000000)
                for query_role, target in (("dev_queries", density_dev_scores),
                                           ("test_queries", density_test_scores)):
                    item = _score_template(cell, manifest, panel, query_role,
                                           cohort_axes=frozen_cohorts.get(dataset, []))
                    item["reference_count"] = count
                    item["map_reference_coordinate_roles"] = ["proj_4m"]
                    item["inputs"]["reference_coordinates"] = {
                        "operation": "take the registered nested prefix from projected coordinates",
                        "roles": ["proj_4m"], "prefix_rows": count}
                    item["inputs"]["reference_ids"] = {
                        "operation": "take the same registered nested prefix from stable IDs",
                        "roles": ["proj_4m"], "prefix_rows": count}
                    item["status"] = ("blocked_until_manager_gate_and_prefix_selector_support"
                                      if query_role == "test_queries" else
                                      "template_only_requires_prefix_selector_support")
                    if query_role == "test_queries":
                        item["executable"] = False
                        item["argv_template"] = None
                        item["sealed_test"]["status"] = item["status"]
                    target.append(item)

    comparisons = []
    for comparison in reporting.get("comparisons", []):
        sizes = comparison.get("training_rows")
        for dataset in datasets:
            available_sizes = manifests[dataset].get("available_training_sizes", [524288, 2000000, 4000000])
            for size in (sizes or [524288, 2000000, 4000000]):
                if int(size) not in available_sizes:
                    continue
                comparisons.append({"dataset": dataset, "training_rows": int(size),
                                    "candidate": comparison["candidate"], "control": comparison["control"],
                                    "dimensions": comparison["dimensions"],
                                    "panels": [panel[1] for panel in PANELS[:4] if panel[3] in (0, int(size)) or panel[3] == int(size)]
                                              + [panel[1] for panel in PANELS[4:] if panel[3] == int(size)],
                                    "bootstrap": reporting["uncertainty"],
                                    "resampling_groups": "same query-role identity component sidecar for both methods"})

    available_cells = [cell for cell in cells
                       if int(cell["training_size"]) in manifests[cell["dataset"]].get(
                           "available_training_sizes", [524288, 2000000, 4000000])]
    growth_jobs = [{"dataset": ds, "method": method, "dimension": dimension,
                    "sizes": [2000000, 4000000], "panels": diagnostics["growth_stability"]["panels"]}
                   for ds in datasets
                   if {2000000, 4000000}.issubset(set(manifests[ds].get(
                       "available_training_sizes", [524288, 2000000, 4000000])))
                   for method, dimension in (("N2", 2), ("U2-d", 2), ("U2-n60", 2))]
    diagnostics_plan = {
        "fitted_query_scores": {"description": diagnostics["fitted_query_panel"]["interpretation"],
                                 "truth_templates": len(fitted_truth), "score_templates": len(fitted_scores),
                                 "query_selector": "first 4096 ordered train_512k IDs at every fit size",
                                 "self_exclusion": "canonical stable ID",
                                 "panels_by_dataset": {
                                     ds: [p[1] for p in PANELS if p[3] == 0 or p[3] in manifests[ds].get(
                                         "available_training_sizes", [524288, 2000000, 4000000])]
                                     for ds in datasets},
                                 "panels": [p[1] for p in PANELS if p[3] == 0 or
                                            any(p[3] in manifests[ds].get("available_training_sizes", [524288, 2000000, 4000000])
                                                for ds in datasets)]},
        "bounded_geometry": {**diagnostics["bounded_geometry"], "per_cell_jobs": len(available_cells),
                             "query_and_reference_ids": "same frozen 4096 dev_queries IDs",
                             "source_arithmetic": "FP32 registered metric; exact source distance ties ordered by stable ID",
                             "map_arithmetic": "FP64 ordered component squared sum; ties by stable ID"},
        "growth_stability": {**diagnostics["growth_stability"],
                             "jobs": growth_jobs,
                             "unavailable_datasets": [ds for ds in datasets if not {2000000, 4000000}.issubset(
                                 set(manifests[ds].get("available_training_sizes", [524288, 2000000, 4000000]))) ]},
        "coordinate_collapse": {**diagnostics["collapse"],
                                "reference_populations_by_dataset_and_training_size": {
                                    ds: {str(size): [p[1] for p in PANELS
                                                     if p[1] == "ref_heldout_1000000" or p[3] == size]
                                         for size in manifests[ds].get("available_training_sizes",
                                                                       [524288, 2000000, 4000000])}
                                    for ds in datasets},
                                "jobs": [{"dataset": cell["dataset"], "method": cell["method"],
                                          "training_rows": int(cell["training_size"]),
                                          "reference_populations": [p[1] for p in PANELS
                                                                    if p[1] == "ref_heldout_1000000" or
                                                                    p[3] == int(cell["training_size"])],
                                          "coordinates": "saved float32 aligned to stable IDs",
                                          "vector_digest_input": "role-aligned original stored-vector digests"}
                                         for cell in available_cells]},
        "cohorts": {"datasets": {ds: frozen_cohorts.get(ds, []) for ds in datasets},
                    "minimum_queries": freeze.get("cohorts", {}).get("support_min_queries", 30),
                    "policy": "raw source metadata fixed before score; no post-score merge"},
        "uncertainty": reporting.get("uncertainty"),
        "density_curve": {"fixed_training_rows": 2000000, "projection_role": "proj_4m",
                          "reference_prefix_counts": [1000000, 2000000, 4000000],
                          "source_truth": "recompute exactly for each prefix population",
                          "method_cells_per_dataset": "all registered 2M methods",
                          "status": "template_only; outside core 88-cell score matrix"},
    }
    return {
        "schema": "benchmark-fresh-manifest-job-templates-v3",
        "status": "template_only_no_jobs_executed",
        "supersedes": {"path": str(TEMPLATE_V2_PATH), "current_sha256": "b7e67449a78c6f533770d55d90ad19a456a1ee56084c75f4bed2cc3ba1d2a9a6",
                       "first_draft_sha256_reported": TEMPLATE_V2_FIRST_SHA_REPORTED,
                       "reason": "rewritten during preparation; superseded by this write-once v3 publication",
                       "prior_v1_correction": {"path": str(TEMPLATE_V1),
                           "current_sha256": TEMPLATE_V1_SHA256,
                           "first_draft_sha256_reported": "033637fb…eee3836",
                           "note": "v1 path was overwritten during preparation; neither revision is represented as immutable"}},
        "also_corrects": {"path": str(TEMPLATE_V1), "sha256": TEMPLATE_V1_SHA256,
                       "reason": "corrected exact role counts, 3x union sizes, frozen cohort axes, per-cell collapse panels, and partial-role availability",
                       "note": "v3 preserves the v1 overwrite history above and supersedes the current v1 artifact."},
        "frozen_registrations": {"evaluation_freeze": {"path": str(freeze_path.resolve()), "sha256": _sha(freeze_path)},
                                  "reporting": {"path": str(reporting_path.resolve()), "sha256": _sha(reporting_path)},
                                  "diagnostics": {"path": str(diagnostics_path.resolve()), "sha256": _sha(diagnostics_path)}},
        "cell_count": len(cells), "dataset_count": len(datasets), "datasets": manifests,
        "available_cell_count": len(available_cells), "unavailable_cells": unavailable_cells,
        "partial_role_policy": "Frozen cells requiring unavailable registered roles are listed unavailable; no role-size substitutions are generated.",
        "truth_templates": {"dev": dev_truth, "fitted_query_diagnostic": fitted_truth,
                            "test": test_truth},
        "score_templates": {"dev": dev_scores, "fitted_query_diagnostic": fitted_scores,
                            "test": test_scores},
        "comparison_templates": comparisons,
        "density_curve_templates": {"registration": density_registration,
                                     "dev_truth": density_dev_truth,
                                     "test_truth": density_test_truth,
                                     "dev_scores": density_dev_scores,
                                     "test_scores": density_test_scores,
                                     "scope": "fixed 2M model; proj_4m prefixes 1M/2M/4M; selector-aware exact truth and ID-aligned coordinates required"},
        "diagnostics": diagnostics_plan,
        "test_policy": {"execution": "blocked until immutable test_gate.py grant passes",
                        "no_boolean_override": True, "test_vectors_or_scores_opened": False,
                        "gates_bind_exact_manifest_selectors_recipe_panel_and_consumed_artifacts": True},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="append", default=[], metavar="DATASET=PATH",
                        help="optional fresh role manifest path; may be repeated")
    parser.add_argument("--out", required=True)
    parser.add_argument("--freeze", default=str(FREEZE))
    parser.add_argument("--reporting", default=str(REPORTING))
    parser.add_argument("--diagnostics", default=str(DIAGNOSTICS))
    args = parser.parse_args()
    manifests = {}
    for value in args.manifest:
        if "=" not in value:
            parser.error("--manifest must be DATASET=PATH")
        dataset, path = value.split("=", 1)
        if dataset in manifests:
            parser.error(f"duplicate --manifest dataset {dataset}")
        manifests[dataset] = path
    plan = build_template_matrix(args.freeze, args.reporting, args.diagnostics, manifests)
    output = Path(args.out)
    if output.exists():
        parser.error(f"refusing to overwrite existing template artifact: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"out": str(output.resolve()), "cell_count": plan["cell_count"],
                      "dev_scores": len(plan["score_templates"]["dev"]),
                      "fitted_scores": len(plan["score_templates"]["fitted_query_diagnostic"]),
                      "test_scores_blocked": len(plan["score_templates"]["test"])}, sort_keys=True))


if __name__ == "__main__":
    main()
