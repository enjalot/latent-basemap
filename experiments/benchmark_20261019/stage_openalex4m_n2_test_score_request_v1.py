"""Stage OpenAlex 4M N2 sealed score inputs and gate request.

This builder creates request/draft metadata only. It never executes a score.
The root gate publisher revalidates all consumed files and exact role order.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .truth import array_sha256

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
DATASET = "openalex-denseon"
TRAINING_ROWS = 4_000_000
PANELS = (
    ("ref_train_4m", "ref-train-4m", ("train_4m",), TRAINING_ROWS),
    ("ref_heldout_1000000", "ref-heldout", ("ref_heldout",), 0),
    ("train_union_proj_3x_4m", "3x-train-4m", ("train_4m", "proj_8m"), TRAINING_ROWS),
)
METHODS = ("N2",)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def binding(path: Path) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha(path)}


def write_new(path: Path, data: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def role_file(manifest_path: Path, manifest: dict, section: str, role: str) -> Path:
    path = Path(manifest[section][role])
    return (path if path.is_absolute() else manifest_path.parent / path).resolve()


def replace_one(argv: list[str], flag: str, value: str) -> None:
    name = "--" + flag
    found = [i for i, item in enumerate(argv) if item == name]
    if len(found) != 1:
        raise ValueError(f"expected one {name}, found {len(found)}")
    argv[found[0] + 1] = value


def remove_repeated(argv: list[str], flag: str) -> None:
    name = "--" + flag
    while name in argv:
        i = argv.index(name)
        del argv[i:i + 2]


def source_input_path(method: str, panel: str) -> tuple[Path, Path]:
    base = ROOT / "datasets/openalex-denseon/scoring-inputs-rowwise-v3/4m/N2/references"
    panel_dir = {"ref_train_4m": "ref_train_4m", "ref_heldout_1000000": "ref_heldout_1000000",
                 "train_union_proj_3x_4m": "train_union_proj_3x_4m"}[panel]
    directory = base / panel_dir
    return directory / "reference.coordinates.f32.npy", directory / "reference.ids.i64.npy"


def derive_reference_inputs(manifest_path: Path, fit_receipt_path: Path) -> Path:
    """Materialize exact FP32 reference panels and int64 stable IDs, write-once."""
    out = ROOT / "datasets/openalex-denseon/scoring-inputs-rowwise-v3/4m/N2"
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads(manifest_path.read_text())
    fit = json.loads(fit_receipt_path.read_text())
    if manifest.get("dataset_id") != DATASET or manifest.get("manifest_id") != fit.get("role_manifest_id"):
        raise ValueError("4M fit and audited manifest identity differ")
    role_coords = {
        "train_4m": fit["inference_roles"]["train"]["coordinates"],
        "ref_heldout": fit["inference_roles"]["ref_heldout"]["coordinates"],
        "proj_8m": fit["inference_roles"]["projection"]["coordinates"],
    }
    panel_roles = {
        "ref_train_4m": ("train_4m",),
        "ref_heldout_1000000": ("ref_heldout",),
        "train_union_proj_3x_4m": ("train_4m", "proj_8m"),
    }
    panel_records = {}
    for panel, roles in panel_roles.items():
        panel_dir = out / "references" / panel
        panel_dir.mkdir(parents=True, exist_ok=False)
        coord_parts, id_parts, role_records = [], [], []
        for role in roles:
            record = role_coords[role]
            coord_path = Path(record["path"]).resolve()
            if sha(coord_path) != record["sha256"]:
                raise ValueError(f"fit coordinate hash changed for {role}")
            coordinates = np.load(coord_path, mmap_mode="r", allow_pickle=False)
            ids_path = role_file(manifest_path, manifest, "role_id_arrays", role)
            selector_path = role_file(manifest_path, manifest, "role_arrays", role)
            ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
            selectors = np.load(selector_path, mmap_mode="r", allow_pickle=False)
            count = int(manifest["role_sizes"][role])
            if (coordinates.shape != (count, 2) or coordinates.dtype != np.float32
                    or not np.isfinite(coordinates).all() or len(ids) != count or len(selectors) != count
                    or sha(ids_path) != manifest["role_id_sha256"][role]
                    or sha(selector_path) != manifest["role_array_sha256"][role]):
                raise ValueError(f"role/coordinate binding mismatch for {role}")
            coord_parts.append(np.asarray(coordinates))
            id_parts.append(np.asarray(ids, dtype=np.int64))
            role_records.append({"role": role, "coordinates": binding(coord_path),
                                 "selector": binding(selector_path), "source_ids": binding(ids_path)})
        coords = np.concatenate(coord_parts, axis=0)
        ids64 = np.concatenate(id_parts)
        if len(np.unique(ids64)) != len(ids64):
            raise ValueError(f"duplicate IDs in registered {panel} population")
        coord_out = panel_dir / "reference.coordinates.f32.npy"
        ids_out = panel_dir / "reference.ids.i64.npy"
        np.save(coord_out, coords, allow_pickle=False)
        np.save(ids_out, ids64, allow_pickle=False)
        panel_records[panel] = {"roles": list(roles), "role_inputs": role_records,
            "coordinates": binding(coord_out), "ids": binding(ids_out),
            "ordered_id_hash_int64": array_sha256(ids64)}
    derivation = {"schema": "openalex-4m-N2-test-reference-input-derivation-v1",
        "manifest": binding(manifest_path), "fit_receipt": binding(fit_receipt_path),
        "panels": panel_records, "test_query_values_opened": False}
    receipt = out / "input-derivation-receipt.json"
    write_new(receipt, derivation)
    return receipt


def sealed_template(method: str) -> tuple[dict, Path]:
    request_path = ROOT / "jobs/drafts/openalex-rowwise512k-N2-test-score-gate-request-draft-v3.json"
    request = json.loads(request_path.read_text())
    return request, request_path.parent / (request["spec_drafts"][0] + ".json")


def inference_paths(method: str) -> tuple[Path, Path, Path | None, Path | None]:
    receipt = ROOT / "test-operations/openalex-rowwise-4m-N2-v1/complete.json"
    job_receipt = ROOT / "jobs/openalex-rowwise4m-N2-test-inference-v1/receipt.json"
    return receipt, job_receipt, None, None


def fit_review(method: str) -> Path:
    return ROOT / "reports/openalex-rowwise4m-N2-manager-fit-review-v1.json"


def build(method: str, manifest_path: Path, audit_path: Path, truth_path: Path,
          code: list[dict]) -> dict:
    manifest = json.loads(manifest_path.read_text())
    inference_path, inference_job_path, projection_path, search_path = inference_paths(method)
    inference = json.loads(inference_path.read_text())
    if inference["status"] != "complete" or inference["method"] != method or inference["training_rows"] != TRAINING_ROWS:
        raise ValueError(f"inference receipt not ready for {method}")
    fit_review_path = fit_review(method)
    base_request, template_path = sealed_template(method)
    template = json.loads(template_path.read_text())
    argv_template = template["argv"]
    config_template = json.loads(argv_template[argv_template.index("--config") + 1])
    if not fit_review_path.is_file():
        raise FileNotFoundError(f"fit artifact missing for {method}")
    fit_review_data = json.loads(fit_review_path.read_text())
    fit_receipt_path = Path(fit_review_data["fit_receipt"]["path"]).resolve()
    if not fit_receipt_path.is_file():
        raise FileNotFoundError(f"review-bound fit receipt missing for {method}: {fit_receipt_path}")
    fit_receipt = binding(fit_receipt_path)
    fit_review_binding = binding(fit_review_path)
    projection = binding(projection_path) if projection_path else None
    inference_binding = binding(inference_path)
    inference_job = binding(inference_job_path)
    search = binding(search_path) if search_path else None
    test_ids = Path(inference["test_ids_path"]).resolve()
    test_selector = Path(inference["test_selector_path"]).resolve()
    query_coordinate = Path(inference.get("coordinates", {}).get("path") or
                            inference["inference_roles"]["test_queries"]["coordinates"]["path"]).resolve()
    query_ids = np.asarray(np.load(test_ids, allow_pickle=False), dtype=np.int64)
    query_identity = array_sha256(query_ids)
    test_id_binding = binding(test_ids)
    selector_binding = binding(test_selector)
    query_binding = binding(query_coordinate)
    source_verification = Path(manifest.get("source", {}).get("vector_receipt_path") or
                                manifest["source_store_identity"]["verification_receipt_path"]).resolve()
    source_verification_binding = binding(source_verification)
    truth_receipt = json.loads(truth_path.read_text())
    pairs = {p["reference_role"]: p for p in truth_receipt["pairs"]}
    if set(pairs) != {item[1] for item in PANELS}:
        raise ValueError(f"truth panels mismatch for {method}")
    role_ids = {r: binding(role_file(manifest_path, manifest, "role_id_arrays", r))
                for r in set(role for _, _, roles, _ in PANELS for role in roles) | {"test_queries"}}
    role_selectors = {r: binding(role_file(manifest_path, manifest, "role_arrays", r))
                      for r in role_ids}
    contexts, draft_records = [], []
    base_id = f"openalex-rowwise4m-{method}"
    for panel, truth_panel, roles, panel_training_size in PANELS:
        pair = pairs[truth_panel]
        truth_dir = Path(pair["truth_dir"]).resolve()
        ref_coord, ref_ids = source_input_path(method, panel)
        ref_coord, ref_ids = ref_coord.resolve(), ref_ids.resolve()
        ref_coord_binding, ref_id_binding = binding(ref_coord), binding(ref_ids)
        ref_ids_i64 = np.asarray(np.load(ref_ids, allow_pickle=False), dtype=np.int64)
        reference_identity = array_sha256(ref_ids_i64)
        panel_artifacts = {
            "coordinate_receipt": inference_binding,
            "query_coordinates": query_binding,
            "query_ids": test_id_binding,
            "reference_coordinates": ref_coord_binding,
            "reference_ids": ref_id_binding,
            "source_ids_test_queries": role_ids["test_queries"],
            "source_selector_test_queries": role_selectors["test_queries"],
            "source_verification_receipt": source_verification_binding,
        }
        for role in roles:
            panel_artifacts[f"source_ids_{role}"] = role_ids[role]
            panel_artifacts[f"source_selector_{role}"] = role_selectors[role]
        for key, filename in (("truth_manifest", "truth.json"), ("truth_offsets", "offsets.i64.npy"),
                              ("truth_ids", "ids.i64.npy"), ("truth_weights", "weights.f64.npy"),
                              ("truth_eligible_counts", "eligible-counts.i64.npy"),
                              ("truth_source_cutoff", "source-cutoff.f32.npy")):
            panel_artifacts[key] = binding(truth_dir / filename)
        context = {"method": method, "reference_panel": panel, "training_size": panel_training_size}
        grant_id = f"openalex4m-{method}-test-{panel}"
        contexts.append({"artifacts": panel_artifacts, "code": copy.deepcopy(code),
                         "context": context, "dataset": DATASET, "grant_id": grant_id,
                         "purpose": "score"})

        argv = copy.deepcopy(argv_template)
        config = json.loads(argv[argv.index("--config") + 1])
        config.update({"coordinate_sha256": {"query": query_binding["sha256"],
                    "reference": ref_coord_binding["sha256"]}, "dataset_id": DATASET,
                    "method": method, "training_rows": TRAINING_ROWS,
                    "query_role": "test_queries", "reference_panel": panel,
                    "role_manifest_id": manifest["manifest_id"],
                    "fit_receipt": str(fit_receipt_path),
                    "fit_receipt_sha256": fit_receipt["sha256"],
                    "fit_complete_receipt": str(fit_receipt_path),
                    "fit_complete_receipt_sha256": fit_receipt["sha256"],
                    "fit_review_receipt": str(fit_review_path.resolve()),
                    "fit_review_sha256": fit_review_binding["sha256"],
                    "truth_pair_receipt": str(truth_path.resolve()),
                    "truth_pair_receipt_sha256": sha(truth_path.resolve()),
                    "truth_receipt_sha256": sha(truth_path.resolve()),
                    "truth_metadata_sha256": panel_artifacts["truth_manifest"]["sha256"]})
        if projection:
            config.update({"projection_receipt": str(projection_path.resolve()),
                           "projection_receipt_sha256": projection["sha256"]})
        config["dimension"] = int(inference.get("dimension", 2 if method in {"N2", "U2-d", "U2-n60"} else 3))
        replace_one(argv, "query-map", str(query_coordinate))
        replace_one(argv, "reference-map", str(ref_coord))
        replace_one(argv, "query-ids", str(test_ids))
        replace_one(argv, "reference-ids", str(ref_ids))
        replace_one(argv, "truth-dir", str(truth_dir))
        out = ROOT / "scores-test-v2" / DATASET / "4m" / method / "test-request-v1" / panel
        if out.exists():
            raise FileExistsError(out)
        replace_one(argv, "out", str(out))
        replace_one(argv, "query-identity", query_identity)
        replace_one(argv, "reference-identity", reference_identity)
        replace_one(argv, "code-id", f"openalex-rowwise4m-{method}-test-v1")
        replace_one(argv, "config", json.dumps(config, sort_keys=True, separators=(",", ":")))
        replace_one(argv, "role-manifest", str(manifest_path.resolve()))
        replace_one(argv, "coordinate-receipt", str(inference_path.resolve()))
        replace_one(argv, "test-gate-grant", grant_id)
        replace_one(argv, "test-gate-path", "PENDING_ROOT_GATE")
        replace_one(argv, "test-gate-sha256", "PENDING_ROOT_GATE_SHA")
        replace_one(argv, "query-source-role", "test_queries")
        remove_repeated(argv, "reference-source-role")
        ins = argv.index("--source-metric")
        argv[ins:ins] = sum((["--reference-source-role", role] for role in roles), [])
        replace_one(argv, "source-metric", "cosine")
        draft_id = f"{base_id}-test-{panel}-draft-v1"
        draft_path = ROOT / "jobs/drafts" / f"{draft_id}.json"
        seconds = 2700 if panel == "train_union_proj_3x_4m" else 1800
        draft = {"id": draft_id, "argv": argv,
                 "scheduler_template": {"threads": 1, "memory_gib": 2, "disk_gib": 0.25,
                    "seconds": seconds, "gpu": False, "expected_output": str(out / "summary.json")},
                 "status": "draft-awaiting-root-gate", "dataset": DATASET, "method": method,
                 "context": context}
        draft_records.append((draft_path, draft))

    request_path = ROOT / "jobs/drafts" / f"{base_id}-test-score-request-v1.json"
    request = copy.deepcopy(base_request)
    request.update({"dataset": DATASET, "method": method,
        "training_rows": TRAINING_ROWS, "status": "draft-awaiting-root-review",
        "execution_authorized": False, "request_version": 1,
        "role_manifest": binding(manifest_path), "role_audit": binding(audit_path),
        "fit_receipt": fit_receipt, "fit_review": fit_review_binding,
        "inference_receipt": inference_binding, "inference_job": inference_job,
        "truth_receipt": binding(truth_path), "test_query_selector": selector_binding,
        "test_query_ids": test_id_binding, "contexts": contexts,
        "spec_drafts": [p.stem for p, _ in draft_records],
        "root_action_requested": "Review the exact saved test coordinates, truth panels, ordered source roles, fit/inference receipts and scorer inputs; publish three score grants only if all bindings pass.",
        "selection_policy": f"All three frozen test reference panels for the already accepted {method} recipe; no test outcome influenced method selection."})
    if projection:
        request["projection_receipt"] = projection
    if search:
        request["source_search_receipt"] = search
    # Publish all draft files only after all paths and shapes have been checked.
    for path, draft in draft_records:
        write_new(path, draft)
    write_new(request_path, request)
    return {"method": method, "request": binding(request_path),
            "drafts": [binding(p) for p, _ in draft_records]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--out-index", type=Path,
                        default=ROOT / "reports/score-reviews/openalex-rowwise4m-N2-test-score-request-index-v1.json")
    args = parser.parse_args()
    manifest = ROOT / "datasets/openalex-denseon/roles-rowwise-v1/manifest.json"
    audit = ROOT / "reports/openalex-rowwise-role-independent-audit-v1.json"
    truth = ROOT / "truth-test-v3/openalex-denseon-4m-core/openalex-denseon/density_truth_receipt.json"
    base_request = json.loads((ROOT / "jobs/drafts/openalex-rowwise512k-N2-test-score-gate-request-draft-v3.json").read_text())
    module_dir = Path(__file__).resolve().parent
    required = ("metrics.py", "map_rank_tree.py", "source_views.py", "source_store.py", "test_gate.py",
                "truth.py", "truth_roles.py", "schema.py", "map_rank_gpu.py", "truth_gpu.py")
    code = [{"path": str(module_dir / name), "sha256": sha(module_dir / name)} for name in required]
    fit_review_data = json.loads(fit_review("N2").read_text())
    fit_receipt_path = Path(fit_review_data["fit_receipt"]["path"]).resolve()
    derive_reference_inputs(manifest, fit_receipt_path)
    staged = [build(method, manifest, audit, truth, code) for method in args.methods]
    write_new(args.out_index, {"schema": "openalex-rowwise4m-N2-test-score-request-index-v1",
        "status": "draft-awaiting-root-review", "manifest": binding(manifest), "audit": binding(audit),
        "truth": binding(truth), "methods": staged})
    print(json.dumps(binding(args.out_index), indent=2))


if __name__ == "__main__":
    main()
