"""Stage hash-bound score-gate requests for ready OpenAlex 2M methods.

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
TRAINING_ROWS = 2_000_000
PANELS = (
    ("ref_train_2m", "ref-train-2m", ("train_2m",), TRAINING_ROWS),
    ("ref_heldout_1000000", "ref-heldout", ("ref_heldout",), 0),
    ("train_union_proj_3x_2m", "3x-train-2m", ("train_2m", "proj_4m"), TRAINING_ROWS),
)
METHODS = ("N2", "U2-d", "U2-n60", "N3")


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
    if method == "N2":
        base = ROOT / "datasets/openalex-denseon/scoring-inputs-rowwise-v2/2m/N2-v2/references"
        panel_dir = {"ref_train_2m": "ref-train-2m", "ref_heldout_1000000": "ref-heldout-1m",
                     "train_union_proj_3x_2m": "train-union-proj-3x"}[panel]
        directory = base / panel_dir
    elif method == "U2-d":
        base = ROOT / "datasets/openalex-denseon/scoring-inputs-rowwise-v2/2m/U2-d-rowwise-v2/references"
        panel_dir = {"ref_train_2m": "ref-train-2m", "ref_heldout_1000000": "ref-heldout",
                     "train_union_proj_3x_2m": "3x-train-2m"}[panel]
        directory = base / panel_dir
    else:
        version = "U2-n60-v1" if method == "U2-n60" else "N3-v2"
        base = ROOT / f"scores-rowwise-v3/inputs/openalex-denseon/{version}/2m"
        panel_dir = {"ref_train_2m": "ref_train_2m", "ref_heldout_1000000": "ref_heldout_1000000",
                     "train_union_proj_3x_2m": "train_union_proj_3x_2m"}[panel]
        directory = base / panel_dir
    return directory / "reference.coordinates.f32.npy", directory / "reference.ids.npy" if method in {"N2", "U2-d"} else directory / "reference.ids.i64.npy"


def sealed_template(method: str) -> tuple[dict, Path]:
    request_paths = {
        "N2": ROOT / "jobs/drafts/openalex-rowwise512k-N2-test-score-gate-request-draft-v3.json",
        "U2-d": ROOT / "jobs/drafts/openalex-denseon-rowwise512k-U2-d-test-score-request-v2.json",
        "U2-n60": ROOT / "jobs/drafts/openalex-denseon-rowwise512k-U2-n60-test-score-request-v2.json",
        "N3": ROOT / "jobs/drafts/openalex-rowwise512k-N2-test-score-gate-request-draft-v3.json",
    }
    request_path = request_paths[method]
    request = json.loads(request_path.read_text())
    return request, request_path.parent / (request["spec_drafts"][0] + ".json")


def inference_paths(method: str) -> tuple[Path, Path, Path | None, Path | None]:
    if method == "N2":
        receipt = ROOT / "test-operations/openalex-rowwise-2m-N2/complete.json"
    elif method == "N3":
        receipt = ROOT / "test-operations/openalex-rowwise-2m-N3-v1/complete.json"
    else:
        receipt = ROOT / f"test-inference-v2/openalex-rowwise2m-{method}/receipt.json"
    data = json.loads(receipt.read_text())
    job_names = {"N2": "openalex-rowwise2m-N2-test-inference-v1",
                 "N3": "openalex-rowwise2m-N3-test-inference-v1",
                 "U2-d": "openalex-rowwise2m-U2-d-test-inference-v1",
                 "U2-n60": "openalex-rowwise2m-U2-n60-test-inference-v1"}
    job_receipt = ROOT / "jobs" / job_names[method] / "receipt.json"
    projection = Path(data["projection_qualification_receipt_path"]).resolve() if method.startswith("U2") else None
    search = Path(data["source_search_receipt_path"]).resolve() if method.startswith("U2") else None
    return receipt, job_receipt, projection, search


def fit_review(method: str) -> Path:
    rel = {
        "N2": "reports/openalex-rowwise2m-N2-manager-fit-review-v1.json",
        "N3": "reports/openalex-rowwise2m-N3-manager-fit-review-v1.json",
        "U2-d": "reports/openalex2m-ILP64-U2-d-manager-fit-review-v1.json",
        "U2-n60": "reports/openalex2m-ILP64-U2-n60-manager-fit-review-v1.json",
    }[method]
    return ROOT / rel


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
    base_id = f"openalex-rowwise2m-{method}"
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
        grant_id = f"openalex2m-{method}-test-{panel}"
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
        out = ROOT / "scores-test-v2" / DATASET / "2m" / method / "test-request-v1" / panel
        if out.exists():
            raise FileExistsError(out)
        replace_one(argv, "out", str(out))
        replace_one(argv, "query-identity", query_identity)
        replace_one(argv, "reference-identity", reference_identity)
        replace_one(argv, "code-id", f"openalex-rowwise2m-{method}-test-v1")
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
        draft_id = f"{base_id}-test-{panel}-draft-v2"
        draft_path = ROOT / "jobs/drafts" / f"{draft_id}.json"
        draft = {"id": draft_id, "argv": argv,
                 "scheduler_template": {"threads": 1, "memory_gib": 2, "disk_gib": 0.25,
                    "seconds": 1800, "gpu": False, "expected_output": str(out / "summary.json")},
                 "status": "draft-awaiting-root-gate", "dataset": DATASET, "method": method,
                 "context": context}
        draft_records.append((draft_path, draft))

    request_path = ROOT / "jobs/drafts" / f"{base_id}-test-score-request-v2.json"
    request = copy.deepcopy(base_request)
    request.update({"dataset": DATASET, "method": method,
        "training_rows": TRAINING_ROWS, "status": "draft-awaiting-root-review",
        "execution_authorized": False, "request_version": 2,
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
                        default=ROOT / "reports/score-reviews/openalex-rowwise2m-test-score-request-index-v2.json")
    args = parser.parse_args()
    manifest = ROOT / "datasets/openalex-denseon/roles-rowwise-v1/manifest.json"
    audit = ROOT / "reports/openalex-rowwise-role-independent-audit-v1.json"
    truth = ROOT / "truth-test-v3/openalex-denseon-2m-core/openalex-denseon/density_truth_receipt.json"
    base_request = json.loads((ROOT / "jobs/drafts/openalex-rowwise512k-N2-test-score-gate-request-draft-v3.json").read_text())
    module_dir = Path(__file__).resolve().parent
    required = ("metrics.py", "map_rank_tree.py", "source_views.py", "source_store.py", "test_gate.py",
                "truth.py", "truth_roles.py", "schema.py", "map_rank_gpu.py", "truth_gpu.py")
    code = [{"path": str(module_dir / name), "sha256": sha(module_dir / name)} for name in required]
    staged = [build(method, manifest, audit, truth, code) for method in args.methods]
    write_new(args.out_index, {"schema": "openalex-rowwise2m-test-score-request-index-v1",
        "status": "draft-awaiting-root-review", "manifest": binding(manifest), "audit": binding(audit),
        "truth": binding(truth), "methods": staged})
    print(json.dumps(binding(args.out_index), indent=2))


if __name__ == "__main__":
    main()
