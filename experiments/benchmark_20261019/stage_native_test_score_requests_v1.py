"""Stage native sealed-score requests from reviewed public reference inputs.

Metadata/coordinate only: this writes draft files and never reads source vectors
or computes a score. The manager publisher must independently validate them.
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
REPO = Path("/home/enjalot/code/latent-basemap")
PANELS = (
    ("ref_train_2m", "ref-train-2m", ("train_2m",), 2_000_000),
    ("ref_heldout_1000000", "ref-heldout", ("ref_heldout",), 0),
    ("train_union_proj_3x_2m", "3x-train-2m", ("train_2m", "proj_4m"), 2_000_000),
)
CODE_FILES = ("metrics.py", "map_rank_tree.py", "source_views.py", "source_store.py",
              "test_gate.py", "truth.py", "truth_roles.py", "schema.py",
              "map_rank_gpu.py", "truth_gpu.py")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bind(path: Path) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha(path)}


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def write_new(path: Path, obj: dict) -> dict:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    return bind(path)


def role_path(manifest_path: Path, manifest: dict, ids: bool, role: str) -> Path:
    section = "role_id_arrays" if ids else "role_arrays"
    p = Path(manifest[section][role])
    return (p if p.is_absolute() else manifest_path.parent / p).resolve()


def replace_arg(argv: list[str], flag: str, value: str) -> None:
    key = "--" + flag
    where = [i for i, x in enumerate(argv) if x == key]
    if len(where) != 1:
        raise ValueError(f"expected one {key}, found {len(where)}")
    argv[where[0] + 1] = value


def rm_arg(argv: list[str], flag: str) -> None:
    key = "--" + flag
    while key in argv:
        i = argv.index(key)
        del argv[i:i + 2]


def build(dataset: str, training_rows: int, manifest_path: Path, audit_path: Path,
          truth_path: Path, inference_path: Path, inference_job_path: Path,
          fit_review_path: Path, public_specs: list[Path], base_request_path: Path,
          output_tag: str) -> dict:
    assert training_rows == 2_000_000
    assert len(public_specs) == 3
    manifest_path, audit_path, truth_path = [Path(p).resolve() for p in
                                               (manifest_path, audit_path, truth_path)]
    inference_path, inference_job_path, fit_review_path = [Path(p).resolve() for p in
                                                           (inference_path, inference_job_path, fit_review_path)]
    manifest, audit, truth_receipt, inference = [load_json(p) for p in
                                                  (manifest_path, audit_path, truth_path, inference_path)]
    if manifest["dataset_id"] != dataset or audit["status"] != "passed" or audit["failures"]:
        raise ValueError("manifest/audit status mismatch")
    if audit["manifest_sha256"] != sha(manifest_path):
        raise ValueError("role audit does not bind selected manifest")
    if inference["status"] != "complete" or inference["method"] != "N2" or inference["training_rows"] != training_rows:
        raise ValueError("inference does not match requested N2 condition")
    if inference["test_gate"]["role_manifest_sha256"] != sha(manifest_path):
        raise ValueError("inference gate does not bind selected role manifest")
    if len(public_specs) != len(truth_receipt["pairs"]):
        raise ValueError("public specs and test truth panel count differ")
    fit_review = load_json(fit_review_path)
    if fit_review["status"] != "passed" or fit_review["failures"]:
        raise ValueError("fit review is not accepted")
    fit_receipt_path = Path(fit_review["fit_receipt"]["path"]).resolve()
    fit_receipt = bind(fit_receipt_path)
    fit_review_binding = bind(fit_review_path)
    inference_binding = bind(inference_path)
    inference_job_binding = bind(inference_job_path)
    manifest_binding, audit_binding, truth_binding = map(bind, (manifest_path, audit_path, truth_path))
    role_group = audit.get("query_identity_groups", {}).get("test_queries", {})
    if not role_group and dataset != "minilm-wikipedia-en":
        raise ValueError("test family component binding missing")
    test_ids_path = role_path(manifest_path, manifest, True, "test_queries")
    test_selector_path = role_path(manifest_path, manifest, False, "test_queries")
    test_ids = np.asarray(np.load(test_ids_path, allow_pickle=False), dtype=np.int64)
    query_identity = array_sha256(test_ids)
    if inference["test_ids_sha256"] != bind(test_ids_path)["sha256"]:
        raise ValueError("inference test IDs differ from manifest IDs")
    if inference["test_selector_sha256"] != bind(test_selector_path)["sha256"]:
        raise ValueError("inference test selector differs from manifest selector")
    query_coordinates = Path(inference["coordinates"]["path"]).resolve()
    query_coord_binding = bind(query_coordinates)
    query_map = np.load(query_coordinates, mmap_mode="r", allow_pickle=False)
    dim = int(inference["dimension"])
    if query_map.shape != (4096, dim) or query_map.dtype != np.float32 or not np.isfinite(query_map).all():
        raise ValueError("test coordinate shape/dtype/finite check failed")
    source_receipt_path = Path(manifest["source"]["vector_receipt_path"]).resolve()
    source_receipt_binding = bind(source_receipt_path)
    pairs = {p["reference_role"]: p for p in truth_receipt["pairs"]}
    if set(pairs) != {x[1] for x in PANELS}:
        raise ValueError("truth panel roles differ from frozen registration")

    base_request = load_json(base_request_path)
    code = [{"path": str(REPO / "experiments/benchmark_20261019" / f),
             "sha256": sha(REPO / "experiments/benchmark_20261019" / f)} for f in CODE_FILES]
    code.extend(copy.deepcopy(base_request["contexts"][0]["code"]))
    # The canonical module list above covers the scorer's complete bound code;
    # deduplicate by path while preserving exact hashes.
    code_by_path = {x["path"]: x for x in code}
    code = list(code_by_path.values())
    contexts, draft_names, drafts = [], [], []
    for (panel, truth_panel, roles, panel_size), spec_path in zip(PANELS, public_specs):
        spec_path = Path(spec_path).resolve()
        public_spec = load_json(spec_path)
        public_argv = public_spec["argv"]
        flags = {}
        for i in range(3, len(public_argv), 2):
            flags[public_argv[i]] = public_argv[i + 1]
        reference_map = Path(flags["--reference-map"]).resolve()
        reference_ids = Path(flags["--reference-ids"]).resolve()
        ref_id_arr = np.asarray(np.load(reference_ids, allow_pickle=False), dtype=np.int64)
        expected_ids = np.concatenate([np.asarray(np.load(role_path(manifest_path, manifest, True, r), allow_pickle=False), dtype=np.int64) for r in roles])
        if not np.array_equal(ref_id_arr, expected_ids) or len(np.unique(ref_id_arr)) != len(ref_id_arr):
            raise ValueError(f"public reference IDs do not match registered role order: {panel}")
        ref_map_arr = np.load(reference_map, mmap_mode="r", allow_pickle=False)
        if ref_map_arr.shape != (len(ref_id_arr), dim) or ref_map_arr.dtype != np.float32 or not np.isfinite(ref_map_arr).all():
            raise ValueError(f"public reference coordinate shape/dtype/finite mismatch: {panel}")
        ref_map_binding, ref_id_binding = bind(reference_map), bind(reference_ids)
        truth_dir = Path(pairs[truth_panel]["truth_dir"]).resolve()
        artifacts = {
            "coordinate_receipt": inference_binding, "query_coordinates": query_coord_binding,
            "query_ids": bind(test_ids_path), "reference_coordinates": ref_map_binding,
            "reference_ids": ref_id_binding, "source_ids_test_queries": bind(test_ids_path),
            "source_selector_test_queries": bind(test_selector_path),
            "source_verification_receipt": source_receipt_binding,
        }
        for role in roles:
            artifacts[f"source_ids_{role}"] = bind(role_path(manifest_path, manifest, True, role))
            artifacts[f"source_selector_{role}"] = bind(role_path(manifest_path, manifest, False, role))
        truth_files = {"truth_manifest": "truth.json", "truth_offsets": "offsets.i64.npy",
                       "truth_ids": "ids.i64.npy", "truth_weights": "weights.f64.npy",
                       "truth_eligible_counts": "eligible-counts.i64.npy",
                       "truth_source_cutoff": "source-cutoff.f32.npy"}
        for key, filename in truth_files.items():
            artifacts[key] = bind(truth_dir / filename)
        context = {"method": "N2", "reference_panel": panel, "training_size": panel_size}
        grant_id = f"{dataset}-rowwise{training_rows//1000000}m-N2-test-{panel}"
        contexts.append({"artifacts": artifacts, "code": copy.deepcopy(code),
                         "context": context, "dataset": dataset, "grant_id": grant_id, "purpose": "score"})

        base_draft_path = base_request_path.parent / (base_request["spec_drafts"][0] + ".json")
        draft = load_json(base_draft_path)
        argv = draft["argv"].copy()
        cfg = json.loads(argv[argv.index("--config") + 1])
        cfg.update({"dataset_id": dataset, "method": "N2", "training_rows": training_rows,
                    "query_role": "test_queries", "reference_panel": panel,
                    "role_manifest_id": manifest["manifest_id"],
                    "fit_receipt": str(fit_receipt_path), "fit_receipt_sha256": fit_receipt["sha256"],
                    "fit_complete_receipt": str(fit_receipt_path), "fit_complete_receipt_sha256": fit_receipt["sha256"],
                    "fit_review_receipt": str(fit_review_path), "fit_review_sha256": fit_review_binding["sha256"],
                    "coordinate_sha256": {"query": query_coord_binding["sha256"],
                                           "reference": ref_map_binding["sha256"]},
                    "truth_pair_receipt": str(truth_path), "truth_pair_receipt_sha256": truth_binding["sha256"],
                    "truth_receipt_sha256": truth_binding["sha256"],
                    "truth_metadata_sha256": artifacts["truth_manifest"]["sha256"]})
        for flag, value in (("query-map", str(query_coordinates)), ("reference-map", str(reference_map)),
                            ("query-ids", str(test_ids_path)), ("reference-ids", str(reference_ids)),
                            ("truth-dir", str(truth_dir)), ("query-identity", query_identity),
                            ("reference-identity", array_sha256(ref_id_arr)),
                            ("code-id", f"{dataset}-rowwise2m-N2-test-v1"),
                            ("config", json.dumps(cfg, sort_keys=True, separators=(",", ":"))),
                            ("role-manifest", str(manifest_path)), ("coordinate-receipt", str(inference_path)),
                            ("test-gate-grant", grant_id), ("test-gate-path", "PENDING_ROOT_GATE"),
                            ("test-gate-sha256", "PENDING_ROOT_GATE_SHA"), ("query-source-role", "test_queries")):
            replace_arg(argv, flag, value)
        rm_arg(argv, "reference-source-role")
        idx = argv.index("--source-metric")
        argv[idx:idx] = sum((["--reference-source-role", role] for role in roles), [])
        draft_id = f"{dataset}-rowwise2m-N2-test-{panel}-draft-v1"
        out = ROOT / "scores-test-v2" / dataset / "2m" / "N2" / output_tag / panel
        if out.exists():
            raise FileExistsError(out)
        replace_arg(argv, "out", str(out))
        draft.update({"id": draft_id, "argv": argv,
                      "scheduler_template": {"threads": 1, "memory_gib": 2, "disk_gib": 0.25,
                          "seconds": 1800, "gpu": False, "expected_output": str(out / "summary.json")},
                      "dataset": dataset, "method": "N2", "context": context})
        draft_path_out = ROOT / "jobs/drafts" / (draft_id + ".json")
        drafts.append((draft_path_out, draft))
        draft_names.append(draft_id)

    request = copy.deepcopy(base_request)
    request.update({"dataset": dataset, "method": "N2", "training_rows": training_rows,
                    "role_manifest": bind(manifest_path), "role_audit": bind(audit_path),
                    "fit_receipt": fit_receipt, "fit_review": fit_review_binding,
                    "inference_receipt": inference_binding, "inference_job": inference_job_binding,
                    "truth_receipt": truth_binding, "test_query_selector": bind(test_selector_path),
                    "test_query_ids": bind(test_ids_path), "contexts": contexts,
                    "spec_drafts": draft_names, "status": "draft-awaiting-root-review",
                    "execution_authorized": False, "request_version": 1,
                    "root_action_requested": "Review the exact saved N2 test coordinates, truth panels, source role order and fit/inference bindings; publish grants only if every panel passes.",
                    "selection_policy": "All three registered N2 test reference populations for the accepted 2M fit; no test outcomes informed selection."})
    # Native inference job ids are retained in the exact request; source search
    # is not a dependency for this native model.
    request_path = ROOT / "jobs/drafts" / f"{dataset}-rowwise2m-N2-test-score-request-v1.json"
    for p, d in drafts:
        write_new(p, d)
    req_binding = write_new(request_path, request)
    return {"request": req_binding, "drafts": [bind(p) for p, _ in drafts],
            "method": "N2", "dataset": dataset}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--inference", type=Path, required=True)
    p.add_argument("--inference-job", type=Path, required=True)
    p.add_argument("--fit-review", type=Path, required=True)
    p.add_argument("--public-spec", type=Path, nargs=3, required=True)
    p.add_argument("--base-request", type=Path, required=True)
    p.add_argument("--output-tag", required=True)
    p.add_argument("--out-index", type=Path, required=True)
    a = p.parse_args()
    staged = build(a.dataset, 2_000_000, a.manifest, a.audit, a.truth, a.inference,
                   a.inference_job, a.fit_review, a.public_spec, a.base_request, a.output_tag)
    write_new(a.out_index, {"schema": "native-sealed-score-request-index-v1",
                            "status": "draft-awaiting-root-review", "staged": staged})
    print(json.dumps(bind(a.out_index), indent=2))


if __name__ == "__main__":
    main()
