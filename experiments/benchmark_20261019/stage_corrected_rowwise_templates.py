"""Stage baseline run specs for a newly audited row-wise role manifest.

The command only writes specs/job profiles; it never launches jobs. It rejects
the superseded OpenAlex and Wiki component-sampled manifests and never reads a
test selector/ID array. Run it only after the corrected manifest and its
independent audit are finalized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from experiments.benchmark_20261019.environment_contract import prepare_scheduler_spec

CAMPAIGN = Path("/data2/latent-basemap-research/benchmark-20261019")
DATASETS = CAMPAIGN / "datasets"
OLD_MANIFEST_IDS = {
    "openalex-denseon": "31de7dceea3a72f8ba8030eaf07c3fb53eb95efc828c9830be5c8c558a0e39d6",
    "minilm-wikipedia-en": "ec98f84826276c608f28bcef019ad3a5bb6d00d3081f678b111aa763613cd491",
}
BASE_SPECS = {
    "openalex-denseon": {
        "gather": DATASETS / "openalex-denseon/train_512k_gather_v2_spec.json",
        "graph": DATASETS / "openalex-denseon/graph_512k_spec.json",
        "fuzzy": DATASETS / "openalex-denseon/fuzzy_512k_spec.json",
        "native": DATASETS / "openalex-denseon/native_512k_2d_spec.json",
        "u2d": DATASETS / "openalex-denseon/u2_d_512k_spec.json",
        "u2n60": DATASETS / "openalex-denseon/u2_n60_512k_spec.json",
        "search": DATASETS / "openalex-denseon/source_search_train512k_v2_spec.json",
    },
    "minilm-wikipedia-en": {
        "gather": DATASETS / "minilm-wikipedia-en/train_512k_gather_spec.json",
        "graph": DATASETS / "minilm-wikipedia-en/graph_512k_spec.json",
        "fuzzy": DATASETS / "minilm-wikipedia-en/fuzzy_512k_spec.json",
        "parametric": DATASETS / "minilm-wikipedia-en/parametric_512k_champion_spec.json",
        "u2d": DATASETS / "minilm-wikipedia-en/umap_512k_u2_d_spec.json",
        "u2n60": DATASETS / "minilm-wikipedia-en/umap_512k_u2_n60_spec.json",
        "search": DATASETS / "minilm-wikipedia-en/projection_search_512k_retry2_spec.json",
    },
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve_role_path(manifest_path: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (manifest_path.parent / path).resolve()


def checked_role(manifest: dict, manifest_path: Path, role: str) -> dict:
    """Return selector/ID paths for one non-sealed role, verifying file SHA."""
    if role == "test_queries":
        raise ValueError("template staging must never consume the sealed test role")
    if role not in manifest.get("role_arrays", {}) or role not in manifest.get("role_id_arrays", {}):
        raise ValueError(f"fresh role manifest lacks required role {role}")
    rows_path = resolve_role_path(manifest_path, manifest["role_arrays"][role])
    ids_path = resolve_role_path(manifest_path, manifest["role_id_arrays"][role])
    expected_rows_sha = manifest.get("role_array_sha256", {}).get(role)
    expected_ids_sha = manifest.get("role_id_sha256", {}).get(role)
    if not expected_rows_sha or not expected_ids_sha:
        raise ValueError(f"fresh role manifest lacks selector/ID file hashes for {role}")
    if sha(rows_path) != expected_rows_sha or sha(ids_path) != expected_ids_sha:
        raise ValueError(f"role selector or ID file changed for {role}")
    n = int(manifest.get("role_sizes", {}).get(role, -1))
    if n <= 0:
        raise ValueError(f"invalid registered row count for {role}")
    selectors = np.load(rows_path, mmap_mode="r", allow_pickle=False)
    stable_ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
    if selectors.ndim != 1 or stable_ids.ndim != 1 or len(selectors) != n or len(stable_ids) != n:
        raise ValueError(f"selector/ID array shape does not match registered count for {role}")
    source_rows = int(manifest["source"]["shape"][0])
    if (not np.issubdtype(selectors.dtype, np.integer)
            or not np.issubdtype(stable_ids.dtype, np.integer)
            or (n and (int(selectors.min()) < 0 or int(selectors.max()) >= source_rows))):
        raise ValueError(f"invalid selector or stable-ID dtype/range for {role}")
    if np.unique(selectors).size != n or np.unique(stable_ids).size != n:
        raise ValueError(f"duplicate selector or stable ID in {role}")
    return {"manifest_role": role, "rows": n, "ids": str(ids_path),
            "store_rows": str(rows_path), "ids_file_sha256": expected_ids_sha,
            "store_rows_file_sha256": expected_rows_sha}


def source_inputs(manifest: dict) -> tuple[dict, dict]:
    source = manifest["source"]
    if source.get("vector_manifest_path"):
        src = {k: source[k] for k in ("shape", "dtype", "vector_manifest_path",
                                      "vector_manifest_sha256", "vector_receipt_path",
                                      "vector_receipt_sha256")}
        return {"source_vector_store_manifest": src}, manifest.get("source_vector_identity", src)
    identity = manifest.get("source_store_identity", source.get("source_store_identity"))
    if not identity or not source.get("embedding_path"):
        raise ValueError("fresh source is missing verified single-store identity")
    return {"source_vector_store": source["embedding_path"]}, identity


def role_set(manifest: dict, manifest_path: Path) -> dict:
    mapping = {"train": "train_512k", "dev_queries": "dev_queries",
               "ref_heldout": "ref_heldout", "projection": "proj_1m"}
    return {name: checked_role(manifest, manifest_path, source_role)
            for name, source_role in mapping.items()}


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite staged spec: {path}")
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def stage(dataset: str, manifest_path: Path, audit_path: Path, output_dir: Path) -> dict:
    manifest_path, audit_path, output_dir = map(Path.resolve, (manifest_path, audit_path, output_dir))
    manifest = json.loads(manifest_path.read_text())
    audit = json.loads(audit_path.read_text())
    manifest_sha = sha(manifest_path)
    mid = manifest.get("manifest_id")
    if not mid or mid == OLD_MANIFEST_IDS[dataset]:
        raise ValueError("refusing a missing or superseded component-sampled role manifest")
    if (audit.get("status") != "passed"
            or audit.get("manifest_sha256") != manifest_sha):
        raise ValueError("fresh independent role audit does not bind the exact new manifest")
    size = int(manifest.get("role_sizes", {}).get("train_512k", -1))
    if size != 524288:
        raise ValueError("512k template requires exactly 524,288 frozen training rows")
    roles = role_set(manifest, manifest_path)
    expected_role_sizes = {"train": 524288, "dev_queries": 4096,
                           "ref_heldout": 1000000, "projection": 1048576}
    if {key: value["rows"] for key, value in roles.items()} != expected_role_sizes:
        raise ValueError("corrected 512k role sizes differ from the frozen panel contract")
    inputs, source_identity = source_inputs(manifest)
    cell_root = output_dir / f"{dataset}-rowwise512k-{mid[:12]}"
    specs_dir = cell_root / "specs"
    gathers_dir = cell_root / "materialized"
    graph_dir = cell_root / "graph"
    fuzzy_dir = cell_root / "fuzzy"
    search_dir = cell_root / "source-search"

    gather = json.loads(BASE_SPECS[dataset]["gather"].read_text())
    gather.update({"dataset": f"{dataset}-rowwise512k-{mid[:12]}",
                   "role_manifest_path": str(manifest_path),
                   "role_manifest_id": mid, "role_manifest_sha256": manifest_sha,
                   "source_vector_store_identity": source_identity,
                   "inputs": inputs, "roles": {"train": roles["train"]},
                   "output_path": str(gathers_dir / "train_512k.vectors.npy"),
                   "receipt_path": str(gathers_dir / "train_512k.gather_receipt.json")})
    gather.pop("output_dir", None)
    graph = json.loads(BASE_SPECS[dataset]["graph"].read_text())
    graph.update({"dataset": gather["dataset"], "source_manifest_id": mid,
                  "role_identity": {
                      "ordered_ids_path": roles["train"]["ids"],
                      "ordered_ids_sha256": roles["train"]["ids_file_sha256"],
                      "store_rows_path": roles["train"]["store_rows"],
                      "store_rows_sha256": roles["train"]["store_rows_file_sha256"]},
                  "gather_receipt_path": gather["receipt_path"],
                  "inputs": {"train_vectors": gather["output_path"]},
                  "output_dir": str(graph_dir)})
    fuzzy = json.loads(BASE_SPECS[dataset]["fuzzy"].read_text())
    fuzzy.update({"dataset": gather["dataset"], "graph_dir": str(graph_dir),
                  "output_dir": str(fuzzy_dir)})

    generated = {"gather": gather, "graph": graph, "fuzzy": fuzzy}
    for method in ("u2d", "u2n60"):
        conf = json.loads(BASE_SPECS[dataset][method].read_text())
        method_id = "U2-d" if method == "u2d" else "U2-n60"
        conf.update({"dataset": gather["dataset"] + f"-{method_id}",
                     "source_manifest_id": mid, "role_manifest_id": mid,
                     "role_manifest_path": str(manifest_path),
                     "role_manifest_sha256": manifest_sha,
                     "source_vector_store_identity": source_identity,
                     "inputs": {**inputs, "train_vectors": gather["output_path"],
                                "knn_indices": str(graph_dir / "knn_indices.npy"),
                                "knn_distances": str(graph_dir / "knn_cosine_distances.npy"),
                                "distance_kind": "cosine"},
                     "graph_receipt_path": str(graph_dir / "graph_receipt.json"),
                     "gather_receipt_path": gather["receipt_path"],
                     "graph_identity": graph["role_identity"],
                     "roles": {key: {field: value for field, value in entry.items()
                                     if field in ("manifest_role", "rows", "ids", "store_rows")}
                               for key, entry in roles.items()},
                     "role_ids": {key: {"ids_path": entry["ids"],
                                        "ordered_ids_sha256": entry["ids_file_sha256"]}
                                  for key, entry in roles.items()},
                     "method": method_id,
                     "output_dir": str(cell_root / method_id)})
        generated[method] = conf

    search = json.loads(BASE_SPECS[dataset]["search"].read_text())
    search.update({"dataset": gather["dataset"] + "-source-search",
                   "role_manifest_id": mid, "role_manifest_path": str(manifest_path),
                   "role_manifest_sha256": manifest_sha,
                   "source_vector_store_identity": source_identity,
                   "inputs": inputs,
                   # The indexed train vectors are materialized by this plan.
                   "roles": {**{key: {field: value for field, value in entry.items()
                                     if field in ("manifest_role", "rows", "ids", "store_rows")}
                                   for key, entry in roles.items()},
                             "train": {**{field: value for field, value in roles["train"].items()
                                          if field in ("manifest_role", "rows", "ids", "store_rows")},
                                       "vectors": gather["output_path"]}},
                   # These must be bound by the post-gather/graph binder. Carrying
                   # old pilot hashes here would create a deceptively runnable job.
                   "gather_receipt_sha256": None,
                   "graph_receipt_sha256": None,
                   "gather_receipt_path": gather["receipt_path"],
                   "graph_receipt_path": str(graph_dir / "graph_receipt.json"),
                   "output_dir": str(search_dir),
                   "query_roles": ["dev_queries", "ref_heldout", "projection"]})
    if dataset == "openalex-denseon":
        native = json.loads(BASE_SPECS[dataset]["native"].read_text())
        native.update({"dataset": gather["dataset"] + "-N2",
                       "role_manifest_id": mid, "role_manifest_path": str(manifest_path),
                       "role_manifest_sha256": manifest_sha,
                       "source_vector_store_identity": source_identity,
                       "inputs": {**inputs, "train_vectors": gather["output_path"]},
                       "gather_receipt_path": gather["receipt_path"],
                       "graph": {"directory": str(graph_dir)},
                       "roles": {key: {field: value for field, value in entry.items()
                                       if field in ("manifest_role", "rows", "ids", "store_rows")}
                                 for key, entry in roles.items()},
                       "updates": 3932, "output_dir": str(cell_root / "N2")})
        generated["N2"] = native
    else:
        param = json.loads(BASE_SPECS[dataset]["parametric"].read_text())
        param.update({"dataset": gather["dataset"] + "-ParametricChampion",
                      "role_manifest_id": mid, "role_manifest_path": str(manifest_path),
                      "role_manifest_sha256": manifest_sha, "inputs": inputs,
                      "roles": {key: {field: value for field, value in entry.items()
                                      if field in ("manifest_role", "rows", "ids", "store_rows")}
                                for key, entry in roles.items()},
                      "edges_path": str(fuzzy_dir / "fuzzy_edges.npz"),
                      "edges_receipt_path": str(fuzzy_dir / "fuzzy_receipt.json"),
                      "expected_horizon_updates": None,
                      "output_dir": str(cell_root / "ParametricChampion")})
        generated["ParametricChampion_template"] = param
    generated["source_search"] = search

    # Recipe lock record: these fields are copied from reviewed, frozen specs;
    # the only changes above are data/artifact identities and output paths.
    recipe_fields = {
        "gather": ("batch_rows",),
        "graph": ("k", "candidate_degree", "max_iterations", "termination_threshold",
                  "audit_queries", "audit_seed", "gate_mean_recall", "gate_p10_recall"),
        "fuzzy": ("seed",),
        "source_search": ("build_algo", "audit_queries", "audit_seed", "candidate_count",
                          "gate_mean_recall", "gate_p10_recall", "graph_degree",
                          "intermediate_graph_degree", "itopk_size", "load_batch_rows",
                          "nn_descent_niter", "query_batch_rows", "search_width"),
        "u2d": ("dimension", "method", "n_jobs", "projection_threads", "seed", "verbose"),
        "u2n60": ("dimension", "method", "n_jobs", "projection_threads", "seed", "verbose"),
    }
    if dataset == "openalex-denseon":
        recipe_fields["N2"] = ("dimension", "updates", "model_seed", "sampler_seed",
                                "inference_batch_size", "load_batch_size", "memory_fraction",
                                "torch_threads")
    else:
        recipe_fields["ParametricChampion_template"] = (
            "dimension", "seed", "checkpoint_every_epochs", "gpu_resident_data",
            "gpu_resident_vram_budget_gb", "inference_batch_size", "memory_fraction",
            "torch_threads", "umap_vendor_site_sha256")
    recipe_lock = {}
    for name, fields in recipe_fields.items():
        base_name = "parametric" if name == "ParametricChampion_template" else name
        if base_name not in BASE_SPECS[dataset]:
            continue
        base_path = BASE_SPECS[dataset][base_name]
        base_spec = json.loads(base_path.read_text())
        staged_spec = generated[name]
        # UMAP and native recipes have no top-level tunables hidden in source;
        # Parametric's immutable champion kwargs are held in the source spec and
        # the separately hash-bound recipe implementation.
        original = {key: base_spec.get(key) for key in fields}
        staged = {key: staged_spec.get(key) for key in fields}
        if original != staged:
            raise ValueError(f"staging changed frozen recipe fields for {name}")
        recipe_lock[name] = {"source_spec_path": str(base_path),
                             "source_spec_sha256": sha(base_path),
                             "field_names": list(fields), "frozen_fields": original}

    for key, value in generated.items():
        _write(specs_dir / f"{key}.json", value)
    # Downstream source search must wait for fresh gather+graph receipt hashes;
    # Parametric full dose must wait for this manifest's actual fuzzy edge count.
    # Therefore only their run specs are staged now. Their scheduler profiles
    # are intentionally deferred to an explicit receipt binder.
    base_profiles = {
        "gather": ("native_torch", "gather_role.py", 600, 4, 12, 2, False, False,
                   gathers_dir / "train_512k.gather_receipt.json"),
        "graph": ("graph", "graph.py", 300, 4, 16, 1, True, False,
                  graph_dir / "graph_receipt.json"),
        "fuzzy": ("umap_cpu", "fuzzy_edges.py", 300, 4, 8, 1, False, False,
                  fuzzy_dir / "fuzzy_receipt.json"),
        "u2d": ("umap_cpu", "run.py", 1500, 4, 12, 3, False, True,
                cell_root / "U2-d/receipt.json"),
        "u2n60": ("umap_cpu", "run.py", 3600, 4, 12, 3, False, True,
                  cell_root / "U2-n60/receipt.json"),
    }
    if dataset == "openalex-denseon":
        base_profiles["N2"] = ("native_torch", "native_fit.py", 1200, 4, 12, 3,
                                True, True, cell_root / "N2/complete.json")
    profile_dir = specs_dir / "scheduler"
    profiles = {}
    for stage_name, (env_role, script, seconds, threads, mem, disk, gpu, is_fit, expected) in base_profiles.items():
        run_spec_name = stage_name
        profiles[stage_name] = prepare_scheduler_spec(
            env_role, job_id=f"{dataset}-rowwise512k-{mid[:8]}-{stage_name}",
            script=HERE / script, run_spec=specs_dir / f"{run_spec_name}.json",
            expected_outputs=[expected], seconds=seconds, threads=threads,
            memory_gib=mem, disk_gib=disk, gpu=gpu, is_fit=is_fit)
    for key, profile in profiles.items():
        _write(profile_dir / f"{key}.job.template.json", profile)
    plan = {
        "schema": "corrected-rowwise-baseline-template-v1", "status": "staged_not_launched",
        "dataset": dataset, "manifest_id": mid, "role_manifest_path": str(manifest_path),
        "role_manifest_sha256": manifest_sha, "independent_role_audit_path": str(audit_path),
        "independent_role_audit_sha256": sha(audit_path),
        "training_size": size, "output_root": str(cell_root),
        "roles_bound": {key: {"manifest_role": value["manifest_role"], "rows": value["rows"],
                               "ids_path": value["ids"], "selector_path": value["store_rows"],
                               "ids_file_sha256": value["ids_file_sha256"],
                               "selector_file_sha256": value["store_rows_file_sha256"]}
                         for key, value in roles.items()},
        "test_role_consumed": False,
        "runner_recipe_sources": {key: str(path) for key, path in BASE_SPECS[dataset].items()},
        "templates": {key: str((specs_dir / f"{key}.json").resolve()) for key in generated},
        "recipe_lock": recipe_lock,
        "scheduler_templates": {key: str((profile_dir / f"{key}.job.template.json").resolve())
                                for key in profiles},
        "deferred_scheduler_templates": {
            "source_search": "Bind exact new gather and graph receipt hashes, status, manifest ID, and output artifact hashes before generating scheduler profile.",
            **({"ParametricChampion": "Use this manifest's fuzzy receipt edge_count with parametric_fit.champion_config; then generate scheduler profile at the full derived horizon."}
               if dataset == "minilm-wikipedia-en" else {})},
        "not_ready_until": ["Manager authorizes gather/graph and fresh independent role audit.",
                            "After gather and graph receipts exist, bind source-search receipt hashes and train vector artifact.",
                            "After Wiki fuzzy receipt exists, derive Parametric full-horizon updates from its exact edge count; never reuse old edge count."],
        "important": "This stages recipe-equivalent specs only. It does not launch jobs, read the sealed test role, or change optimizer/dose/seed/insertion settings.",
    }
    _write(cell_root / "template-plan.json", plan)
    return plan


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(BASE_SPECS), required=True)
    parser.add_argument("--role-manifest", type=Path, required=True)
    parser.add_argument("--role-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = stage(args.dataset, args.role_manifest, args.role_audit, args.output_dir)
    print(json.dumps({"status": result["status"], "dataset": result["dataset"],
                      "manifest_id": result["manifest_id"], "output_root": result["output_root"]},
                     sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
