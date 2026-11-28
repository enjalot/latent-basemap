"""Strict inference-only CLI for registered ParametricUMAP test roles.

This wrapper performs a read-only fit-link preflight before delegating to the
existing frozen inference implementation.  The delegated implementation
verifies the manager gate before opening test selectors, IDs, or vectors.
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
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False).encode()).hexdigest()


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _configure_torch_runtime(torch, spec: dict, cfg: dict, recipe: dict) -> None:
    """Mirror the exact deterministic CUDA runtime used by Parametric fit."""
    torch_threads = int(spec.get("torch_threads", cfg.get("torch_threads", 4)))
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(
        float(spec.get("memory_fraction", cfg.get("memory_fraction", .8))))
    torch.cuda.reset_peak_memory_stats()
    seed = int(recipe.get("seed", cfg.get("seed", 42)))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _configure_frozen_runtime(spec: dict, cfg: dict, recipe: dict):
    """Mirror the Parametric fit runtime before importing ParametricUMAP."""
    import torch
    _configure_torch_runtime(torch, spec, cfg, recipe)

    vendor = Path(cfg["umap_vendor_site"]).resolve()
    from experiments.benchmark_20261019.parametric_fit import directory_sha
    expected = cfg.get("umap_vendor_site_sha256")
    if not expected or directory_sha(vendor) != expected:
        raise ValueError("vendored UMAP package tree changed from frozen fit")
    # Core imports UMAP symbols, so put the verified vendor first beforehand.
    vendor_text = str(vendor)
    while vendor_text in sys.path:
        sys.path.remove(vendor_text)
    sys.path.insert(0, vendor_text)
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    import umap
    expected_version = cfg.get("umap_version", "0.6.0")
    if umap.__version__ != expected_version or expected_version != "0.6.0":
        raise ValueError("loaded UMAP version differs from the frozen vendor contract")
    return torch, ParametricUMAP, vendor


def preflight(spec: dict) -> dict:
    """Validate every fit-side link without opening the sealed test role."""
    required = ("dataset", "method", "dimension", "role_manifest_id",
                "role_manifest_path", "role_manifest_sha256", "fit_receipt_path",
                "fit_receipt_sha256", "fit_spec_path", "fit_spec_sha256",
                "fit_binding_path", "fit_binding_sha256", "model_path",
                "model_sha256", "graph_receipt_path", "graph_receipt_sha256")
    missing = [name for name in required if name not in spec]
    if missing:
        raise ValueError(f"Parametric inference spec missing fields: {missing}")
    paths = {name: Path(spec[name]).resolve() for name in
             ("role_manifest_path", "fit_receipt_path", "fit_spec_path",
              "fit_binding_path", "model_path", "graph_receipt_path")}
    for name, path in paths.items():
        sha_key = {"role_manifest_path": "role_manifest_sha256",
                   "fit_receipt_path": "fit_receipt_sha256",
                   "fit_spec_path": "fit_spec_sha256",
                   "fit_binding_path": "fit_binding_sha256",
                   "model_path": "model_sha256",
                   "graph_receipt_path": "graph_receipt_sha256"}[name]
        if not path.is_file() or _sha(path) != spec[sha_key]:
            raise ValueError(f"gate-bound {name} path or digest mismatch")

    fit = _read_json(paths["fit_receipt_path"])
    cfg = _read_json(paths["fit_spec_path"])
    binding = _read_json(paths["fit_binding_path"])
    manifest = _read_json(paths["role_manifest_path"])
    graph = _read_json(paths["graph_receipt_path"])
    if fit.get("status") != "complete":
        raise ValueError("Parametric test inference requires a completed fit")
    if fit.get("binding") != binding or fit.get("binding_sha256") != _canonical_sha(binding):
        raise ValueError("saved fit receipt and immutable binding disagree")
    if binding.get("binding_sha256") not in (None, _canonical_sha(binding)):
        raise ValueError("invalid immutable fit-binding digest")
    role_id = spec["role_manifest_id"]
    role_sha = spec["role_manifest_sha256"]
    if (manifest.get("manifest_id") != role_id
            or fit.get("binding", {}).get("role_manifest_id") != role_id
            or binding.get("role_manifest_id") != role_id
            or binding.get("role_manifest_path") != str(paths["role_manifest_path"])
            or binding.get("role_manifest_sha256") != role_sha
            or cfg.get("role_manifest_id") != role_id
            or Path(cfg.get("role_manifest_path", "")).resolve() != paths["role_manifest_path"]
            or cfg.get("role_manifest_sha256") != role_sha):
        raise ValueError("fit, config, and gate do not bind the same role manifest")
    if (fit.get("model_path") != str(paths["model_path"])
            or fit.get("model_sha256") != spec["model_sha256"]):
        raise ValueError("completed fit points to a different saved model")
    train_meta = fit.get("inference_roles", {}).get("train", {}).get("coordinates", {})
    train_coords_path = Path(train_meta.get("path", "")).resolve()
    if (not train_coords_path.is_file()
            or _sha(train_coords_path) != train_meta.get("sha256")
            or train_meta.get("dtype") != "float32"
            or train_meta.get("shape") != [int(binding.get("train_rows", -1)), int(spec["dimension"])]):
        raise ValueError("completed fit lacks valid immutable training coordinates")
    if int(binding.get("dimension", -1)) != int(spec["dimension"]):
        raise ValueError("Parametric model dimension differs from the registered method")
    if spec["method"] not in {"N2", "N3"} or spec["method"] != f"N{int(spec['dimension'])}":
        raise ValueError("registered Parametric method/dimension mismatch")
    if int(fit.get("target_updates", -1)) <= 0 or int(fit.get("realized_positive_lr_updates", -2)) != int(fit["target_updates"]):
        raise ValueError("Parametric fit did not complete its registered full dose")
    recipe = binding.get("recipe", {})
    horizon = int(cfg.get("expected_horizon_updates", -1))
    if (horizon <= 0 or int(recipe.get("horizon_updates", -2)) != horizon
            or int(fit["target_updates"]) != horizon):
        raise ValueError("fit, config, and frozen recipe update horizons disagree")
    if (fit.get("target_updates") != fit.get("realized_positive_lr_updates")
            or int(binding.get("train_rows", -1)) != int(spec.get("training_size", binding.get("train_rows", -1)))):
        raise ValueError("fit dose or training size differs from the registered cell")
    cell_dataset_fields = (spec.get("fit_dataset"), cfg.get("dataset"),
                           binding.get("dataset"), fit.get("dataset"))
    if (not isinstance(spec.get("dataset"), str) or not spec["dataset"]
            or spec["dataset"] != manifest.get("dataset_id")
            or not all(isinstance(x, str) and x for x in cell_dataset_fields)
            or len(set(cell_dataset_fields)) != 1
            or cfg.get("dataset") != binding.get("dataset")
            or int(cfg.get("dimension", -1)) != int(spec["dimension"])
            or int(cfg.get("roles", {}).get("train", {}).get("rows", -1)) != int(binding.get("train_rows", -2))):
        raise ValueError("fit configuration differs from immutable model binding")
    audited_source = binding.get("source_store_identity", {}).get("source_vector_store_identity")
    if (not isinstance(audited_source, dict)
            or cfg.get("source_vector_store_identity") != audited_source):
        raise ValueError("fit source-store contract differs from immutable model binding")
    if int(spec.get("inference_batch_size", -1)) != int(cfg.get("inference_batch_size", -2)):
        raise ValueError("inference batch size differs from the frozen training specification")
    source_contract = cfg.get("inputs", {}).get("source_vector_store_manifest")
    if (not isinstance(source_contract, dict)
            or source_contract.get("shape") != manifest.get("source", {}).get("shape")
            or source_contract.get("dtype") != manifest.get("source", {}).get("dtype")):
        raise ValueError("verified source-store contract differs from the audited role manifest")
    manifest_source = manifest.get("source", {})
    source_identity_fields = ("vector_manifest_path", "vector_manifest_sha256",
                              "vector_receipt_path", "vector_receipt_sha256")
    if (any(source_contract.get(key) != manifest_source.get(key)
            for key in source_identity_fields)
            or source_contract.get("shape") != manifest_source.get("shape")
            or source_contract.get("dtype") != manifest_source.get("dtype")):
        raise ValueError("fit source-store contract differs from audited manifest identity")

    edges = Path(cfg.get("edges_path", "")).resolve()
    edges_receipt_path = Path(cfg.get("edges_receipt_path", "")).resolve()
    if (not edges.is_file() or not edges_receipt_path.is_file()
            or _sha(edges) != binding.get("edges_sha256")
            or _sha(edges_receipt_path) != binding.get("edges_receipt_sha256")
            or str(edges) != binding.get("edges_path")):
        raise ValueError("fuzzy graph inputs differ from the immutable Parametric fit")
    fuzzy = _read_json(edges_receipt_path)
    if (fuzzy.get("status") != "complete"
            or fuzzy.get("source_manifest_id") != role_id
            or fuzzy.get("graph_receipt_sha256") != spec["graph_receipt_sha256"]):
        raise ValueError("fuzzy graph is not bound to the fitted role graph")
    if (graph.get("status") != "complete"
            or not graph.get("exact_sample_audit", {}).get("gate", {}).get("passed")
            or graph.get("source_manifest_id") != role_id):
        raise ValueError("source graph is not qualified for this role manifest")
    graph_identity = graph.get("role_identity", {})
    train_contract = binding.get("source_store_identity", {})
    if (int(graph.get("rows", -1)) != int(binding["train_rows"])
            or graph_identity.get("ordered_ids_sha256")
               != train_contract.get("role_id_file_sha256", {}).get("train")
            or graph_identity.get("store_rows_sha256")
               != train_contract.get("role_store_rows_file_sha256", {}).get("train")):
        raise ValueError("qualified source graph does not bind the exact fitted train IDs and selectors")
    train_role = cfg.get("roles", {}).get("train", {})
    candidates = [name for name, rows in manifest.get("role_sizes", {}).items()
                  if name.startswith("train_") and int(rows) == int(binding["train_rows"])]
    if len(candidates) != 1:
        raise ValueError("audited role manifest has no unique fitted training role")
    role_name = candidates[0]
    for path_key, manifest_key, hash_key in (
            ("ids", "role_id_arrays", "role_id_sha256"),
            ("store_rows", "role_arrays", "role_array_sha256")):
        role_path = Path(train_role.get(path_key, "")).resolve()
        expected_path = Path(manifest[manifest_key][role_name])
        if not expected_path.is_absolute():
            expected_path = paths["role_manifest_path"].parent / expected_path
        if (role_path != expected_path.resolve()
                or _sha(role_path) != manifest[hash_key][role_name]):
            raise ValueError("fit config train IDs/selectors differ from the audited role manifest")
    context = {"method": spec["method"], "training_size": int(binding["train_rows"])}
    if spec.get("test_gate_context") != context:
        raise ValueError("test gate context does not match registered method and training size")
    return {"fit": fit, "fit_spec": cfg, "fit_binding": binding,
            "manifest": manifest, "graph": graph, "edges_path": edges,
            "edges_receipt_path": edges_receipt_path,
            "train_coordinates_path": train_coords_path,
            "train_coordinates_sha256": train_meta["sha256"], "context": context}


def _load_frozen_model(spec: dict, links: dict):
    """Set fit-equivalent runtime, then load only after vendor validation."""
    from experiments.benchmark_20261019.parametric_fit import model_state_sha
    torch, ParametricUMAP, vendor = _configure_frozen_runtime(
        spec, links["fit_spec"], links["fit_binding"].get("recipe", {}))
    model = ParametricUMAP.load(str(Path(spec["model_path"]).resolve()), device="cuda")
    model.model.eval()
    state = model_state_sha(model.model)
    if links["fit"].get("trained_state_sha256") != state:
        raise ValueError("saved Parametric weights differ from the full-dose fit receipt")
    return torch, model, state, vendor


def _verified_source(spec: dict, links: dict):
    from experiments.benchmark_20261019.source_store import open_verified_store
    source = open_verified_store(links["fit_spec"]["inputs"]["source_vector_store_manifest"])
    expected = links["fit_binding"].get("source_store_identity", {}).get("source_vector_store_identity")
    if not isinstance(expected, dict) or source.identity != expected:
        source.close()
        raise ValueError("opened source identity differs from the audited fit source identity")
    return source


def run(spec_path: str) -> dict:
    spec_path = Path(spec_path).resolve()
    spec = _read_json(spec_path)
    links = preflight(spec)
    output = Path(spec["output_dir"]).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"test-inference output directory must be empty: {output}")
    from basemap.run_controller import require_active_lease
    lease = require_active_lease()
    from experiments.benchmark_20261019.gated_test_inference import authorize_and_load_test_role
    artifacts = {
        "fit_receipt": str(Path(spec["fit_receipt_path"]).resolve()),
        "fit_spec": str(Path(spec["fit_spec_path"]).resolve()),
        "fit_binding": str(Path(spec["fit_binding_path"]).resolve()),
        "model": str(Path(spec["model_path"]).resolve()),
        "train_coordinates": str(links["train_coordinates_path"]),
        "graph_receipt": str(Path(spec["graph_receipt_path"]).resolve()),
        "fuzzy_edges": str(links["edges_path"]),
        "fuzzy_receipt": str(links["edges_receipt_path"]),
    }
    # This is the first operation allowed to read the sealed selector or IDs.
    authorized = authorize_and_load_test_role(spec, purpose="inference", artifacts=artifacts)
    for name, path in (("fit_receipt", Path(spec["fit_receipt_path"])),
                       ("fit_spec", Path(spec["fit_spec_path"])),
                       ("fit_binding", Path(spec["fit_binding_path"])),
                       ("model", Path(spec["model_path"])),
                       ("graph_receipt", Path(spec["graph_receipt_path"]))):
        if _sha(path) != spec[f"{name}_sha256"]:
            raise ValueError(f"gate-bound {name} changed after authorization")
    started = __import__("time").monotonic()
    cfg = links["fit_spec"]
    from experiments.benchmark_20261019.parametric_fit import NormalizedRole, model_state_sha
    torch, model, state_before, vendor = _load_frozen_model(spec, links)
    source = _verified_source(spec, links)
    try:
        role = {"name": "test_queries", "rows": len(authorized["ids"]),
                "store_rows": str(authorized["selector_path"])}
        role_array = NormalizedRole(cfg["inputs"], role, verified_source=source)
        batch = int(spec["inference_batch_size"])
        from experiments.benchmark_20261019.gated_parametric_test_inference import _project_sorted_batches
        coords, order = _project_sorted_batches(
            role_array, model.model, output_dim=int(spec["dimension"]),
            batch_size=batch, device="cuda", check=require_active_lease)
        if (model_state_sha(model.model) != state_before
                or _sha(Path(spec["model_path"])) != spec["model_sha256"]):
            raise RuntimeError("sealed inference changed frozen Parametric weights")
        if _sha(links["train_coordinates_path"]) != links["train_coordinates_sha256"]:
            raise RuntimeError("sealed inference changed saved training coordinates")
        output.mkdir(parents=True, exist_ok=True)
        coord_path = output / "test_queries.coords.f32.npy"
        np.save(coord_path, coords.astype(np.float32, copy=False), allow_pickle=False)
        fit = links["fit"]
        receipt = {
            "schema": "benchmark-parametric-test-inference-v2", "status": "complete",
            "purpose": "inference", "dataset": spec["dataset"],
            "fit_dataset": spec["fit_dataset"],
            "method": spec["method"], "method_id": spec.get("method_id", spec["method"]),
            "recipe_id": links["fit_binding"]["recipe"]["recipe_id"],
            "dimension": int(spec["dimension"]), "training_size": int(fit["binding"]["train_rows"]),
            "training_rows": int(fit["binding"]["train_rows"]),
            "train_rows": int(fit["binding"]["train_rows"]),
            "target_updates": int(fit["target_updates"]),
            "realized_positive_lr_updates": int(fit["realized_positive_lr_updates"]),
            "test_gate": authorized["gate"],
            "test_selector_path": str(authorized["selector_path"]),
            "test_selector_sha256": _sha(authorized["selector_path"]),
            "test_ids_path": str(authorized["ids_path"]),
            "test_ids_sha256": _sha(authorized["ids_path"]),
            "source_identity": source.identity,
            "fit_receipt_path": str(Path(spec["fit_receipt_path"]).resolve()),
            "fit_receipt_sha256": spec["fit_receipt_sha256"],
            "fit_spec_path": str(Path(spec["fit_spec_path"]).resolve()),
            "fit_spec_sha256": spec["fit_spec_sha256"],
            "train_coordinates": {"path": str(links["train_coordinates_path"]),
                                  "sha256": links["train_coordinates_sha256"],
                                  "unchanged_after_inference": True},
            "model_path": str(Path(spec["model_path"]).resolve()),
            "model_sha256": spec["model_sha256"], "model_state_sha256": state_before,
            "coordinates": {"path": str(coord_path), "sha256": _sha(coord_path),
                            "shape": list(coords.shape), "dtype": "float32",
                            "bytes": coord_path.stat().st_size},
            "inference_roles": {"test_queries": {
                "coordinates": {"path": str(coord_path), "sha256": _sha(coord_path),
                                "shape": list(coords.shape), "dtype": "float32",
                                "bytes": coord_path.stat().st_size},
                "ids_path": str(authorized["ids_path"]),
                "ids_sha256": _sha(authorized["ids_path"]), "rows": len(authorized["ids"])}},
            "physical_source_read_order_sha256": hashlib.sha256(
                np.ascontiguousarray(order).view(np.uint8)).hexdigest(),
            "compute_precision": "FP32 model inference; registered model-native behavior",
            "coordinate_storage_dtype": "float32",
            "elapsed_seconds": __import__("time").monotonic() - started,
            "gpu_lease_controller_id": lease.get("controller_id"),
            "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "max_rss_bytes": int(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss * 1024),
            "full_dose_verified_before_test_role_load": True,
        }
        (output / "complete.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    finally:
        source.close()
    return receipt


def run_dev_replay(spec_path: str) -> dict:
    """Compare frozen-model inference with the fit's exposed dev coordinates."""
    from basemap.run_controller import require_active_lease
    lease = require_active_lease()
    spec_path = Path(spec_path).resolve()
    spec = _read_json(spec_path)
    links = preflight(spec)
    cfg = links["fit_spec"]
    roles = cfg.get("roles", {})
    dev = roles.get("dev_queries")
    expected_meta = links["fit"].get("inference_roles", {}).get("dev_queries", {}).get("coordinates", {})
    if not isinstance(dev, dict) or not expected_meta:
        raise ValueError("fit lacks an exposed dev role and saved dev coordinates")
    expected_path = Path(expected_meta.get("path", "")).resolve()
    if not expected_path.is_file() or _sha(expected_path) != expected_meta.get("sha256"):
        raise ValueError("saved public dev coordinates failed fit-receipt validation")
    from experiments.benchmark_20261019.parametric_fit import NormalizedRole, model_state_sha
    torch, model, state_before, vendor = _load_frozen_model(spec, links)
    source = _verified_source(spec, links)
    try:
        role_array = NormalizedRole(cfg["inputs"], {**dev, "name": "dev_queries"},
                                    verified_source=source)
        batch = int(cfg["inference_batch_size"])
        from experiments.benchmark_20261019.gated_parametric_test_inference import _project_sorted_batches
        coords, order = _project_sorted_batches(
            role_array, model.model, output_dim=int(spec["dimension"]),
            batch_size=batch, device="cuda", check=require_active_lease)
        expected = np.load(expected_path, mmap_mode="r", allow_pickle=False)
        if coords.shape != expected.shape or not np.array_equal(coords, np.asarray(expected)):
            raise RuntimeError("public dev replay differs from saved fit coordinates byte-for-byte")
        state_after = model_state_sha(model.model)
        if state_after != state_before or state_after != links["fit"].get("trained_state_sha256"):
            raise RuntimeError("public dev replay changed frozen model weights")
        receipt = {
            "schema": "benchmark-parametric-dev-replay-v1", "status": "passed",
            "dataset": spec["dataset"], "method": spec["method"],
            "fit_dataset": spec["fit_dataset"],
            "training_rows": int(links["fit_binding"]["train_rows"]),
            "role": "dev_queries", "rows": int(coords.shape[0]),
            "coordinates_path": str(expected_path), "coordinates_sha256": _sha(expected_path),
            "model_path": str(Path(spec["model_path"]).resolve()),
            "model_sha256": spec["model_sha256"], "model_state_sha256": state_before,
            "source_identity": source.identity,
            "physical_source_read_order_sha256": hashlib.sha256(
                np.ascontiguousarray(order).view(np.uint8)).hexdigest(),
            "fit_runtime": {"torch_threads": torch.get_num_threads(),
                            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                            "inference_batch_size": batch,
                            "umap_vendor_site": str(vendor),
                            "umap_vendor_site_sha256": links["fit_spec"]["umap_vendor_site_sha256"]},
            "byte_exact_match": True,
            "gpu_lease_controller_id": lease.get("controller_id"),
            "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }
        out = Path(spec["dev_replay_output"]).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        return receipt
    finally:
        source.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    parser.add_argument("--preflight-only", action="store_true",
                        help="validate public fit links without opening sealed roles")
    parser.add_argument("--dev-replay", action="store_true",
                        help="replay only exposed dev queries and compare saved coordinates")
    args = parser.parse_args()
    spec = _read_json(Path(args.spec).resolve())
    if args.preflight_only:
        result = preflight(spec)
        print(json.dumps({"status": "preflight_passed", "method": spec["method"],
                          "training_size": result["context"]["training_size"]}, sort_keys=True))
        return 0
    if args.dev_replay:
        result = run_dev_replay(args.spec)
        print(json.dumps({k: result.get(k) for k in
                          ("status", "method", "training_rows", "rows", "byte_exact_match")}, sort_keys=True))
        return 0 if result.get("status") == "passed" else 1
    result = run(args.spec)
    print(json.dumps({k: result.get(k) for k in
                      ("status", "method", "training_size", "elapsed_seconds")}, sort_keys=True))
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
