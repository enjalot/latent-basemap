"""Inference-only sealed-test adapter for a frozen ParametricUMAP model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from experiments.benchmark_20261019.gated_test_inference import authorize_and_load_test_role  # noqa: E402
from experiments.benchmark_20261019.parametric_fit import (  # noqa: E402
    NormalizedRole, directory_sha, model_state_sha, sha, write,
)


def _project_sorted_batches(role_array, model, *, output_dim: int,
                            batch_size: int, device, check=lambda: None):
    """Read by physical selector order, then restore manifest role order."""
    import torch

    count = len(role_array)
    order = (np.argsort(role_array.selector, kind="stable")
             if role_array.selector is not None else np.arange(count, dtype=np.int64))
    coords = np.empty((count, int(output_dim)), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for begin in range(0, count, batch_size):
            end = min(begin + batch_size, count)
            role_rows = order[begin:end]
            chunk = torch.from_numpy(np.asarray(role_array[role_rows], dtype=np.float32)).to(device)
            projected = model(chunk).float().cpu().numpy()
            if not np.isfinite(projected).all():
                raise ValueError("Parametric test inference produced nonfinite coordinates")
            coords[role_rows] = projected
            check()
    return coords, order


def run(spec_path: str) -> dict:
    from basemap.run_controller import require_active_lease

    lease = require_active_lease()
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    out = Path(spec["output_dir"]).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"test-inference output directory must be empty: {out}")
    started = time.monotonic()
    fit_receipt_path = Path(spec["fit_receipt_path"]).resolve()
    fit_spec_path = Path(spec["fit_spec_path"]).resolve()
    fit_binding_path = Path(spec["fit_binding_path"]).resolve()
    model_path = Path(spec["model_path"]).resolve()
    graph_receipt_path = Path(spec["graph_receipt_path"]).resolve()
    fit_spec = json.loads(fit_spec_path.read_text())
    edges_path = Path(fit_spec["edges_path"]).resolve()
    edges_receipt_path = Path(fit_spec["edges_receipt_path"]).resolve()
    artifacts = {"fit_receipt": str(fit_receipt_path), "fit_spec": str(fit_spec_path),
                 "fit_binding": str(fit_binding_path),
                 "model": str(model_path), "graph_receipt": str(graph_receipt_path),
                 "fuzzy_edges": str(edges_path),
                 "fuzzy_receipt": str(edges_receipt_path)}

    # This gate is verified before either test role array or source vectors are
    # opened. It is a separate runner, so ordinary fit entrypoints stay closed.
    authorized = authorize_and_load_test_role(spec, purpose="inference", artifacts=artifacts)
    for path, key in ((fit_receipt_path, "fit_receipt_sha256"),
                      (fit_spec_path, "fit_spec_sha256"),
                      (fit_binding_path, "fit_binding_sha256"),
                      (model_path, "model_sha256"),
                      (graph_receipt_path, "graph_receipt_sha256"),
                      (edges_path, "fuzzy_edges_sha256"),
                      (edges_receipt_path, "fuzzy_receipt_sha256")):
        if sha(path) != spec[key]:
            raise ValueError(f"gate-bound frozen artifact changed: {path}")
    fit_receipt = json.loads(fit_receipt_path.read_text())
    fit_spec = json.loads(fit_spec_path.read_text())
    fit_binding = json.loads(fit_binding_path.read_text())
    if fit_receipt.get("status") != "complete":
        raise ValueError("sealed inference requires a completed ParametricUMAP fit")
    if (Path(fit_receipt.get("model_path", "")).resolve() != model_path
            or fit_receipt.get("model_sha256") != spec["model_sha256"]):
        raise ValueError("Parametric completed fit receipt points to a different saved model")
    if fit_receipt.get("binding") != fit_binding:
        raise ValueError("fit receipt and immutable fit binding differ")
    if fit_receipt.get("binding_sha256") != hashlib.sha256(
            json.dumps(fit_binding, sort_keys=True, separators=(",", ":")).encode()).hexdigest():
        raise ValueError("fit binding content hash mismatch")
    if (fit_binding.get("edges_path") != str(edges_path)
            or fit_binding.get("edges_sha256") != sha(edges_path)
            or fit_binding.get("edges_receipt_sha256") != sha(edges_receipt_path)):
        raise ValueError("fit fuzzy-graph inputs differ from the immutable fit binding")
    fuzzy_receipt = json.loads(edges_receipt_path.read_text())
    if fuzzy_receipt.get("graph_receipt_sha256") != sha(graph_receipt_path):
        raise ValueError("qualified source graph differs from the fuzzy graph used at fit")
    if (fit_binding.get("role_manifest_id") != spec["role_manifest_id"]
            or fit_binding.get("role_manifest_sha256") != spec["role_manifest_sha256"]):
        raise ValueError("test role manifest differs from the frozen ParametricUMAP fit")
    recipe = fit_binding.get("recipe", {})
    expected_context = {"method": recipe.get("recipe_id"),
                        "training_size": int(fit_binding["train_rows"])}
    if spec.get("test_gate_context") != expected_context or not expected_context["method"]:
        raise ValueError("test gate context does not match the registered frozen recipe")
    if int(fit_receipt.get("realized_positive_lr_updates", -1)) != int(fit_receipt.get("target_updates", -2)):
        raise ValueError("Parametric fit did not complete its registered update horizon")
    graph = json.loads(graph_receipt_path.read_text())
    if (graph.get("status") != "complete"
            or not graph.get("exact_sample_audit", {}).get("gate", {}).get("passed")):
        raise ValueError("frozen ParametricUMAP graph is not qualified")

    import torch
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    from experiments.benchmark_20261019.source_store import open_verified_store

    vendor = Path(fit_spec["umap_vendor_site"]).resolve()
    if directory_sha(vendor) != fit_spec["umap_vendor_site_sha256"]:
        raise ValueError("vendored UMAP 0.6.0 package changed after fit")
    sys.path.insert(0, str(vendor))
    inputs = fit_spec["inputs"]
    source_spec = inputs.get("source_vector_store_manifest")
    if source_spec is None:
        raise ValueError("sealed ParametricUMAP inference requires the verified source-store contract")
    verified_source = open_verified_store(source_spec)
    role = {"name": "test_queries", "rows": len(authorized["ids"]),
            "store_rows": str(authorized["selector_path"])}
    role_array = NormalizedRole(inputs, role, verified_source=verified_source)
    try:
        model = ParametricUMAP.load(str(model_path), device="cuda")
        model.model.eval()
        state_before = model_state_sha(model.model)
        if fit_receipt.get("trained_state_sha256") != state_before:
            raise ValueError("Parametric saved weights differ from the completed fit receipt")
        ids = authorized["ids"]
        registered_batch = int(fit_spec.get("inference_batch_size", -1))
        batch_size = int(spec.get("inference_batch_size", registered_batch))
        if registered_batch <= 0 or batch_size != registered_batch:
            raise ValueError("Parametric inference batch size differs from the frozen fit recipe")
        coords, order = _project_sorted_batches(role_array, model.model,
                                                output_dim=int(fit_binding["dimension"]),
                                                batch_size=batch_size, device="cuda",
                                                check=require_active_lease)
        if model_state_sha(model.model) != state_before or sha(model_path) != spec["model_sha256"]:
            raise RuntimeError("sealed ParametricUMAP inference changed frozen weights")
        out.mkdir(parents=True, exist_ok=True)
        coord_path = out / "test_queries.coords.f32.npy"
        np.save(coord_path, coords.astype(np.float32, copy=False), allow_pickle=False)
        receipt = {
            "status": "complete", "purpose": "inference", "dataset": spec["dataset"],
            "recipe_id": recipe["recipe_id"],
            "method": spec.get("method", recipe["recipe_id"]),
            "method_id": spec.get("method_id", spec.get("method", recipe["recipe_id"])),
            "dimension": int(fit_binding["dimension"]),
            "training_size": fit_binding["train_rows"],
            "training_rows": fit_binding["train_rows"], "train_rows": fit_binding["train_rows"],
            "realized_positive_lr_updates": fit_receipt["realized_positive_lr_updates"],
            "test_gate": authorized["gate"],
            "test_selector_path": str(authorized["selector_path"]),
            "test_selector_sha256": sha(authorized["selector_path"]),
            "test_ids_path": str(authorized["ids_path"]),
            "test_ids_sha256": sha(authorized["ids_path"]),
            "source_identity": verified_source.identity,
            "model_path": str(model_path), "model_sha256": spec["model_sha256"],
            "model_state_sha256": state_before,
            "coordinates": {"path": str(coord_path), "sha256": sha(coord_path),
                            "shape": list(coords.shape), "dtype": "float32",
                            "bytes": coord_path.stat().st_size},
            "inference_roles": {"test_queries": {
                "coordinates": {"path": str(coord_path), "sha256": sha(coord_path),
                                "shape": list(coords.shape), "dtype": "float32",
                                "bytes": coord_path.stat().st_size},
                "ids_path": str(authorized["ids_path"]),
                "ids_sha256": sha(authorized["ids_path"]),
                "rows": len(ids),
            }},
            "physical_source_read_order_sha256": hashlib.sha256(
                np.ascontiguousarray(order).view(np.uint8)).hexdigest(),
            "compute_precision": "model-native FP32 inference, matching registered ParametricUMAP path",
            "coordinate_storage_dtype": "float32",
            "elapsed_seconds": time.monotonic() - started,
            "gpu_lease_controller_id": lease.get("controller_id"),
            "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
        }
        write(out / "complete.json", receipt)
        return receipt
    finally:
        verified_source.close()


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} SPEC.json")
    result = run(sys.argv[1])
    print(json.dumps({key: result.get(key) for key in
                      ("status", "dataset", "recipe_id", "training_size", "elapsed_seconds")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
