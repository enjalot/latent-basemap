"""Audit actual epoch-boundary checkpoint resume against an uninterrupted fit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from parametric_fit import (  # noqa: E402
    _safe_roles, directory_sha, model_state_sha, sha, write,
)


def run(spec_path: str) -> dict:
    spec_file = Path(spec_path).resolve()
    spec = json.loads(spec_file.read_text())
    output = Path(spec["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "replay_receipt.json"
    started = time.monotonic()
    try:
        from basemap.run_controller import require_active_lease
        lease = require_active_lease()
        vendor_site = Path(spec["umap_vendor_site"]).resolve()
        if directory_sha(vendor_site) != spec["umap_vendor_site_sha256"]:
            raise ValueError("vendored UMAP 0.6 site-package tree changed")
        sys.path.insert(0, str(vendor_site))
        import torch
        from basemap.pumap.parametric_umap.core import ParametricUMAP
        from native_fit import audit_spec_contract

        fit_receipt_path = Path(spec["fit_receipt_path"]).resolve()
        if sha(fit_receipt_path) != spec["fit_receipt_sha256"]:
            raise ValueError("original fit receipt SHA changed")
        fit_receipt = json.loads(fit_receipt_path.read_text())
        if fit_receipt.get("status") != "complete":
            raise ValueError("original uninterrupted fit is not complete")
        original_binding = fit_receipt["binding"]
        original_spec_path = Path(spec["fit_spec_path"]).resolve()
        if sha(original_spec_path) != spec["fit_spec_sha256"]:
            raise ValueError("original fit spec changed")
        fit_spec = json.loads(original_spec_path.read_text())
        if fit_receipt.get("binding_sha256") != spec["binding_sha256"]:
            raise ValueError("original fit binding SHA changed")
        if original_binding.get("runner_source_sha256") != spec["runner_source_sha256"]:
            raise ValueError("original runner source SHA not explicitly bound")
        if original_binding.get("core_source_sha256") != sha(REPO / "basemap/pumap/parametric_umap/core.py"):
            raise ValueError("core training implementation changed since original fit")
        if (sha(Path(fit_spec["edges_path"])) != original_binding["edges_sha256"]
                or sha(Path(fit_spec["edges_receipt_path"])) != original_binding["edges_receipt_sha256"]):
            raise ValueError("original fuzzy edge input changed")
        role_contract = audit_spec_contract(fit_spec)
        if role_contract != original_binding["source_store_identity"]:
            raise ValueError("role/source identity changed since original fit")
        roles = _safe_roles(fit_spec, json.loads(Path(fit_spec["role_manifest_path"]).read_text()))
        train = roles["train"]
        recipe = original_binding["recipe"]
        kwargs = original_binding["constructor"]
        target = int(fit_receipt["target_updates"])
        if target != int(recipe["horizon_updates"]):
            raise ValueError("original fit receipt has an inconsistent target horizon")

        checkpoint = Path(spec["resume_checkpoint"]).resolve()
        if sha(checkpoint) != spec["resume_checkpoint_sha256"]:
            raise ValueError("resume checkpoint changed")
        import torch as _torch
        _torch.set_num_threads(int(spec.get("torch_threads", 4)))
        _torch.use_deterministic_algorithms(True)
        _torch.backends.cuda.matmul.allow_tf32 = False
        _torch.backends.cudnn.allow_tf32 = False
        _torch.cuda.set_per_process_memory_fraction(float(spec.get("memory_fraction", .75)))
        _torch.manual_seed(int(recipe["seed"]))
        _torch.cuda.manual_seed_all(int(recipe["seed"]))
        model = ParametricUMAP(**kwargs)
        checkpoint_dir = output / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        resumed_started = time.monotonic()
        model.fit(train, precomputed_edges_path=fit_spec["edges_path"],
                  random_state=int(recipe["seed"]),
                  checkpoint_every_epochs=1, checkpoint_dir=str(checkpoint_dir),
                  resume_from=str(checkpoint), verbose=False)
        resumed_seconds = time.monotonic() - resumed_started
        stats = getattr(model, "_train_stats", None)
        if not isinstance(stats, dict) or "positive_lr_optimizer_steps" not in stats:
            raise RuntimeError("resumed trainer omitted successful-update counter")
        updates = int(stats["positive_lr_optimizer_steps"])
        if updates != target:
            raise RuntimeError(f"resumed successful updates {updates} != target {target}")
        final_state_sha = model_state_sha(model.model)
        expected_state_sha = fit_receipt["trained_state_sha256"]
        if final_state_sha != expected_state_sha:
            raise AssertionError("resumed final model weights differ from uninterrupted fit")

        model.model.eval()
        inference_checks = {}
        inference_batch_size = int(fit_spec.get("inference_batch_size", 8192))
        with _torch.inference_mode():
            for role_name in ("train", "dev_queries", "ref_heldout"):
                if role_name not in roles or role_name not in fit_receipt["inference_roles"]:
                    continue
                requested = min(int(spec.get("projection_check_rows", 32)), len(roles[role_name]))
                # Match the original inference batch shape: cuDNN/GEMM may
                # select a different kernel for a smaller diagnostic batch.
                n = min(((requested + inference_batch_size - 1) // inference_batch_size)
                        * inference_batch_size, len(roles[role_name]))
                x = _torch.from_numpy(np.asarray(roles[role_name][:n], dtype=np.float32)).cuda()
                actual = model.model(x).float().cpu().numpy()
                coords_path = Path(fit_receipt["inference_roles"][role_name]["coordinates"]["path"])
                expected = np.load(coords_path, mmap_mode="r", allow_pickle=False)[:n]
                exact = np.array_equal(actual, expected)
                if not exact:
                    raise AssertionError(f"resumed projection differs for {role_name}")
                inference_checks[role_name] = {"rows": n, "bitwise_equal": True,
                                               "original_coordinates_sha256": sha(coords_path)}
        torch.cuda.synchronize()
        result = {
            "status": "complete", "dataset": fit_receipt["dataset"],
            "fit_receipt_path": str(fit_receipt_path),
            "fit_receipt_sha256": spec["fit_receipt_sha256"],
            "binding_sha256": spec["binding_sha256"],
            "resume_checkpoint": str(checkpoint),
            "resume_checkpoint_sha256": spec["resume_checkpoint_sha256"],
            "resume_checkpoint_global_step": int(spec["checkpoint_global_step"]),
            "target_successful_updates": target,
            "resumed_successful_updates": updates,
            "resumed_fit_seconds": resumed_seconds,
            "successful_update_counter_matches": True,
            "final_state_bitwise_equal": True,
            "final_state_sha256": final_state_sha,
            "uninterrupted_state_sha256": expected_state_sha,
            "projection_checks": inference_checks,
            "max_rss_bytes": int(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss * 1024),
            "torch_peak_allocated_bytes": int(_torch.cuda.max_memory_allocated()),
            "torch_peak_reserved_bytes": int(_torch.cuda.max_memory_reserved()),
            "gpu_lease_controller_id": lease.get("controller_id"),
            "elapsed_seconds": time.monotonic() - started,
        }
        write(receipt_path, result)
        return result
    except BaseException as exc:
        result = {"status": "failed", "error": repr(exc),
                  "traceback": traceback.format_exc(),
                  "elapsed_seconds": time.monotonic() - started}
        write(receipt_path, result)
        return result


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.executable} {Path(__file__).name} SPEC.json", file=sys.stderr)
        return 2
    result = run(sys.argv[1])
    print(json.dumps({k: result.get(k) for k in
                      ("status", "resumed_successful_updates", "target_successful_updates",
                       "resumed_fit_seconds", "error")}, sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
