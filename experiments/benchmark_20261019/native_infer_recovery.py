"""Recover inference outputs from a fully trained native fit without retraining.

This path is intentionally separate from ``native_fit.py``: it accepts only a
model/checkpoint pair whose saved binding proves the complete declared dose,
then writes a new completion receipt and coordinates into a fresh directory.
The original failed fit receipt and any partial coordinates remain untouched.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temp, path)


def _sha_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def run(spec_path: str) -> dict[str, object]:
    from basemap.run_controller import require_active_lease
    lease = require_active_lease()
    spec_file = Path(spec_path).resolve()
    spec = json.loads(spec_file.read_text())
    started = time.monotonic()
    output = Path(spec["recovery_output_dir"]).resolve()
    receipt_path = output / "complete.json"
    from experiments.benchmark_20261019.native_fit import (
        _load_matrix, _ordered_selector_rows, _physical_read_order,
        _role_identity, _role_rows, array_content_sha, audit_spec_contract,
        normalized, sha_file, stable_sha, updates_for,
        validate_graph_role_binding,
    )

    try:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"recovery output must be empty: {output}")
        audit = audit_spec_contract(spec)
        fit_dir = Path(spec["fit_output_dir"]).resolve()
        binding_path = fit_dir / "fit_binding.json"
        model_path = fit_dir / "model.pt"
        checkpoint_path = fit_dir / "checkpoint.pt"
        failed_receipt_path = fit_dir / "fit_receipt.json"
        for path in (binding_path, model_path, checkpoint_path, failed_receipt_path):
            if not path.is_file():
                raise FileNotFoundError(f"required completed-fit artifact is missing: {path}")
        failed_receipt = json.loads(failed_receipt_path.read_text())
        if failed_receipt.get("status") != "failed":
            raise ValueError("recovery requires the preserved failed inference receipt")
        if sha_file(failed_receipt_path) != spec.get("expected_failed_fit_receipt_sha256"):
            raise ValueError("preserved failed-fit receipt changed after recovery was prepared")

        binding = json.loads(binding_path.read_text())
        binding_sha = stable_sha(binding)
        if binding.get("role_manifest_id") != spec.get("role_manifest_id"):
            raise ValueError("trained model binding belongs to a different role manifest")
        if binding.get("role_manifest_sha256") != spec.get("role_manifest_sha256"):
            raise ValueError("trained model binding belongs to a different role manifest file")
        if binding.get("audited_role_contract") != audit:
            raise ValueError("current role/source audit differs from the trained model binding")

        dimension = int(spec["dimension"])
        n = int(spec["roles"]["train"]["rows"])
        target_updates = int(spec.get("updates", updates_for(n)))
        if target_updates != updates_for(n) or binding.get("updates") != target_updates:
            raise ValueError("trained model does not match the exact row-scaled full dose")
        if binding.get("dimension") != dimension or binding.get("rows") != n:
            raise ValueError("trained model rows or output dimension differ from recovery spec")

        graph_dir = Path(spec["graph"]["directory"]).resolve()
        graph_receipt_path = graph_dir / "graph_receipt.json"
        graph_receipt = json.loads(graph_receipt_path.read_text())
        graph_path = graph_dir / "knn_indices.npy"
        validate_graph_role_binding(
            graph_receipt, role_manifest_id=spec["role_manifest_id"],
            train_ids_manifest_sha256=audit["role_id_manifest_sha256"]["train"],
            train_store_rows_manifest_sha256=audit["role_store_rows_manifest_sha256"].get("train"))
        if (binding.get("graph_receipt_sha256") != sha_file(graph_receipt_path)
                or binding.get("graph_indices_sha256") != sha_file(graph_path)):
            raise ValueError("qualified graph changed after the trained model was saved")

        train_ids = _role_identity(spec, "train", n)
        inference_ids = {name: _role_identity(spec, name, int(role["rows"]))
                         for name, role in spec["roles"].items() if name != "train"}
        if binding.get("train_role") != train_ids:
            raise ValueError("train stable-ID identity differs from the saved model")
        if binding.get("inference_roles") != inference_ids:
            raise ValueError("inference role ID identities differ from the saved model")

        import torch
        sys.path.insert(0, str(HERE.parent / "openalex"))
        import native

        model_payload = torch.load(model_path, map_location="cpu", weights_only=False)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if (sha_file(model_path) != spec.get("expected_model_file_sha256")
                or sha_file(checkpoint_path) != spec.get("expected_checkpoint_file_sha256")):
            raise ValueError("trained model or terminal checkpoint file changed after recovery was prepared")
        if (model_payload.get("binding") != binding
                or model_payload.get("binding_sha256") != binding_sha
                or checkpoint.get("binding_sha256") != binding_sha):
            raise ValueError("saved model/checkpoint does not match the immutable fit binding")
        if (int(model_payload.get("successful_updates", -1)) != target_updates
                or int(checkpoint.get("successful_updates", -1)) != target_updates):
            raise ValueError("model and checkpoint do not prove the full successful update dose")
        model_state = model_payload.get("model")
        checkpoint_state = checkpoint.get("model")
        if not isinstance(model_state, dict) or not isinstance(checkpoint_state, dict):
            raise ValueError("saved model and training checkpoint must contain state dictionaries")
        if (set(model_state) != set(checkpoint_state)
                or any(not torch.equal(model_state[k], checkpoint_state[k]) for k in model_state)):
            raise ValueError("saved fit model differs from the terminal training checkpoint")

        torch.set_num_threads(int(spec.get("torch_threads", 4)))
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(float(spec.get("memory_fraction", .78)))
        model = native.make_model(dimension, seed=int(binding["model_seed"]))
        model.load_state_dict(model_state)
        model.eval().cuda()
        state_sha = native.state_hash(model)
        if state_sha != spec.get("expected_model_state_sha256"):
            raise ValueError("trained model state differs from recovery spec witness")
        model_sha_before = sha_file(model_path)

        output.mkdir(parents=True, exist_ok=True)
        inference = {}
        batch_size = int(spec.get("inference_batch_size", 8192))
        for role_name, role in spec["roles"].items():
            count = int(role["rows"])
            role_rows = _role_rows(role, count)
            if role_name == "train" and "train_vectors" in spec["inputs"]:
                read_order = np.arange(count, dtype=np.int64)
                processing = "canonical gathered training order"
            else:
                read_order = _physical_read_order(role_rows, count)
                processing = ("stable physical source-row order; outputs scattered to manifest role order"
                              if role_rows is not None else "canonical vector order")
            ordered_rows = _ordered_selector_rows(role_rows, read_order)
            coords_path = output / "coords" / f"{role_name}.npy"
            coords_path.parent.mkdir(parents=True, exist_ok=True)
            coords = np.lib.format.open_memmap(coords_path, mode="w+", dtype="<f4",
                                               shape=(count, dimension))
            started_projection = time.monotonic()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                for begin in range(0, count, batch_size):
                    end = min(begin + batch_size, count)
                    read_indices = read_order[begin:end]
                    block = normalized(_load_matrix(spec, role_name, ordered_rows, begin, end))
                    z = model(torch.from_numpy(block).cuda()).float().cpu().numpy()
                    if not np.isfinite(z).all():
                        raise ValueError(f"nonfinite coordinates in {role_name}")
                    coords[read_indices] = z
                    require_active_lease()
            coords.flush()
            identity = _role_identity(spec, role_name, count)
            inference[role_name] = {
                **identity,
                "coordinates": {"path": str(coords_path), "sha256": sha_file(coords_path),
                                "shape": list(coords.shape), "dtype": "float32",
                                "bytes": coords_path.stat().st_size},
                "projection_seconds": time.monotonic() - started_projection,
                "queries_per_second": count / max(time.monotonic() - started_projection, 1e-9),
                "selector_processing_order": processing,
                "read_order_sha256": array_content_sha(read_order),
                "compute_precision": "CUDA FP16 autocast, matching original native inference",
                "coordinate_storage_dtype": "float32",
            }

        torch.cuda.synchronize()
        state_sha_after = native.state_hash(model)
        model_sha_after = sha_file(model_path)
        if state_sha_after != state_sha or model_sha_after != model_sha_before:
            raise RuntimeError("inference recovery changed the frozen trained model")
        result = {
            **binding, "binding_sha256": binding_sha,
            "status": "complete", "completion_kind": "trained fit inference recovery",
            "successful_updates": target_updates, "target_updates": target_updates,
            "fit_seconds": float(json.loads((fit_dir / "progress.json").read_text()).get("fit_seconds", 0)),
            "checkpoint_replay_validation": "model and terminal checkpoint tensor state matched before inference recovery",
            "model_path": str(model_path), "model_sha256_before": model_sha_before,
            "model_sha256_after": model_sha_after,
            "model_state_sha256_before": state_sha,
            "model_state_sha256_after": state_sha_after,
            "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": sha_file(checkpoint_path),
            "source_failed_fit_receipt": {"path": str(failed_receipt_path),
                                           "sha256": sha_file(failed_receipt_path),
                                           "error": failed_receipt.get("error")},
            "inference_roles": inference,
            "gpu_lease_controller_id": lease.get("controller_id"),
            "recovery_code_sha256": sha_file(Path(__file__)),
            "elapsed_seconds": time.monotonic() - started,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
            "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }
        _write(receipt_path, result)
        return result
    except BaseException as exc:
        result = {"status": "failed", "error": repr(exc),
                  "traceback": traceback.format_exc(),
                  "elapsed_seconds": time.monotonic() - started}
        _write(receipt_path, result)
        return result


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.executable} {Path(__file__).name} SPEC.json", file=sys.stderr)
        return 2
    result = run(sys.argv[1])
    print(json.dumps({k: result.get(k) for k in
                      ("status", "successful_updates", "target_updates", "elapsed_seconds", "error")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())

