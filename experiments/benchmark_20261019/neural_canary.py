"""Lease-guarded synthetic OpenAlex-native 2D/3D training canary.

This exercises the established loss, sampler, optimizer, scaler, model and
inference preprocessing. The short update count is a systems canary only and
must never be reported as a fitted benchmark baseline.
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

import numpy as np

os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def _normalized_f16(values: np.ndarray) -> np.ndarray:
    # Match experiments/openalex/train.py exactly: source -> CPU fp32 L2 norm -> fp16.
    x = np.array(values, dtype=np.float32, copy=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite neural input after source normalization")
    return x.astype(np.float16)


def run(spec_path: str) -> dict[str, object]:
    # Validate lease before importing torch or the established CUDA model module.
    from basemap.run_controller import require_active_lease
    lease = require_active_lease()

    import torch
    sys.path.insert(0, str(HERE.parent / "openalex"))
    import native

    spec_file = Path(spec_path).resolve()
    spec = json.loads(spec_file.read_text())
    output = Path(spec["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    receipt_path = output / "canary_receipt.json"
    try:
        if spec.get("canary_only") is not True:
            raise ValueError("neural canary spec must declare canary_only=true")
        source_path = Path(spec["inputs"]["source_vectors"]).resolve()
        source_ids_path = Path(spec["inputs"]["source_ids"]).resolve()
        source_manifest_path = Path(spec["inputs"]["source_manifest"]).resolve()
        source_manifest = json.loads(source_manifest_path.read_text())
        graph_dir = Path(spec["inputs"]["graph_dir"]).resolve()
        graph_receipt_path = graph_dir / "graph_receipt.json"
        graph_receipt = json.loads(graph_receipt_path.read_text())
        if graph_receipt.get("status") != "complete":
            raise ValueError("a passing synthetic graph qualification is required")
        graph_path = graph_dir / "knn_indices.npy"
        source = np.load(source_path, mmap_mode="r", allow_pickle=False)
        source_ids = np.load(source_ids_path, mmap_mode="r", allow_pickle=False)
        neighbors_np = np.load(graph_path, mmap_mode="r", allow_pickle=False)
        if source.shape != (4096, native.CONFIG["input_dim"]) or source.dtype != np.float16:
            raise ValueError(f"expected synthetic float16 source (4096,768), got {source.shape}/{source.dtype}")
        if neighbors_np.shape != (len(source), 15):
            raise ValueError("synthetic k=15 graph has the wrong shape")
        if source_ids.shape != (len(source),) or source_ids.dtype != np.int64:
            raise ValueError("source IDs must be ordered int64 IDs aligned to vectors")
        expected_graph_sha = graph_receipt["artifacts"]["knn_indices.npy"]["sha256"]
        if _sha(graph_path) != expected_graph_sha:
            raise ValueError("synthetic graph changed after qualification")

        updates = int(spec["updates"])
        if updates < 1 or updates > 128:
            raise ValueError("canary update count must be between 1 and 128")
        query_count = int(spec.get("query_count", 128))
        if query_count < 1:
            raise ValueError("query_count must be positive")
        binding = {
            "schema": "synthetic-openalex-native-canary-v1",
            "canary_only": True,
            "benchmark_fit_eligible": False,
            "source_sha256": _sha(source_path),
            "source_manifest_id": source_manifest.get("schema"),
            "source_manifest_sha256": _sha(source_manifest_path),
            "source_ids_sha256": _sha(source_ids_path),
            "graph_receipt_sha256": _sha(graph_receipt_path),
            "graph_indices_sha256": _sha(graph_path),
            "graph_identity": graph_receipt.get("role_identity") or {
                "dataset": graph_receipt.get("dataset"), "rows": graph_receipt.get("rows"),
                "k": graph_receipt.get("k"), "source_manifest_id": graph_receipt.get("source_manifest_id")},
            "rows": len(source), "input_dim": source.shape[1], "updates": updates,
            "query_count": query_count, "dimensions": [2, 3],
            "model_seed": int(spec.get("model_seed", 20261014)),
            "sampler_seed": int(spec.get("sampler_seed", 2026101401)),
            "recipe": native.CONFIG, "batch_size": native.BATCH,
            "positive_pairs": native.POSITIVES,
            "source_normalization": "float16 source -> CPU float32 L2 normalize -> float16 model input",
            "training_code_sha256": _sha(Path(native.__file__)),
            "model_code_sha256": _sha(REPO / "basemap/pumap/parametric_umap/models/mlp.py"),
            "runner_code_sha256": _sha(Path(__file__)),
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "determinism": "deterministic torch algorithms; TF32 disabled; cuBLAS :4096:8",
        }
        binding_sha = hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        existing = output / "canary_binding.json"
        if existing.exists() and json.loads(existing.read_text()) != binding:
            raise ValueError("refusing to resume canary under changed input/code/recipe")
        if not existing.exists():
            _json(existing, binding)

        torch.set_num_threads(int(spec.get("torch_threads", 2)))
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(float(spec.get("memory_fraction", .35)))
        torch.cuda.reset_peak_memory_stats()
        vectors_np = _normalized_f16(source)
        vectors = torch.from_numpy(vectors_np).cuda()
        neighbors = torch.from_numpy(np.asarray(neighbors_np, dtype=np.int32)).cuda()
        query_seed = int(spec.get("query_seed", 20261019))
        query_rng = np.random.default_rng(query_seed)
        raw_queries = query_rng.standard_normal((query_count, source.shape[1])).astype(np.float16)
        queries = torch.from_numpy(_normalized_f16(raw_queries)).cuda()
        query_ids = (np.arange(query_count, dtype=np.int64) + int(spec.get("query_id_start", 1_000_000_000)))
        train_ids = np.asarray(source_ids, dtype=np.int64)

        roles: dict[str, object] = {}
        for dimension in (2, 3):
            require_active_lease()
            dim_dir = output / f"native-{dimension}d"
            dim_dir.mkdir(exist_ok=True)
            checkpoint_path = dim_dir / "checkpoint.pt"
            model_path = dim_dir / "model.pt"
            torch.manual_seed(binding["model_seed"])
            model = native.make_model(dimension, seed=binding["model_seed"])
            optimizer = native.optimizer_for(model)
            scaler = torch.amp.GradScaler("cuda", init_scale=1024)
            generator = torch.Generator(device="cuda").manual_seed(binding["sampler_seed"])
            successful, overflow_retries, prior_fit_seconds = 0, 0, 0.0
            if checkpoint_path.exists():
                saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                if saved.get("binding_sha256") != binding_sha:
                    raise ValueError(f"{dimension}D checkpoint binding mismatch")
                model.load_state_dict(saved["model"])
                optimizer.load_state_dict(saved["optimizer"])
                scaler.load_state_dict(saved["scaler"])
                generator.set_state(saved["sampler_generator"])
                torch.set_rng_state(saved["cpu_rng"])
                torch.cuda.set_rng_state_all(saved["cuda_rng"])
                successful = int(saved["successful_updates"])
                overflow_retries = int(saved["overflow_retries"])
                prior_fit_seconds = float(saved["fit_seconds"])
            if successful > updates:
                raise ValueError(f"{dimension}D checkpoint exceeds canary update target")
            fit_started = time.monotonic()

            def checkpoint() -> None:
                torch.cuda.synchronize()
                temp = checkpoint_path.with_suffix(".pt.tmp")
                torch.save({"binding_sha256": binding_sha, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                            "sampler_generator": generator.get_state(), "cpu_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state_all(),
                            "successful_updates": successful, "overflow_retries": overflow_retries,
                            "fit_seconds": prior_fit_seconds + time.monotonic() - fit_started}, temp)
                with temp.open("rb") as f:
                    os.fsync(f.fileno())
                temp.replace(checkpoint_path)

            while successful < updates:
                sample = native.sample(neighbors, generator)
                stats = native.step(model, optimizer, scaler, vectors, sample)
                successful += 1
                overflow_retries += stats["overflow_retries"]
                if successful % int(spec.get("checkpoint_interval", 8)) == 0 or successful == updates:
                    checkpoint()
                    require_active_lease()
            fit_seconds = prior_fit_seconds + time.monotonic() - fit_started
            model.eval()
            states_cpu = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            torch.save({"binding": binding, "binding_sha256": binding_sha,
                        "dimension": dimension, "successful_updates": successful,
                        "model": states_cpu}, model_path)

            coord_dir = dim_dir / "coords"
            coord_dir.mkdir(exist_ok=True)
            projection_started = time.monotonic()
            role_artifacts = {}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                for role, data, ids in (("train", vectors, train_ids), ("dev_queries", queries, query_ids)):
                    coords_path = coord_dir / f"{role}.npy"
                    coords = np.lib.format.open_memmap(coords_path, mode="w+", dtype="<f4",
                                                       shape=(len(data), dimension))
                    for begin in range(0, len(data), int(spec.get("inference_batch_size", 1024))):
                        end = min(begin + int(spec.get("inference_batch_size", 1024)), len(data))
                        z = model(data[begin:end]).float().cpu().numpy()
                        if not np.isfinite(z).all():
                            raise ValueError(f"nonfinite {dimension}D {role} inference")
                        coords[begin:end] = z
                        require_active_lease()
                    coords.flush()
                    id_path = coord_dir / f"{role}_ids.npy"
                    np.save(id_path, ids, allow_pickle=False)
                    role_artifacts[role] = {
                        "coordinates": {"path": str(coords_path), "sha256": _sha(coords_path),
                                        "shape": list(coords.shape), "dtype": "float32"},
                        "ids": {"path": str(id_path), "sha256": _sha(id_path),
                                "shape": list(ids.shape), "dtype": "int64"},
                        "source_order": "exact synthetic input order",
                    }
            projection_seconds = time.monotonic() - projection_started
            roles[f"{dimension}d"] = {
                "status": "complete", "successful_updates": successful,
                "target_updates": updates, "overflow_retries": overflow_retries,
                "fit_seconds": fit_seconds, "inference_seconds": projection_seconds,
                "model_path": str(model_path), "model_sha256": _sha(model_path),
                "model_state_sha256": native.state_hash(model),
                "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": _sha(checkpoint_path),
                "roles": role_artifacts,
            }
        torch.cuda.synchronize()
        result = {
            "status": "complete", "canary_only": True, "benchmark_fit_eligible": False,
            "binding_sha256": binding_sha, "binding": binding, "dimensions": roles,
            "elapsed_seconds": time.monotonic() - started,
            "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
            "gpu_lease_controller_id": lease.get("controller_id"),
            "resource_note": "scheduler receipt is authoritative for sampled process RSS/VRAM and watchdog bounds",
        }
        _json(receipt_path, result)
        return result
    except BaseException as exc:
        result = {"status": "failed", "error": repr(exc),
                  "traceback": traceback.format_exc(), "elapsed_seconds": time.monotonic() - started}
        _json(receipt_path, result)
        return result


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.executable} {Path(__file__).name} SPEC.json", file=sys.stderr)
        return 2
    result = run(sys.argv[1])
    print(json.dumps({k: result.get(k) for k in
                      ("status", "canary_only", "elapsed_seconds", "error")}, sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
