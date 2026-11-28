"""Registered support-size/update-budget experiment; qualified runner derivative."""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import resource
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np

os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

ALLOWED_ROLES = {"train", "dev_queries", "ref_heldout", "projection", "proj"}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def directory_sha(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if item.is_file() and "__pycache__" not in item.parts and item.suffix != ".pyc":
            digest.update(str(item.relative_to(path)).encode())
            digest.update(bytes.fromhex(sha(item)))
    return digest.hexdigest()


def content_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def model_state_sha(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


class NormalizedRole:
    """Lazy float32-L2-normalized rows from a direct matrix or shared store."""
    def __init__(self, inputs: dict, role: dict, verified_source=None):
        self.role = role
        self.verified_source = None
        self.source = None
        direct_vectors = role.get("vectors")
        if direct_vectors is not None:
            self.path = Path(direct_vectors).resolve()
            if not self.path.exists():
                raise FileNotFoundError(f"no direct vector source for role {role.get('name')}")
            self.source = np.load(self.path, mmap_mode="r", allow_pickle=False)
        elif verified_source is not None:
            self.path = None
            self.verified_source = verified_source
        else:
            self.path = Path(inputs.get("source_vector_store", "")).resolve()
            if not self.path.exists():
                raise FileNotFoundError(f"no vector source for role {role.get('name')}")
            self.source = np.load(self.path, mmap_mode="r", allow_pickle=False)
        self.selector = None
        # Direct gathered role matrices are already in role order. Their
        # selectors remain provenance only. A shared source store requires an
        # explicit selector, which is checked against its global row count.
        if "store_rows" in role and direct_vectors is None:
            self.selector = np.load(role["store_rows"], mmap_mode="r", allow_pickle=False)
            if self.selector.shape != (int(role["rows"]),):
                raise ValueError("role selector is not aligned to declared role rows")
            if (self.selector.dtype.kind not in "iu"
                    or (self.selector.dtype.kind == "i" and np.any(self.selector < 0))
                    or np.any(self.selector >= (len(self.verified_source) if self.verified_source is not None
                                                else len(self.source)))):
                raise ValueError("role selector has invalid source row IDs")
        if self.verified_source is not None and self.selector is None:
            raise ValueError("sharded role requires a global source-row selector")
        self._n = int(role["rows"])
        source_shape = self.verified_source.shape if self.verified_source is not None else self.source.shape
        self.shape = (self._n, int(source_shape[1]))
        if self.selector is None and self.verified_source is None and len(self.source) != self._n:
            raise ValueError("direct role vector matrix row count mismatch")

    def __len__(self):
        return self._n

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self._n)
            if step != 1:
                raise ValueError("normalized source arrays support contiguous slices only")
            if self.verified_source is not None:
                block = self.verified_source.read_rows(self.selector[start:stop], dtype=np.float32)
            else:
                idx = self.selector[start:stop] if self.selector is not None else slice(start, stop)
                block = np.asarray(self.source[idx], dtype=np.float32)
        else:
            if self.verified_source is not None:
                idx = self.selector[key]
                block = self.verified_source.read_rows(idx, dtype=np.float32)
            else:
                if self.selector is not None:
                    key = self.selector[key]
                block = np.asarray(self.source[key], dtype=np.float32)
        # Source vectors are mmap-backed. Release the pages touched by this
        # bounded gather before the next role batch; otherwise randomized
        # selectors can accumulate the whole corpus in RSS.
        mapped = getattr(self.source, "_mmap", None)
        if mapped is not None and not mapped.closed and hasattr(mapped, "madvise"):
            try:
                mapped.madvise(mmap.MADV_DONTNEED)
            except OSError:
                pass
        if block.ndim == 1:
            block = block[None, :]
            one = True
        else:
            one = False
        norm = np.linalg.norm(block, axis=1, keepdims=True)
        if np.any(norm == 0) or not np.isfinite(norm).all():
            raise ValueError("source input has zero or nonfinite norm")
        result = block / norm
        return result[0] if one else result


def champion_config(rows: int, edge_count: int, dimension: int,
                    input_dim: int, seed: int = 42) -> dict:
    if rows <= 0 or edge_count <= 0 or dimension not in (2, 3):
        raise ValueError("invalid champion recipe dimensions/counts")
    # Freeze the established composed champion arm verbatim from the source
    # recipe. The arm changes the runtime positive ratio, but the horizon law
    # remains based on BASE_KWARGS (8192 * .05), as image_map_pipeline.train
    # does. Importing the source recipe also makes its hash auditable.
    sandbox = REPO / "experiments" / "sandbox"
    if str(sandbox) not in sys.path:
        sys.path.insert(0, str(sandbox))
    from knobs_2m import BASE_KWARGS, MD
    from image_map_pipeline import _CHAMPION_500K
    arm_name = "champion-bs16k"
    arm = _CHAMPION_500K
    dose = int(arm["dose"])
    recipe_kwargs = dict(BASE_KWARGS)
    recipe_kwargs.update(MD[arm["md"]])
    recipe_kwargs.update(arm["extra"])
    # image_map_pipeline.train forces the UMAP kernel after merging MD/arm
    # overrides; BASE_KWARGS' legacy kernel is not the registered champion.
    recipe_kwargs["low_dim_kernel"] = "umap"
    # The registered 2M champion's 500k rank window is 25% of that support;
    # retain its fraction at each benchmark rung.
    recipe_kwargs["rankneg_window"] = int(round(rows * 0.25))
    recipe_kwargs.update({"n_components": dimension, "device": "cuda",
                          "require_full_budget": True,
                          "weighted_edge_sampling": False,
                          "total_steps_estimate": 0})
    batch_size = int(recipe_kwargs["batch_size"])
    pos_ratio = float(recipe_kwargs["pos_ratio"])
    budget_positive_rows = int(round(BASE_KWARGS["batch_size"] * BASE_KWARGS["pos_ratio"]))
    runtime_positive_rows = int(round(batch_size * pos_ratio))
    horizon = int(round(dose * 0.6782 * edge_count / budget_positive_rows))
    epochs = max(1, int(math.ceil(horizon * runtime_positive_rows / edge_count)))
    recipe_kwargs.update({"n_epochs": epochs, "total_steps_estimate": horizon})
    return {
        "recipe_id": "parametric-umap-image-map-champion-bs16k-v1",
        "dataset_rows": rows, "edge_count": edge_count,
        "dimension": dimension, "input_dim": input_dim,
        "dose_multiplier": dose, "horizon_updates": horizon, "n_epochs": epochs,
        "horizon_law": "round(dose*0.6782*directed_edges/round(8192*0.05))",
        "horizon_budget_positive_rows_per_update": budget_positive_rows,
        "runtime_positive_rows_per_update": runtime_positive_rows,
        "kwargs": recipe_kwargs,
        "optimizer": {"name": "AdamW", "learning_rate": recipe_kwargs["learning_rate"],
                      "betas": [0.9, 0.999], "eps": 1e-8,
                      "weight_decay": 0.01},
        "source_recipe_path": str(sandbox / "image_map_pipeline.py"),
        "source_recipe_sha256": sha(sandbox / "image_map_pipeline.py"),
        "source_base_kwargs_path": str(sandbox / "knobs_2m.py"),
        "source_base_kwargs_sha256": sha(sandbox / "knobs_2m.py"),
        "source_horizon_path": str(sandbox / "image_map_pipeline.py"),
        "source_horizon_sha256": sha(sandbox / "image_map_pipeline.py"),
        "seed": seed,
    }


def controlled_config(rows, edge_count, dimension, input_dim, seed=42, *, target_updates):
    """Change only the successful-update horizon and sufficient epoch capacity.

    A fixed horizon has the same cosine schedule at either support size.
    Across horizons the schedule is stretched; this is a completed-schedule
    training-budget contrast, not a common-schedule intermediate checkpoint.
    """
    recipe = champion_config(rows, edge_count, dimension, input_dim, seed)
    if target_updates <= 0:
        raise ValueError("positive target_updates required")
    recipe["original_horizon_updates"] = recipe["horizon_updates"]
    recipe["original_n_epochs"] = recipe["n_epochs"]
    recipe["recipe_id"] = "scale-explained-controlled-successful-updates-v1"
    recipe["horizon_law"] = "registered fixed successful positive-LR update count"
    recipe["horizon_updates"] = int(target_updates)
    recipe["n_epochs"] = max(1, math.ceil(target_updates * recipe["runtime_positive_rows_per_update"] / edge_count))
    recipe["kwargs"]["total_steps_estimate"] = recipe["horizon_updates"]
    recipe["kwargs"]["n_epochs"] = recipe["n_epochs"]
    return recipe


def _safe_roles(spec: dict, role_manifest: dict | None = None) -> dict[str, NormalizedRole]:
    roles = spec.get("roles", {})
    unknown = set(roles) - ALLOWED_ROLES
    if unknown:
        raise ValueError(f"refusing sealed or unapproved inference roles: {sorted(unknown)}")
    if "train" not in roles:
        raise ValueError("train role required")
    loaded = {}
    verified_source = None
    if (spec.get("inputs", {}).get("source_vector_store_manifest") is not None
            and any("vectors" not in role for role in roles.values())):
        from experiments.benchmark_20261019.source_store import open_verified_store
        verified_source = open_verified_store(spec["inputs"]["source_vector_store_manifest"])
    seen_ids = {}
    for name, role in roles.items():
        count = int(role["rows"])
        ids_path = Path(role["ids"]).resolve()
        ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
        if (ids.dtype.kind not in "iu" or ids.shape != (count,)
                or (ids.dtype.kind == "u" and ids.size and int(ids.max()) > np.iinfo(np.int64).max)
                or len(np.unique(ids)) != count):
            raise ValueError(f"{name} stable IDs must be unique aligned integers representable as int64")
        manifest_role = role.get("manifest_role", name)
        if role_manifest is not None and "vectors" in role:
            source = role_manifest.get("roles", {}).get(manifest_role)
            if not isinstance(source, dict) or not source.get("vectors_sha256"):
                raise ValueError(f"role manifest has no direct-vector witness for {name}")
            vectors = np.load(role["vectors"], mmap_mode="r", allow_pickle=False)
            declared_shape = source.get("vectors_shape")
            if (vectors.ndim != 2 or len(vectors) != count
                    or (declared_shape and list(vectors.shape) != declared_shape)
                    or content_sha(vectors) != source["vectors_sha256"]):
                raise ValueError(f"{name} direct vectors differ from role manifest witness")
        seen_ids[name] = np.asarray(ids)
        role = {**role, "name": name}
        loaded[name] = NormalizedRole(spec["inputs"], role, verified_source=verified_source)
    names = sorted(seen_ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if np.intersect1d(seen_ids[a], seen_ids[b], assume_unique=True).size:
                raise ValueError(f"stable IDs overlap between roles {a} and {b}")
    return loaded


def run(spec_path: str) -> dict:
    from basemap.run_controller import require_active_lease
    lease = require_active_lease()
    spec_file = Path(spec_path).resolve()
    spec = json.loads(spec_file.read_text())
    umap_vendor_site = Path(spec["umap_vendor_site"]).resolve()
    if directory_sha(umap_vendor_site) != spec["umap_vendor_site_sha256"]:
        raise ValueError("vendored UMAP 0.6.0 site-package tree changed")
    sys.path.insert(0, str(umap_vendor_site))
    out = Path(spec["output_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / "fit_receipt.json"
    started = time.monotonic()
    try:
        import torch
        from umap import __version__ as umap_version
        from basemap.pumap.parametric_umap.core import ParametricUMAP

        if umap_version != "0.6.0":
            raise RuntimeError(f"Parametric champion requires UMAP 0.6.0 environment, got {umap_version}")
        role_manifest_path = Path(spec["role_manifest_path"]).resolve()
        if sha(role_manifest_path) != spec["role_manifest_sha256"]:
            raise ValueError("role manifest SHA mismatch")
        role_manifest = json.loads(role_manifest_path.read_text())
        manifest_id = role_manifest.get("manifest_id") or role_manifest.get("id") or role_manifest.get("schema")
        if not manifest_id or manifest_id != spec.get("role_manifest_id"):
            raise ValueError("role manifest ID mismatch")
        from experiments.benchmark_20261019.native_fit import audit_spec_contract
        role_contract = audit_spec_contract(spec)
        roles = _safe_roles(spec, role_manifest)
        x = roles["train"]
        n, input_dim = x.shape
        edges_path = Path(spec["edges_path"]).resolve()
        edges_receipt_path = Path(spec["edges_receipt_path"]).resolve()
        edges_receipt = json.loads(edges_receipt_path.read_text())
        if edges_receipt.get("status") != "complete" or edges_receipt.get("rows") != n:
            raise ValueError("qualified fuzzy edge receipt for exact train support is required")
        if sha(edges_path) != edges_receipt["edges"]["sha256"]:
            raise ValueError("fuzzy edge-list file changed after qualification")
        if edges_receipt.get("source_manifest_id") != manifest_id:
            raise ValueError("fuzzy graph belongs to a different role manifest")
        expected_graph_ids = role_contract["role_id_manifest_sha256"]["train"]
        expected_graph_rows = role_contract["role_store_rows_manifest_sha256"]["train"]
        graph_role = edges_receipt.get("role_identity", {})
        if graph_role.get("ordered_ids_sha256") != expected_graph_ids:
            raise ValueError("fuzzy graph does not bind exact ordered train stable IDs")
        if graph_role.get("store_rows_sha256") != expected_graph_rows:
            raise ValueError("fuzzy graph does not bind exact train source selector")
        edge_count = int(edges_receipt["edge_count"])
        recipe = controlled_config(n, edge_count, int(spec["dimension"]), input_dim,
                                   seed=int(spec.get("seed", 42)),
                                   target_updates=int(spec["target_updates"]))
        if "expected_horizon_updates" in spec and int(spec["expected_horizon_updates"]) != recipe["horizon_updates"]:
            raise ValueError("declared horizon differs from registered controlled update budget")

        torch.set_num_threads(int(spec.get("torch_threads", 4)))
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(float(spec.get("memory_fraction", .8)))
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(recipe["seed"])
        torch.cuda.manual_seed_all(recipe["seed"])
        kwargs = dict(recipe["kwargs"])
        kwargs.update({
            "gpu_resident_data": spec.get("gpu_resident_data", True),
            "gpu_resident_vram_budget_gb": float(spec.get("gpu_resident_vram_budget_gb", 22.0)),
        })
        contract = {
            "schema": "parametric-umap-champion-fit-v1", "dataset": spec["dataset"],
            "role_manifest_id": manifest_id, "role_manifest_path": str(role_manifest_path),
            "role_manifest_sha256": spec["role_manifest_sha256"],
            "umap_vendor_site": str(umap_vendor_site),
            "umap_vendor_site_sha256": spec["umap_vendor_site_sha256"],
            "dimension": recipe["dimension"], "train_rows": n, "input_dim": input_dim,
            "train_ids_sha256": sha(Path(spec["roles"]["train"]["ids"])),
            "source_store_identity": role_contract,
            "edges_path": str(edges_path), "edges_sha256": sha(edges_path),
            "edges_receipt_sha256": sha(edges_receipt_path),
            "edge_count": edge_count, "recipe": recipe, "constructor": kwargs,
            "umap_version": umap_version,
            "core_source_sha256": sha(REPO / "basemap/pumap/parametric_umap/core.py"),
            "runner_source_sha256": sha(Path(__file__)),
        }
        binding_sha = hashlib.sha256(json.dumps(contract, sort_keys=True,
                                                 separators=(",", ":")).encode()).hexdigest()
        contract_path = out / "fit_binding.json"
        if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
            raise ValueError("refusing to resume a changed champion fit contract")
        if not contract_path.exists():
            write(contract_path, contract)
        checkpoint_dir = out / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        existing = sorted(checkpoint_dir.glob("ckpt-epoch*.pt"),
                          key=lambda p: int(p.stem.split("epoch")[1]))
        model = ParametricUMAP(**kwargs)
        fit_started = time.monotonic()
        model.fit(x, precomputed_edges_path=str(edges_path), random_state=recipe["seed"],
                  checkpoint_every_epochs=int(spec.get("checkpoint_every_epochs", 1)),
                  checkpoint_dir=str(checkpoint_dir),
                  resume_from=str(existing[-1]) if existing else None,
                  verbose=bool(spec.get("verbose", True)))
        fit_seconds = time.monotonic() - fit_started
        require_active_lease()
        model_path = out / "model.pt"
        model.save(str(model_path))
        stats = getattr(model, "_train_stats", None)
        if not isinstance(stats, dict) or "positive_lr_optimizer_steps" not in stats:
            raise RuntimeError("ParametricUMAP did not report its successful positive-LR update count")
        realized_updates = int(stats["positive_lr_optimizer_steps"])
        if realized_updates != recipe["horizon_updates"]:
            raise RuntimeError(f"incomplete champion training dose: {realized_updates}/"
                               f"{recipe['horizon_updates']} successful updates")

        # Validate the persisted inference model by reloading it before any
        # production projection batches are written.  The check binds both the
        # serialized weights and the deterministic inference path.
        loaded_model = ParametricUMAP.load(str(model_path), device="cuda")
        loaded_model.model.eval()
        trained_state_sha = model_state_sha(model.model)
        if model_state_sha(loaded_model.model) != trained_state_sha:
            raise RuntimeError("saved ParametricUMAP weights changed on reload")
        validation_role = "dev_queries" if "dev_queries" in roles else next(iter(roles))
        validation_count = min(32, len(roles[validation_role]))
        if validation_count <= 0:
            raise RuntimeError("no rows available for saved-model projection validation")
        with torch.inference_mode():
            validation_x = torch.from_numpy(
                np.asarray(roles[validation_role][:validation_count], dtype=np.float32)
            ).cuda()
            before_reload = model.model(validation_x).float().cpu().numpy()
            after_reload = loaded_model.model(validation_x).float().cpu().numpy()
        if not np.array_equal(before_reload, after_reload):
            raise RuntimeError("saved ParametricUMAP projection differs after reload")

        inference = {}
        batch_size = int(spec.get("inference_batch_size", 8192))
        loaded_model.model.eval()
        import torch as _torch
        for name, role_array in roles.items():
            count = len(role_array)
            coord_path = out / "coords" / f"{name}.npy"
            coord_path.parent.mkdir(parents=True, exist_ok=True)
            coords = np.lib.format.open_memmap(coord_path, mode="w+", dtype="<f4",
                                               shape=(count, recipe["dimension"]))
            project_started = time.monotonic()
            read_order = (np.argsort(role_array.selector, kind="stable")
                          if role_array.selector is not None else np.arange(count, dtype=np.int64))
            with _torch.inference_mode():
                for begin in range(0, count, batch_size):
                    end = min(begin + batch_size, count)
                    role_rows = read_order[begin:end]
                    chunk = torch.from_numpy(np.asarray(role_array[role_rows], dtype=np.float32)).cuda()
                    projected = loaded_model.model(chunk).float().cpu().numpy()
                    coords[role_rows] = projected
                    if not np.isfinite(projected).all():
                        raise ValueError(f"nonfinite coordinates in {name}")
                    require_active_lease()
            coords.flush()
            ids_path = Path(spec["roles"][name]["ids"]).resolve()
            inference[name] = {
                "ids_path": str(ids_path), "ids_sha256": sha(ids_path),
                "coordinates": {"path": str(coord_path), "sha256": sha(coord_path),
                                "shape": list(coords.shape), "dtype": "float32",
                                "bytes": coord_path.stat().st_size},
                "projection_seconds": time.monotonic() - project_started,
                "rows_per_second": count / max(time.monotonic() - project_started, 1e-9),
                "physical_source_read_order_sha256": content_sha(read_order),
                "coordinates_scattered_to_manifest_order": True,
            }
        torch.cuda.synchronize()
        result = {"status": "complete", "dataset": spec["dataset"],
                  "binding": contract, "binding_sha256": binding_sha,
                  "realized_positive_lr_updates": realized_updates,
                  "target_updates": recipe["horizon_updates"],
                  "training_stats": stats,
                  "actual_positive_pairs": realized_updates * int(recipe["runtime_positive_rows_per_update"]),
                  "saved_model_reload_validation": {
                      "passed": True, "role": validation_role,
                      "rows": validation_count,
                      "weights_sha256": trained_state_sha,
                      "projection_bitwise_equal": True,
                  },
                  "fit_seconds": fit_seconds, "inference_roles": inference,
                  "model_path": str(model_path), "model_sha256": sha(model_path),
                  "trained_state_sha256": trained_state_sha,
                  "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                  "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                  "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                  "gpu_lease_controller_id": lease.get("controller_id"),
                  "elapsed_seconds": time.monotonic() - started,
                  "completed_utc": datetime.now(timezone.utc).isoformat()}
        write(out / "complete.json", result)
        write(receipt_path, result)
        return result
    except BaseException as exc:
        result = {"status": "failed", "error": repr(exc), "traceback": traceback.format_exc(),
                  "elapsed_seconds": time.monotonic() - started}
        write(receipt_path, result)
        return result
    finally:
        for store in {id(role.verified_source): role.verified_source
                      for role in locals().get("roles", {}).values()
                      if role.verified_source is not None}.values():
            store.close()


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.executable} {Path(__file__).name} SPEC.json", file=sys.stderr)
        return 2
    result = run(sys.argv[1])
    print(json.dumps({k: result.get(k) for k in
                      ("status", "dataset", "realized_positive_lr_updates", "fit_seconds", "error")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
