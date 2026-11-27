"""Resumable OpenAlex-native 2D/3D baseline fit and batched inference.

This runner reuses the established October loss/sampler/model/optimizer from
experiments/openalex/native.py while routing GPU admission through the shared
benchmark controller. It accepts either gathered training vectors or an
immutable source-vector store plus an ordered row-index array.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import copy
from pathlib import Path
import resource
import signal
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


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_content_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def stable_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def normalized(values: np.ndarray) -> np.ndarray:
    """Match the source fp16 -> CPU fp32 L2 normalize -> fp16 model input contract."""
    x = np.array(values, dtype=np.float32, copy=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("Source vectors must have finite nonzero norms")
    x /= norms
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite model input after source normalization")
    return x.astype(np.float16)


def updates_for(rows: int) -> int:
    if rows <= 0:
        raise ValueError("rows must be positive")
    return int(round(15000 * rows / 2_000_000))


_ALLOWED_ROLES = {"train", "dev_queries", "ref_heldout", "projection", "proj"}


def _find_store_witness(value: object, *, store_path: str, digest: str,
                        size: int) -> bool:
    if isinstance(value, dict):
        got_sha = value.get("sha256") or value.get("file_sha256")
        got_size = value.get("bytes") or value.get("size_bytes")
        got_path = value.get("path") or value.get("file")
        if got_sha == digest and int(got_size or -1) == size:
            if got_path is None or str(Path(got_path).resolve()) == store_path:
                return True
        return any(_find_store_witness(v, store_path=store_path, digest=digest,
                                       size=size) for v in value.values())
    if isinstance(value, list):
        return any(_find_store_witness(v, store_path=store_path, digest=digest,
                                       size=size) for v in value)
    return False


def _find_artifact_witness(value: object, *, artifact_path: str, digest: str,
                           manifest_dir: Path) -> bool:
    if isinstance(value, dict):
        pairs = [(value.get("path") or value.get("file"),
                  value.get("sha256") or value.get("file_sha256")),
                 (value.get("ids"), value.get("ordered_ids_sha256")),
                 (value.get("store_rows"), value.get("store_rows_sha256")),
                 (value.get("vectors"), value.get("vectors_sha256"))]
        for got_path, got_sha in pairs:
            if got_sha != digest or got_path is None:
                continue
            if isinstance(got_path, dict):
                continue
            candidate = Path(got_path)
            if not candidate.is_absolute():
                candidate = manifest_dir / candidate
            if str(candidate.resolve()) == artifact_path:
                return True
        return any(_find_artifact_witness(v, artifact_path=artifact_path, digest=digest,
                                          manifest_dir=manifest_dir)
                   for v in value.values())
    if isinstance(value, list):
        return any(_find_artifact_witness(v, artifact_path=artifact_path, digest=digest,
                                          manifest_dir=manifest_dir)
                   for v in value)
    return False


def _mapped_manifest_witness(manifest: dict, *, manifest_role: str,
                             path_map: str, sha_map: str,
                             artifact_path: Path, manifest_dir: Path) -> bool:
    names = manifest.get(path_map, {})
    hashes = manifest.get(sha_map, {})
    if manifest_role not in names or manifest_role not in hashes:
        return False
    declared = Path(names[manifest_role])
    if not declared.is_absolute():
        declared = manifest_dir / declared
    return (declared.resolve() == artifact_path.resolve()
            and hashes[manifest_role] in {sha_file(artifact_path),
                                         array_content_sha(np.load(artifact_path, mmap_mode="r", allow_pickle=False))})


def validate_graph_role_binding(graph_receipt: dict, *, role_manifest_id: str,
                                train_ids_manifest_sha256: str,
                                train_store_rows_manifest_sha256: str | None) -> None:
    if graph_receipt.get("source_manifest_id") != role_manifest_id:
        raise ValueError("graph receipt and fit role manifest differ")
    graph_role = graph_receipt.get("role_identity", {})
    if graph_role.get("ordered_ids_sha256") != train_ids_manifest_sha256:
        raise ValueError("graph does not bind the ordered stable training IDs")
    if (train_store_rows_manifest_sha256
            and graph_role.get("store_rows_sha256") != train_store_rows_manifest_sha256):
        raise ValueError("graph does not bind the exact training source-store selector")


def audit_spec_contract(spec: dict) -> dict:
    """Fail closed on role leakage, changed manifests, IDs, selectors or store."""
    role_manifest_id = spec.get("role_manifest_id")
    role_manifest_path = spec.get("role_manifest_path")
    role_manifest_sha = spec.get("role_manifest_sha256")
    if not role_manifest_id or not role_manifest_path or not role_manifest_sha:
        raise ValueError("production fit requires role_manifest_id/path/SHA256")
    manifest_path = Path(role_manifest_path).resolve()
    if sha_file(manifest_path) != role_manifest_sha:
        raise ValueError("role manifest SHA256 mismatch")
    manifest = json.loads(manifest_path.read_text())
    found_manifest_id = manifest.get("manifest_id") or manifest.get("id") or manifest.get("schema")
    if found_manifest_id != role_manifest_id:
        raise ValueError("role manifest ID does not match declared manifest")

    roles = spec.get("roles", {})
    unknown = sorted(set(roles) - _ALLOWED_ROLES)
    if unknown:
        raise ValueError(f"refusing unapproved or sealed role names: {unknown}")
    if "train" not in roles:
        raise ValueError("train role is required")

    sharded_source = spec["inputs"].get("source_vector_store_manifest")
    if sharded_source is not None:
        from experiments.benchmark_20261019.source_store import open_verified_store
        store = open_verified_store(sharded_source)
        try:
            source_shape = tuple(store.shape)
            source_dtype = np.dtype(store.dtype)
            store_bytes = sum(int(record["bytes"]) for record in store.records)
            source_identity = dict(store.identity)
        finally:
            store.close()
        required_fields = {"vector_manifest_path", "vector_manifest_sha256",
                           "vector_receipt_path", "vector_receipt_sha256", "shape", "dtype"}
        if not required_fields.issubset(sharded_source):
            raise ValueError("sharded source needs manifest/receipt hashes plus shape/dtype")
        expected_identity = {
            "vector_manifest_path": str(Path(sharded_source["vector_manifest_path"]).resolve()),
            "vector_manifest_sha256": sharded_source["vector_manifest_sha256"],
            "vector_receipt_path": str(Path(sharded_source["vector_receipt_path"]).resolve()),
            "vector_receipt_sha256": sharded_source["vector_receipt_sha256"],
        }
        if (source_identity != expected_identity
                or manifest.get("source_vector_identity") != expected_identity):
            raise ValueError("role manifest does not bind the verified ordered vector source")
        declared_source = manifest.get("source", {})
        if (declared_source and (declared_source.get("shape") != list(source_shape)
                                 or np.dtype(declared_source.get("dtype")) != source_dtype)):
            raise ValueError("verified source shape/dtype differ from role manifest")
        if list(source_shape) != list(sharded_source["shape"]):
            raise ValueError("verified source shape differs from fit specification")
        if source_dtype != np.dtype(sharded_source["dtype"]):
            raise ValueError("verified source dtype differs from fit specification")
        store_path = None
        store_mtime_ns = None
        upstream_sha = sharded_source["vector_manifest_sha256"]
        verification_sha = sharded_source["vector_receipt_sha256"]
        source_identity_record = expected_identity
    else:
        store_path = Path(spec["inputs"]["source_vector_store"]).resolve()
        stat_now = store_path.stat()
        store_id = spec.get("source_vector_store_identity")
        required_store_fields = {"path", "bytes", "mtime_ns", "sha256",
                                 "verification_receipt_path", "verification_receipt_sha256"}
        if not isinstance(store_id, dict) or not required_store_fields.issubset(store_id):
            raise ValueError("source vector store needs stat plus upstream verification receipt identity")
        if str(store_path) != str(Path(store_id["path"]).resolve()):
            raise ValueError("source vector store identity path mismatch")
        if stat_now.st_size != int(store_id["bytes"]) or stat_now.st_mtime_ns != int(store_id["mtime_ns"]):
            raise ValueError("source vector store size/mtime changed since verification")
        witness_path = Path(store_id["verification_receipt_path"]).resolve()
        if sha_file(witness_path) != store_id["verification_receipt_sha256"]:
            raise ValueError("source vector store verification receipt changed")
        witness = json.loads(witness_path.read_text())
        if not _find_store_witness(witness, store_path=str(store_path),
                                   digest=store_id["sha256"], size=stat_now.st_size):
            raise ValueError("source vector store SHA/size is not bound by its upstream verification receipt")
        source = np.load(store_path, mmap_mode="r", allow_pickle=False)
        source_shape = source.shape
        source_dtype = source.dtype
        if len(source_shape) != 2:
            raise ValueError("source vector store must be rank 2")
        store_bytes = stat_now.st_size
        store_mtime_ns = stat_now.st_mtime_ns
        upstream_sha = store_id["sha256"]
        verification_sha = store_id["verification_receipt_sha256"]
        source_identity_record = dict(store_id)
    role_ids: dict[str, np.ndarray] = {}
    selector_shas: dict[str, str | None] = {}
    selector_file_shas: dict[str, str | None] = {}
    selector_content_shas: dict[str, str | None] = {}
    role_id_shas: dict[str, str] = {}
    role_id_file_shas: dict[str, str] = {}
    role_id_content_shas: dict[str, str] = {}
    for name, role in roles.items():
        manifest_role = role.get("manifest_role", name)
        count = int(role["rows"])
        ids_path = Path(role["ids"]).resolve()
        ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
        if (ids.ndim != 1 or len(ids) != count or ids.dtype.kind not in "iu"
                or (ids.dtype.kind == "u" and ids.size and int(ids.max()) > np.iinfo(np.int64).max)):
            raise ValueError(f"{name} IDs must be aligned integer IDs representable as int64")
        if len(np.unique(ids)) != count:
            raise ValueError(f"duplicate stable IDs in role {name}")
        role_ids[name] = np.asarray(ids)
        ids_sha = array_content_sha(ids)
        declared_ids_sha = (manifest.get("role_id_sha256", {}).get(manifest_role)
                            or manifest.get("roles", {}).get(manifest_role, {}).get("ordered_ids_sha256"))
        id_witness = any(_find_artifact_witness(manifest, artifact_path=str(ids_path), digest=digest,
                                                manifest_dir=manifest_path.parent)
                         for digest in (ids_sha, sha_file(ids_path)))
        id_witness = id_witness or _mapped_manifest_witness(
            manifest, manifest_role=manifest_role, path_map="role_id_arrays", sha_map="role_id_sha256",
            artifact_path=ids_path, manifest_dir=manifest_path.parent)
        if not id_witness:
            raise ValueError(f"role manifest does not bind the {name} stable-ID artifact")
        if declared_ids_sha and declared_ids_sha not in {ids_sha, sha_file(ids_path)}:
            raise ValueError(f"manifest stable-ID SHA does not match {name} array")
        role_id_shas[name] = declared_ids_sha or ids_sha
        role_id_file_shas[name] = sha_file(ids_path)
        role_id_content_shas[name] = ids_sha
        selector_path = role.get("store_rows")
        if sharded_source is not None and not selector_path:
            raise ValueError(f"sharded source role {name} must bind global store_rows")
        if selector_path:
            selector_path = Path(selector_path).resolve()
            selector = np.load(selector_path, mmap_mode="r", allow_pickle=False)
            if selector.ndim != 1 or len(selector) != count or selector.dtype.kind not in "iu":
                raise ValueError(f"invalid source-store selector for role {name}")
            if selector.dtype.kind == "i" and np.any(selector < 0):
                raise ValueError(f"negative source-store selector for role {name}")
            if len(np.unique(selector)) != count:
                raise ValueError(f"duplicate source-store rows in role {name}")
            if np.any(selector >= source_shape[0]):
                raise ValueError(f"source-store selector out of bounds for role {name}")
            selector_content_shas[name] = array_content_sha(selector)
            selector_file_shas[name] = sha_file(selector_path)
            declared_selector_sha = (manifest.get("role_array_sha256", {}).get(manifest_role)
                                     or manifest.get("roles", {}).get(manifest_role, {}).get("store_rows_sha256"))
            selector_witness = any(_find_artifact_witness(manifest, artifact_path=str(selector_path),
                                                           digest=digest,
                                                           manifest_dir=manifest_path.parent)
                                                           for digest in (selector_content_shas[name], selector_file_shas[name]))
            selector_witness = selector_witness or _mapped_manifest_witness(
                manifest, manifest_role=manifest_role, path_map="role_arrays", sha_map="role_array_sha256",
                artifact_path=selector_path, manifest_dir=manifest_path.parent)
            if not selector_witness:
                raise ValueError(f"role manifest does not bind the {name} source selector")
            if declared_selector_sha and declared_selector_sha not in {selector_content_shas[name], selector_file_shas[name]}:
                raise ValueError(f"manifest selector SHA does not match {name} array")
            selector_shas[name] = declared_selector_sha or selector_content_shas[name]
        else:
            selector_shas[name] = None
            selector_file_shas[name] = None
            selector_content_shas[name] = None

    names = sorted(role_ids)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if np.intersect1d(role_ids[first], role_ids[second], assume_unique=True).size:
                raise ValueError(f"stable IDs overlap between roles {first} and {second}")
    return {"role_manifest_id": role_manifest_id,
            "role_manifest_path": str(manifest_path),
            "role_manifest_sha256": role_manifest_sha,
            "source_vector_store_path": str(store_path) if store_path else None,
            "source_vector_store_bytes": store_bytes,
            "source_vector_store_mtime_ns": store_mtime_ns,
            "source_vector_store_upstream_sha256": upstream_sha,
            "source_vector_store_verification_receipt_sha256": verification_sha,
            "source_vector_store_identity": source_identity_record,
            "source_vector_shape": list(source_shape),
            "source_vector_dtype": np.dtype(source_dtype).str,
            "role_store_rows_manifest_sha256": selector_shas,
            "role_store_rows_file_sha256": selector_file_shas,
            "role_store_rows_content_sha256": selector_content_shas,
            "role_id_manifest_sha256": role_id_shas,
            "role_id_file_sha256": role_id_file_shas,
            "role_id_content_sha256": role_id_content_shas}


def _load_matrix(spec: dict, key: str, rows: np.ndarray | None,
                 start: int, end: int) -> np.ndarray:
    """Read a role block from a direct matrix or the shared store by row index."""
    path_key = key + "_vectors"
    if path_key in spec["inputs"]:
        matrix = np.load(spec["inputs"][path_key], mmap_mode="r", allow_pickle=False)
        return np.asarray(matrix[start:end])
    store = np.load(spec["inputs"]["source_vector_store"], mmap_mode="r", allow_pickle=False)
    if rows is None:
        raise ValueError(f"{key} needs row indices when using source_vector_store")
    block = np.asarray(store[rows[start:end]])
    try:
        store._mmap.madvise(mmap.MADV_DONTNEED)
    except (AttributeError, OSError):
        pass
    return block


def _role_rows(role_spec: dict, length: int) -> np.ndarray | None:
    path = role_spec.get("store_rows")
    if path is None:
        return None
    rows = np.load(path, mmap_mode="r", allow_pickle=False)
    if rows.ndim != 1 or len(rows) != length or rows.dtype.kind not in "iu":
        raise ValueError(f"invalid row selector for {role_spec.get('name')}")
    return rows


def _physical_read_order(rows: np.ndarray | None, length: int) -> np.ndarray:
    """Return role indices in stable source-store order for bounded reads."""
    if rows is None:
        return np.arange(length, dtype=np.int64)
    selectors = np.asarray(rows)
    if (selectors.ndim != 1 or len(selectors) != length or selectors.dtype.kind not in "iu"
            or (selectors.dtype.kind == "i" and np.any(selectors < 0))):
        raise ValueError("physical source ordering requires aligned nonnegative integer selectors")
    return np.argsort(selectors, kind="stable").astype(np.int64, copy=False)


def _ordered_selector_rows(rows: np.ndarray | None, read_order: np.ndarray) -> np.ndarray | None:
    """Apply a whole-role read permutation before `_load_matrix` batches it."""
    if rows is None:
        return None
    selectors = np.asarray(rows)
    order = np.asarray(read_order)
    if (selectors.ndim != 1 or order.ndim != 1 or len(selectors) != len(order)
            or order.dtype.kind not in "iu"
            or (len(order) and (int(order.min()) < 0 or int(order.max()) >= len(selectors)))):
        raise ValueError("role read permutation must be a valid whole-role index vector")
    return selectors[order]


def _role_identity(spec: dict, name: str, count: int) -> dict:
    roles = spec["roles"]
    if name not in roles:
        raise ValueError(f"missing role definition: {name}")
    role = roles[name]
    ids_path = Path(role["ids"]).resolve()
    ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
    if (ids.ndim != 1 or len(ids) != count or ids.dtype.kind not in "iu"
            or (ids.dtype.kind == "u" and ids.size and int(ids.max()) > np.iinfo(np.int64).max)):
        raise ValueError(f"{name} IDs must be aligned integer IDs representable as int64")
    return {"name": name, "ids_path": str(ids_path), "ids_sha256": sha_file(ids_path),
            "ordered_ids_sha256": array_content_sha(ids),
            "rows": count, "id_dtype": str(ids.dtype),
            "identity": role.get("identity"), "role_manifest_id": spec.get("role_manifest_id")}


def checkpoint_replay_probe(torch, native, model, optimizer, scaler, generator,
                             vectors, neighbors, output_path: Path) -> dict:
    """Prove serialized optimizer/scaler/all RNG streams replay one update exactly."""
    payload = {"model": copy.deepcopy(model.state_dict()),
               "optimizer": copy.deepcopy(optimizer.state_dict()),
               "scaler": copy.deepcopy(scaler.state_dict()),
               "sampler_generator": generator.get_state().clone(),
               "cpu_rng": torch.get_rng_state().clone(),
               "cuda_rng": [x.clone() for x in torch.cuda.get_rng_state_all()]}
    temp_path = output_path.with_suffix(".tmp")
    torch.save(payload, temp_path)
    with temp_path.open("rb") as f:
        os.fsync(f.fileno())
    temp_path.replace(output_path)
    restored = torch.load(output_path, map_location="cpu", weights_only=False)

    batch_a = native.sample(neighbors, generator)
    stats_a = native.step(model, optimizer, scaler, vectors, batch_a)
    state_a = {"model": copy.deepcopy(model.state_dict()),
               "optimizer": copy.deepcopy(optimizer.state_dict()),
               "scaler": copy.deepcopy(scaler.state_dict()),
               "sampler_generator": generator.get_state().clone(),
               "cpu_rng": torch.get_rng_state().clone(),
               "cuda_rng": [x.clone() for x in torch.cuda.get_rng_state_all()]}

    model.load_state_dict(restored["model"])
    optimizer.load_state_dict(restored["optimizer"])
    scaler.load_state_dict(restored["scaler"])
    generator.set_state(restored["sampler_generator"])
    torch.set_rng_state(restored["cpu_rng"])
    torch.cuda.set_rng_state_all(restored["cuda_rng"])
    batch_b = native.sample(neighbors, generator)
    stats_b = native.step(model, optimizer, scaler, vectors, batch_b)
    state_b = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "scaler": scaler.state_dict(), "sampler_generator": generator.get_state(),
               "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}
    if not (stats_a == stats_b and native.equal_state(batch_a, batch_b)
            and native.equal_state(state_a, state_b)):
        raise RuntimeError("serialized training checkpoint failed exact next-update replay")

    # Return the live fit to the exact pre-probe state so the declared dose is unchanged.
    model.load_state_dict(restored["model"])
    optimizer.load_state_dict(restored["optimizer"])
    scaler.load_state_dict(restored["scaler"])
    generator.set_state(restored["sampler_generator"])
    torch.set_rng_state(restored["cpu_rng"])
    torch.cuda.set_rng_state_all(restored["cuda_rng"])
    output_path.unlink()
    return {"exact_next_update_replay": True,
            "matched_sampled_batch": True,
            "matched_loss_and_gradient_update": True,
            "matched_optimizer_amp_sampler_cpu_cuda_rng_state": True}


def run(spec_path: str) -> dict[str, object]:
    # The inherited scheduler capability must be validated before torch import.
    from basemap.run_controller import require_active_lease
    lease = require_active_lease()
    spec_file = Path(spec_path).resolve()
    spec = json.loads(spec_file.read_text())
    contract_audit = audit_spec_contract(spec)
    import torch
    sys.path.insert(0, str(HERE.parent / "openalex"))
    import native
    out = Path(spec["output_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / "fit_receipt.json"
    started = time.monotonic()
    try:
        dimension = int(spec["dimension"])
        if dimension not in (2, 3):
            raise ValueError("OpenAlex native output dimension must be 2 or 3")
        train = spec["roles"]["train"]
        n = int(train["rows"])
        target_updates = int(spec.get("updates", updates_for(n)))
        if target_updates != updates_for(n):
            raise ValueError(f"row-scaled full-dose contract requires {updates_for(n)} updates")
        if spec.get("canary_only") is True:
            raise ValueError("native_fit is for full-dose fits; use neural_canary.py for short canaries")
        graph_dir = Path(spec["graph"]["directory"]).resolve()
        graph_receipt_path = graph_dir / "graph_receipt.json"
        graph_receipt = json.loads(graph_receipt_path.read_text())
        if graph_receipt.get("status") != "complete" or graph_receipt.get("rows") != n:
            raise ValueError("a passing graph receipt for the exact train role is required")
        graph_source = graph_receipt.get("source_vectors", {})
        if "train_vectors" in spec["inputs"]:
            train_vectors_path = Path(spec["inputs"]["train_vectors"]).resolve()
            if (graph_source.get("path") != str(train_vectors_path)
                    or graph_source.get("sha256") != sha_file(train_vectors_path)):
                raise ValueError("training vectors differ from the qualified graph source")
            gather_path_value = spec.get("gather_receipt_path")
            if gather_path_value:
                gather_path = Path(gather_path_value).resolve()
                gather = json.loads(gather_path.read_text())
                if (gather.get("status") != "complete"
                        or gather.get("output", {}).get("path") != str(train_vectors_path)
                        or gather.get("output", {}).get("sha256") != graph_source.get("sha256")
                        or gather.get("role_manifest_id") != spec["role_manifest_id"]
                        or gather.get("role_identity") != graph_receipt.get("role_identity")):
                    raise ValueError("gather receipt does not bind the graph source and exact train role")
            else:
                raise ValueError("gather receipt is required for a materialized production training matrix")
        elif not graph_receipt.get("gather_receipt"):
            raise ValueError("graph source matrix needs a bound role gather receipt")
        graph_path = graph_dir / "knn_indices.npy"
        graph_sha = sha_file(graph_path)
        if graph_sha != graph_receipt["artifacts"]["knn_indices.npy"]["sha256"]:
            raise ValueError("graph IDs changed after qualification")
        neighbors_np = np.load(graph_path, mmap_mode="r", allow_pickle=False)
        if neighbors_np.shape != (n, 15) or neighbors_np.dtype.kind not in "iu":
            raise ValueError("training graph must be int (N,15)")
        if np.any(neighbors_np < 0) or np.any(neighbors_np >= n):
            raise ValueError("training graph contains out-of-range local IDs")
        if np.any(neighbors_np == np.arange(n)[:, None]):
            raise ValueError("training graph must exclude self")

        train_ids_identity = _role_identity(spec, "train", n)
        graph_role = graph_receipt.get("role_identity", {})
        train_selector_sha = contract_audit["role_store_rows_manifest_sha256"].get("train")
        validate_graph_role_binding(graph_receipt,
                                    role_manifest_id=spec["role_manifest_id"],
                                    train_ids_manifest_sha256=contract_audit["role_id_manifest_sha256"]["train"],
                                    train_store_rows_manifest_sha256=train_selector_sha)

        source_store_path = Path(spec["inputs"]["source_vector_store"]).resolve() if "source_vector_store" in spec["inputs"] else None
        source_store_identity = contract_audit
        train_rows = _role_rows(train, n)
        if source_store_path is not None and (train_rows is None):
            raise ValueError("train role must supply store_rows with source_vector_store")
        if source_store_path is None and "train_vectors" not in spec["inputs"]:
            raise ValueError("provide train_vectors or source_vector_store plus role store_rows")

        expected_dims = native.CONFIG["input_dim"]
        vector_probe = _load_matrix(spec, "train", train_rows, 0, min(8, n))
        if vector_probe.ndim != 2 or vector_probe.shape[1] != expected_dims:
            raise ValueError(f"expected source dimension {expected_dims}")
        if vector_probe.dtype != np.float16:
            raise ValueError("OpenAlex native training expects source fp16 vectors")

        projection_roles = {}
        for name, role in spec["roles"].items():
            if name == "train":
                continue
            count = int(role["rows"])
            ids_identity = _role_identity(spec, name, count)
            selector = _role_rows(role, count)
            if source_store_path is None and f"{name}_vectors" not in spec["inputs"]:
                raise ValueError(f"missing vector source for inference role {name}")
            projection_roles[name] = {"rows": count, "identity": ids_identity,
                                      "store_rows": selector}

        torch.set_num_threads(int(spec.get("torch_threads", 4)))
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(float(spec.get("memory_fraction", .8)))
        torch.cuda.reset_peak_memory_stats()

        binding = {
            "schema": "openalex-native-fit-v1",
            "dataset": spec["dataset"], "dimension": dimension,
            "rows": n, "updates": target_updates,
            "role_manifest_id": spec.get("role_manifest_id"),
            "role_manifest_path": spec.get("role_manifest_path"),
            "role_manifest_sha256": spec.get("role_manifest_sha256"),
            "train_role": train_ids_identity,
            "inference_roles": {k: v["identity"] for k, v in projection_roles.items()},
            "source_vector_store_identity": source_store_identity,
            "audited_role_contract": contract_audit,
            "graph_receipt_sha256": sha_file(graph_receipt_path), "graph_indices_sha256": graph_sha,
            "graph_identity": graph_receipt.get("role_identity"),
            "model_seed": int(spec.get("model_seed", 20261014)),
            "sampler_seed": int(spec.get("sampler_seed", 2026101401)),
            "recipe": native.CONFIG, "batch_size": native.BATCH,
            "positive_pairs": native.POSITIVES,
            "normalization": "source fp16 -> CPU float32 L2 normalize -> fp16 model input",
            "training_code_sha256": sha_file(Path(native.__file__)),
            "model_code_sha256": sha_file(REPO / "basemap/pumap/parametric_umap/models/mlp.py"),
            "runner_code_sha256": sha_file(Path(__file__)),
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "determinism": "deterministic torch algorithms; TF32 disabled; cuBLAS :4096:8",
        }
        binding_sha = stable_sha(binding)
        contract_path = out / "fit_binding.json"
        if contract_path.exists() and json.loads(contract_path.read_text()) != binding:
            raise ValueError("refusing resume with a changed fit/data/recipe binding")
        if not contract_path.exists():
            write_json(contract_path, binding)
        complete_path = out / "complete.json"
        if complete_path.exists():
            prior = json.loads(complete_path.read_text())
            if prior.get("binding_sha256") == binding_sha:
                return prior
            raise ValueError("complete output exists for a different binding")

        checkpoint_path = out / "checkpoint.pt"
        vectors = torch.empty((n, expected_dims), dtype=torch.float16, device="cuda")
        batch_load = int(spec.get("load_batch_size", 32768))
        for begin in range(0, n, batch_load):
            end = min(begin + batch_load, n)
            vectors[begin:end].copy_(torch.from_numpy(normalized(_load_matrix(spec, "train", train_rows, begin, end))))
            require_active_lease()
        neighbors = torch.from_numpy(np.asarray(neighbors_np, dtype=np.int32)).cuda()
        model = native.make_model(dimension, seed=binding["model_seed"])
        optimizer = native.optimizer_for(model)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        generator = torch.Generator(device="cuda").manual_seed(binding["sampler_seed"])
        successful, overflow_retries, prior_fit_seconds = 0, 0, 0.0
        if checkpoint_path.exists():
            saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if saved.get("binding_sha256") != binding_sha:
                raise ValueError("checkpoint does not match the full fit binding")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            generator.set_state(saved["sampler_generator"])
            torch.set_rng_state(saved["cpu_rng"])
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
            successful = int(saved["successful_updates"])
            overflow_retries = int(saved["overflow_retries"])
            prior_fit_seconds = float(saved["fit_seconds"])
        if successful > target_updates:
            raise ValueError("checkpoint is beyond the declared fit dose")
        replay_validation = checkpoint_replay_probe(
            torch, native, model, optimizer, scaler, generator, vectors, neighbors,
            out / "checkpoint-replay-probe.pt")
        invocation_start_step = successful
        fit_started = time.monotonic()
        stop_requested = False

        def request_stop(signum, frame):
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)

        def checkpoint() -> None:
            torch.cuda.synchronize()
            temporary = checkpoint_path.with_suffix(".pt.tmp")
            torch.save({"binding_sha256": binding_sha, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                        "sampler_generator": generator.get_state(), "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all(),
                        "successful_updates": successful, "overflow_retries": overflow_retries,
                        "fit_seconds": prior_fit_seconds + time.monotonic() - fit_started}, temporary)
            with temporary.open("rb") as f:
                os.fsync(f.fileno())
            temporary.replace(checkpoint_path)

        report_interval = int(spec.get("report_interval_updates", 1000))
        checkpoint_interval = int(spec.get("checkpoint_interval_updates", 1000))
        history, last_report = [], time.monotonic()
        progress_path = out / "progress.json"
        while successful < target_updates:
            if stop_requested:
                checkpoint()
                write_json(progress_path, {"status": "checkpointed", "successful_updates": successful,
                                           "target_updates": target_updates,
                                           "fit_seconds": prior_fit_seconds + time.monotonic() - fit_started})
                return {"status": "checkpointed", "successful_updates": successful,
                        "target_updates": target_updates, "checkpoint_path": str(checkpoint_path)}
            stats = native.step(model, optimizer, scaler, vectors, native.sample(neighbors, generator))
            successful += 1
            overflow_retries += int(stats["overflow_retries"])
            history.append(float(stats["loss"]))
            if successful % checkpoint_interval == 0 or successful == target_updates:
                checkpoint()
            if successful % report_interval == 0 or successful == target_updates or time.monotonic() - last_report >= 30:
                torch.cuda.synchronize()
                progress = {"status": "training", "dimension": dimension, "rows": n,
                            "successful_updates": successful, "target_updates": target_updates,
                            "updates_per_second": (successful - invocation_start_step) / max(time.monotonic() - fit_started, 1e-6),
                            "fit_seconds": prior_fit_seconds + time.monotonic() - fit_started,
                            "recent_mean_loss": float(np.mean(history)) if history else None,
                            "recent_stats": stats,
                            "observed_device_peak_bytes": torch.cuda.max_memory_reserved(),
                            "updated_utc": datetime.now(timezone.utc).isoformat()}
                write_json(progress_path, progress)
                with (out / "history.jsonl").open("a") as f:
                    f.write(json.dumps(progress) + "\n")
                print(json.dumps(progress), flush=True)
                history.clear()
                last_report = time.monotonic()
            require_active_lease()
        checkpoint()
        fit_seconds = prior_fit_seconds + time.monotonic() - fit_started

        model.eval()
        model_path = out / "model.pt"
        torch.save({"binding": binding, "binding_sha256": binding_sha,
                    "dimension": dimension, "successful_updates": successful,
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, model_path)
        inference_results = {}
        inference_batch_size = int(spec.get("inference_batch_size", 16384))
        for role_name, role in spec["roles"].items():
            count = int(role["rows"])
            role_rows = train_rows if role_name == "train" else _role_rows(role, count)
            # Training uses the already gathered canonical matrix. Inference
            # selectors can be randomly distributed across a large source
            # store, so read them in stable physical order and scatter outputs
            # back into the manifest's declared role order.
            if role_name == "train" and "train_vectors" in spec["inputs"]:
                read_order = np.arange(count, dtype=np.int64)
                selector_processing_order = "canonical gathered training order"
            else:
                read_order = _physical_read_order(role_rows, count)
                selector_processing_order = ("stable physical source-row order; outputs scattered to manifest role order"
                                             if role_rows is not None else "canonical vector order")
            ordered_role_rows = _ordered_selector_rows(role_rows, read_order)
            coords_path = out / "coords" / f"{role_name}.npy"
            coords_path.parent.mkdir(parents=True, exist_ok=True)
            coords = np.lib.format.open_memmap(coords_path, mode="w+", dtype="<f4",
                                               shape=(count, dimension))
            projection_started = time.monotonic()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                for begin in range(0, count, inference_batch_size):
                    end = min(begin + inference_batch_size, count)
                    read_indices = read_order[begin:end]
                    block = normalized(_load_matrix(spec, role_name, ordered_role_rows, begin, end))
                    z = model(torch.from_numpy(block).cuda()).float().cpu().numpy()
                    if not np.isfinite(z).all():
                        raise ValueError(f"nonfinite coordinates in inference role {role_name}")
                    coords[read_indices] = z
                    require_active_lease()
            coords.flush()
            inference_results[role_name] = {
                **_role_identity(spec, role_name, count),
                "coordinates": {"path": str(coords_path), "sha256": sha_file(coords_path),
                                "shape": list(coords.shape), "dtype": "float32",
                                "bytes": coords_path.stat().st_size},
                "projection_seconds": time.monotonic() - projection_started,
                "queries_per_second": count / max(time.monotonic() - projection_started, 1e-9),
                "selector_processing_order": selector_processing_order,
                "read_order_sha256": array_content_sha(read_order),
                "preprocessing": binding["normalization"],
            }
        torch.cuda.synchronize()
        result = {
            **binding, "binding_sha256": binding_sha, "status": "complete",
            "successful_updates": successful, "target_updates": target_updates,
            "overflow_retries": overflow_retries, "fit_seconds": fit_seconds,
            "checkpoint_replay_validation": replay_validation,
            "invocation_wall_seconds": time.monotonic() - started,
            "model_path": str(model_path), "model_sha256": sha_file(model_path),
            "model_state_sha256": native.state_hash(model),
            "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": sha_file(checkpoint_path),
            "inference_roles": inference_results,
            "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
            "gpu_lease_controller_id": lease.get("controller_id"),
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json(complete_path, result)
        write_json(receipt_path, result)
        return result
    except BaseException as exc:
        result = {"status": "failed", "error": repr(exc),
                  "traceback": traceback.format_exc(), "elapsed_seconds": time.monotonic() - started}
        write_json(receipt_path, result)
        return result


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.executable} {Path(__file__).name} SPEC.json", file=sys.stderr)
        return 2
    result = run(sys.argv[1])
    print(json.dumps({k: result.get(k) for k in
                      ("status", "dataset", "dimension", "rows", "successful_updates", "fit_seconds", "error")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") in {"complete", "checkpointed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
