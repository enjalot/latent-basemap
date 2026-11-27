"""Build density-panel exact truth directly from indexed source-role chunks.

Only dev query vectors are opened. Reference vectors are gathered from the
source .npy memmap in selected role chunks; no full train/projection union copy
is materialized. Every saved truth folder binds the role manifest, ordered role
indices/IDs, source-store fingerprint and scorer arithmetic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .schema import validate_manifest
from .test_gate import require_test_gate
from .truth import file_sha256, save_truth
from .truth_gpu import build_truth_gpu
from .source_store import open_verified_store


class IndexedEmbeddingRole:
    """Array-like view mapping role positions to source embedding-store rows."""
    def __init__(self, embeddings: np.ndarray, source_rows: np.ndarray,
                 gather_chunk_rows: int = 16384):
        self.embeddings = embeddings
        self.source_rows = source_rows
        self.gather_chunk_rows = int(gather_chunk_rows)
        if self.gather_chunk_rows <= 0:
            raise ValueError("gather_chunk_rows must be positive")
        if embeddings.ndim != 2 or source_rows.ndim != 1:
            raise ValueError("embedding store must be 2D and role rows must be 1D")
        if len(source_rows) and (int(np.min(source_rows)) < 0 or int(np.max(source_rows)) >= len(embeddings)):
            raise ValueError("role row index lies outside the embedding store")
        self.shape = (len(source_rows), embeddings.shape[1])
        self.ndim = 2
        self.dtype = embeddings.dtype

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, item):
        rows = np.asarray(self.source_rows[item])
        if hasattr(self.embeddings, "read_rows"):
            loaded = np.asarray(self.embeddings.read_rows(rows, dtype=np.float32), dtype=np.float32)
            if not np.isfinite(loaded).all():
                raise ValueError("source reference vectors must be finite")
            return loaded
        if rows.ndim == 0:
            loaded = np.asarray(self.embeddings[int(rows)], dtype=np.float32)
            if not np.isfinite(loaded).all():
                raise ValueError("source reference vectors must be finite")
            self._release_source_pages()
            return loaded
        # Preserve role order while issuing source-store reads in ascending
        # physical row order, which avoids a random-page access pattern.
        # Sort the role tile once for physical-order reads, then gather a small
        # subchunk at a time. A single vectorized gather across 262k sparse rows
        # can fault several GiB of pages from the 37 GiB source mmap before the
        # kernel has a chance to reclaim them.
        order = np.argsort(rows, kind="stable")
        sorted_rows = rows[order]
        result = np.empty((len(rows), self.shape[1]), dtype=np.float32)
        for start in range(0, len(rows), self.gather_chunk_rows):
            stop = min(start + self.gather_chunk_rows, len(rows))
            loaded = np.asarray(self.embeddings[sorted_rows[start:stop]], dtype=np.float32)
            if not np.isfinite(loaded).all():
                raise ValueError("source reference vectors must be finite")
            result[order[start:stop]] = loaded
            del loaded
            # The source vectors are scattered across a large read-only mmap.
            # Release touched file pages after each small independent FP32 copy
            # so multi-pass exact scans remain within the host-memory cap.
            self._release_source_pages()
        return result

    def _release_source_pages(self):
        if hasattr(self.embeddings, "release"):
            self.embeddings.release()
            return
        mapped = getattr(self.embeddings, "_mmap", None)
        if mapped is not None and hasattr(mapped, "madvise"):
            import mmap
            mapped.madvise(mmap.MADV_DONTNEED)

    def __array__(self, dtype=None, copy=None):
        # build_truth_gpu calls this only when the full FP32 role fits the
        # explicitly configured resident-reference budget.
        value = self[:]
        if dtype is not None:
            value = value.astype(dtype, copy=False)
        if copy:
            value = value.copy()
        return value


def _resolve(manifest_path: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else manifest_path.parent / path


def _sha(path: Path) -> str:
    return file_sha256(path)


def _store_witness(value: Any, *, resolved_path: str, digest: str, size: int) -> bool:
    """Find the exact source-store path/SHA/size tuple in its signed-by-hash receipt."""
    if isinstance(value, dict):
        got_sha = value.get("sha256") or value.get("file_sha256")
        got_size = value.get("bytes") or value.get("size_bytes")
        got_path = value.get("path") or value.get("file")
        if got_sha == digest and int(got_size or -1) == size:
            if got_path is None or str(Path(got_path).resolve()) == resolved_path:
                return True
        return any(_store_witness(child, resolved_path=resolved_path,
                                  digest=digest, size=size)
                   for child in value.values())
    if isinstance(value, list):
        return any(_store_witness(child, resolved_path=resolved_path,
                                  digest=digest, size=size) for child in value)
    return False


def _physical_reference_order(ref_rows: np.ndarray, ref_ids: np.ndarray
                             ) -> tuple[np.ndarray, np.ndarray]:
    """Return source-row-sorted selectors while keeping stable IDs aligned."""
    rows = np.asarray(ref_rows, dtype=np.int64)
    ids = np.asarray(ref_ids, dtype=np.int64)
    if rows.ndim != 1 or ids.ndim != 1 or rows.shape != ids.shape:
        raise ValueError("reference source rows and stable IDs must be aligned 1D arrays")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("reference population contains duplicate stable IDs")
    if np.any(rows < 0):
        raise ValueError("reference source rows must be nonnegative")
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    if len(sorted_rows) > 1 and np.any(sorted_rows[1:] == sorted_rows[:-1]):
        raise ValueError("reference population contains duplicate source rows")
    return sorted_rows, ids[order]


def _stage_reference_vectors(embeddings, source_rows: np.ndarray, *,
                             max_bytes: int, chunk_rows: int = 8192):
    """Copy one ordered reference role into bounded host RAM in source dtype.

    Selectors are already in physical source-row order. This one-time gather
    releases mmap pages as it progresses; the dense copy is reused by exact
    CUDA passes and scalar witnesses. Returns ``(None, metadata)`` if the
    explicit byte cap is too small.
    """
    rows = np.asarray(source_rows, dtype=np.int64)
    needed = len(rows) * int(embeddings.shape[1]) * np.dtype(embeddings.dtype).itemsize
    metadata = {"enabled": False, "bytes": int(needed), "limit_bytes": int(max_bytes),
                "dtype": str(embeddings.dtype), "rows": int(len(rows)),
                "chunk_rows": int(chunk_rows), "seconds": 0.0,
                "order": "physical source row"}
    if max_bytes < 0 or chunk_rows <= 0:
        raise ValueError("staging byte limit must be nonnegative and chunk rows positive")
    if needed > max_bytes:
        return None, metadata
    started = time.monotonic()
    staged = np.empty((len(rows), int(embeddings.shape[1])), dtype=embeddings.dtype)
    for start in range(0, len(rows), chunk_rows):
        stop = min(start + chunk_rows, len(rows))
        selected = rows[start:stop]
        if hasattr(embeddings, "read_rows"):
            block = embeddings.read_rows(selected, dtype=embeddings.dtype)
        else:
            block = np.asarray(embeddings[selected])
        if block.shape != (stop - start, int(embeddings.shape[1])):
            raise ValueError("staged source block has an unexpected shape")
        if block.dtype != np.dtype(embeddings.dtype):
            raise ValueError("staged source block changed the registered source dtype")
        if not np.isfinite(block).all():
            raise ValueError("source reference vectors must be finite")
        staged[start:stop] = block
        del block
    metadata.update({"enabled": True, "seconds": time.monotonic() - started,
                     "sha256": hashlib.sha256(np.ascontiguousarray(staged).view(np.uint8)).hexdigest(),
                     "byte_identical_source_dtype": True})
    return staged, metadata


def _select_query_prefix(role_rows: np.ndarray, role_ids: np.ndarray,
                         prefix_rows: int | None):
    """Select an ordered query prefix without exposing any other role values."""
    rows, ids = np.asarray(role_rows), np.asarray(role_ids)
    if rows.ndim != 1 or ids.ndim != 1 or rows.shape != ids.shape:
        raise ValueError("query source rows and stable IDs must be aligned 1D arrays")
    if prefix_rows is None:
        return rows, ids
    count = int(prefix_rows)
    if count < 1 or count > len(rows):
        raise ValueError("query prefix count must be within the registered role")
    return rows[:count], ids[:count]


def _validate_source_binding(manifest_path: Path, manifest: dict[str, Any],
                             embedding_path: Path) -> dict[str, Any]:
    declared = manifest.get("source_store_identity")
    required = {"path", "bytes", "mtime_ns", "sha256",
                "verification_receipt_path", "verification_receipt_sha256"}
    if not isinstance(declared, dict) or not required.issubset(declared):
        raise ValueError("verified source store needs stat and upstream receipt identity")
    stat_now = embedding_path.stat()
    if str(embedding_path.resolve()) != str(Path(declared["path"]).resolve()):
        raise ValueError("source store identity path mismatch")
    if stat_now.st_size != int(declared["bytes"]) or stat_now.st_mtime_ns != int(declared["mtime_ns"]):
        raise ValueError("source store size/mtime changed since identity verification")
    witness_path = Path(declared["verification_receipt_path"]).resolve()
    witness_sha = _sha(witness_path)
    if witness_sha != declared["verification_receipt_sha256"]:
        raise ValueError("source store verification receipt SHA mismatch")
    witness = json.loads(witness_path.read_text())
    if not _store_witness(witness, resolved_path=str(embedding_path.resolve()),
                          digest=str(declared["sha256"]), size=stat_now.st_size):
        raise ValueError("upstream receipt does not bind source-store path/SHA/size")
    return {"path": str(embedding_path.resolve()), "bytes": stat_now.st_size,
            "mtime_ns": stat_now.st_mtime_ns, "upstream_sha256": declared["sha256"],
            "verification_receipt_path": str(witness_path),
            "verification_receipt_sha256": witness_sha}


def _canonical_metric(declared: str) -> str:
    text = str(declared).lower()
    if text.startswith("cosine"):
        return "cosine"
    if text.startswith("squared_l2") or text.startswith("euclidean"):
        return "squared_l2"
    raise ValueError(f"unsupported source metric declaration {declared!r}")


def _role_arrays(manifest_path: Path, manifest: dict[str, Any], role: str):
    rows_path = _resolve(manifest_path, manifest["role_arrays"][role])
    ids_path = _resolve(manifest_path, manifest["role_id_arrays"][role])
    rows = np.load(rows_path, mmap_mode="r", allow_pickle=False)
    ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
    if len(rows) != manifest["role_sizes"][role] or len(ids) != len(rows):
        raise ValueError(f"role {role} sizes disagree with its manifest")
    expected_rows = manifest.get("role_array_sha256", {}).get(role)
    expected_ids = manifest.get("role_id_sha256", {}).get(role)
    if manifest.get("identity_status") == "verified" and (not expected_rows or not expected_ids):
        raise ValueError(f"verified role {role} must declare index and stable-ID artifact hashes")
    if expected_rows and _sha(rows_path) != expected_rows:
        raise ValueError(f"role index artifact hash mismatch: {role}")
    if expected_ids and _sha(ids_path) != expected_ids:
        raise ValueError(f"role stable-ID artifact hash mismatch: {role}")
    return rows, ids, rows_path, ids_path


def _pairings():
    pairs = [(f"ref-train-{size}", [f"train_{size}"]) for size in ("512k", "2m", "4m")]
    pairs.append(("ref-heldout", ["ref_heldout"]))
    for train, proj, label in (("train_512k", "proj_1m", "3x-train-512k"),
                               ("train_2m", "proj_4m", "3x-train-2m"),
                               ("train_4m", "proj_8m", "3x-train-4m")):
        pairs.append((label, [train, proj]))
    return pairs


def _canonical_panel(label: str) -> str:
    return {
        "ref-heldout": "ref_heldout_1000000",
        "3x-train-512k": "train_union_proj_3x",
        "ref-train-2m": "ref_train_2m",
        "3x-train-2m": "train_union_proj_3x_2m",
        "ref-train-4m": "ref_train_4m",
        "3x-train-4m": "train_union_proj_3x_4m",
    }.get(label, label)


def _open_verified_source_store(manifest_path: Path, source: dict[str, Any]):
    """Open the source adapter and bind whichever registered storage layout it uses."""
    embedding_path = _resolve(manifest_path, source["embedding_path"]) if source.get("embedding_path") else None
    if embedding_path is not None and not embedding_path.is_file():
        raise FileNotFoundError(embedding_path)
    embeddings = open_verified_store(source, read_chunk_rows=8192)
    binding = dict(embeddings.identity)
    if embedding_path is not None:
        stat_now = embedding_path.stat()
        binding.update({"path": str(embedding_path), "bytes": stat_now.st_size,
                        "mtime_ns": stat_now.st_mtime_ns})
    upstream_sha = source.get("source_store_identity", {}).get("sha256")
    if upstream_sha:
        binding["upstream_sha256"] = upstream_sha
    if list(embeddings.shape) != list(source["shape"]) or embeddings.dtype != np.dtype(source["dtype"]):
        embeddings.close()
        raise ValueError("source store shape/dtype does not match verified source manifest")
    return embeddings, binding, embedding_path


def build_density_truth(manifest_path: str | Path, output_dir: str | Path, *,
                        query_batch=128, reference_chunk_rows=262144,
                        max_resident_reference_bytes=4 * 1024**3,
                        max_staged_reference_bytes=0, staging_chunk_rows=8192,
                        audit_query_count=4, global_audit_query_count=4,
                        only_panels: list[str] | None = None,
                        query_role="dev_queries", query_prefix_rows: int | None = None,
                        training_size: int | None = None,
                        test_gate_specs: dict[str, dict[str, Any]] | None = None,
                        test_artifacts: dict[str, str] | None = None) -> dict[str, Any]:
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest, require_verified=True)
    source = manifest["source"]
    registered_pairs = _pairings()
    if only_panels is not None:
        unknown = sorted(set(only_panels) - {label for label, _ in registered_pairs})
        if unknown:
            raise ValueError(f"unknown registered reference panels: {unknown}")
        registered_pairs = [(label, roles) for label, roles in registered_pairs if label in set(only_panels)]
        if len(registered_pairs) != len(set(only_panels)):
            raise ValueError("requested reference panel is missing or duplicated")
    test_gate_receipts = {}
    if query_role == "test_queries":
        if training_size is None or training_size <= 0:
            raise ValueError("test truth requires an explicit positive training_size")
        if query_prefix_rows is not None:
            raise ValueError("sealed test truth must use the complete frozen test query role")
        if not test_gate_specs:
            raise ValueError("test truth requires a hash-bound gate spec for each reference panel")
        # Verify every requested test operation before opening the source store
        # or materializing any query/reference vectors.
        for label, _ in registered_pairs:
            if label not in test_gate_specs:
                raise ValueError(f"test truth has no gate spec for reference panel {label}")
            panel_training_size = (0 if _canonical_panel(label) == "ref_heldout_1000000"
                                   else int(training_size))
            test_gate_receipts[label] = require_test_gate(
                test_gate_specs[label], purpose="truth", dataset=manifest["dataset_id"],
                role_manifest_path=manifest_path,
                context={"reference_panel": _canonical_panel(label),
                         "training_size": panel_training_size},
                artifacts=test_artifacts or {})
    elif test_gate_specs or test_artifacts:
        raise ValueError("test gate parameters may only be used for the sealed test role")
    manifest_sha256 = _sha(manifest_path)
    embeddings, store_binding, embedding_path = _open_verified_source_store(manifest_path, source)
    if query_role not in {"dev_queries", "train_512k", "train_2m", "train_4m", "test_queries"}:
        raise ValueError("truth query role must be a registered development or training role")
    query_rows_all, query_ids_all, query_rows_path, query_ids_path = _role_arrays(
        manifest_path, manifest, query_role)
    query_rows, query_ids = _select_query_prefix(query_rows_all, query_ids_all,
                                                query_prefix_rows)
    query_view = IndexedEmbeddingRole(embeddings, query_rows)
    # The dev role is small (4,096 rows); materialize only this query panel.
    query_vectors = query_view[:]
    query_ids = np.asarray(query_ids, dtype=np.int64)
    metric = _canonical_metric(source.get("metric"))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows_by_role: dict[str, tuple[np.ndarray, np.ndarray, Path, Path]] = {}
    pair_receipts = []
    for label, component_roles in registered_pairs:
        components = []
        for role in component_roles:
            if role not in rows_by_role:
                rows_by_role[role] = _role_arrays(manifest_path, manifest, role)
            components.append(rows_by_role[role])
        ref_rows = (components[0][0] if len(components) == 1 else
                    np.concatenate([part[0] for part in components]).astype(np.int64, copy=False))
        ref_ids = (np.asarray(components[0][1], dtype=np.int64) if len(components) == 1 else
                   np.concatenate([np.asarray(part[1], dtype=np.int64) for part in components]))
        if query_role == "test_queries":
            expected_reference_count = sum(int(manifest["role_sizes"][role])
                                            for role in component_roles)
            if len(ref_ids) != expected_reference_count:
                raise ValueError(f"test reference panel {label} has {len(ref_ids)} IDs; role manifest declares {expected_reference_count}")
            if _canonical_panel(label) != "ref_heldout_1000000":
                training_roles = [role for role in component_roles if role.startswith("train_")]
                if len(training_roles) != 1 or int(manifest["role_sizes"][training_roles[0]]) != int(training_size):
                    raise ValueError(f"test reference panel {label} is not bound to the requested training size {training_size}")
                expected_panel_count = int(training_size) * (3 if len(component_roles) > 1 else 1)
                if expected_reference_count != expected_panel_count:
                    raise ValueError(f"test reference panel {label} has {expected_reference_count} references; expected {expected_panel_count} for training size {training_size}")
        # Globally order the selector by physical source-store row. This keeps
        # each subsequent streamed pass local to the store instead of sweeping
        # the 37 GiB mmap repeatedly through role-order-random rows. Stable IDs
        # remain the truth keys and the population itself is unchanged.
        try:
            ref_rows, ref_ids = _physical_reference_order(ref_rows, ref_ids)
        except ValueError as exc:
            raise ValueError(f"invalid reference union {label}: {exc}") from exc
        ref_view = IndexedEmbeddingRole(embeddings, ref_rows)
        staged_reference, staging_receipt = _stage_reference_vectors(
            embeddings, ref_rows, max_bytes=max_staged_reference_bytes,
            chunk_rows=staging_chunk_rows)
        if staged_reference is not None:
            # Preserve the registered source dtype in host staging. The CUDA
            # scorer converts each tile to FP32 before applying its declared
            # exhaustive arithmetic.
            ref_view = staged_reference
        truth = build_truth_gpu(query_vectors, ref_view, query_ids, ref_ids,
                                metric, k=15, query_batch=query_batch,
                                reference_chunk_rows=reference_chunk_rows,
                                max_resident_reference_bytes=max_resident_reference_bytes,
                                audit_query_count=audit_query_count,
                                global_audit_query_count=global_audit_query_count)
        if not truth["cuda_receipt"]["global_scalar_witnesses"]["passed"]:
            raise AssertionError(f"full-reference scalar witnesses failed for {label}")
        role_file_hashes = {}
        for role, (_, _, rows_path, ids_path) in zip(component_roles, components):
            role_file_hashes[role] = {"rows_sha256": _sha(rows_path), "ids_sha256": _sha(ids_path)}
        truth.update({
            "dataset_id": manifest["dataset_id"], "manifest_id": manifest["manifest_id"],
            "manifest_file_sha256": manifest_sha256,
            "identity_status": manifest["identity_status"],
            "query_role": query_role, "query_role_rows_sha256": _sha(query_rows_path),
            "query_role_ids_sha256": _sha(query_ids_path),
            "query_selection": {"rule": "ordered role prefix" if query_prefix_rows is not None else "full registered role",
                                "rows": int(len(query_ids)),
                                "selected_rows_order_sha256": hashlib.sha256(np.ascontiguousarray(query_rows).view(np.uint8)).hexdigest(),
                                "selected_ids_order_sha256": hashlib.sha256(np.ascontiguousarray(query_ids).view(np.uint8)).hexdigest()},
            "reference_role": label, "reference_component_roles": component_roles,
            "reference_count": int(len(ref_ids)),
            "reference_role_artifact_sha256": role_file_hashes,
            "reference_staging": staging_receipt,
            "source_store": store_binding,
            "source_fingerprint": source,
            "source_embedding_path": str(embedding_path) if embedding_path is not None else None,
            "source_embedding_shape": list(embeddings.shape),
            "source_embedding_dtype": str(embeddings.dtype),
            "source_metric": metric, "source_metric_declaration": source["metric"],
            "preprocessing": source.get("preprocessing"),
            "role_source_row_order": "globally increasing physical source-store row; role set unchanged",
            "reference_source_rows_order_sha256": hashlib.sha256(
                np.ascontiguousarray(ref_rows).view(np.uint8)).hexdigest(),
            "reference_ids_ordered_sha256": hashlib.sha256(
                np.ascontiguousarray(ref_ids).view(np.uint8)).hexdigest(),
            "training_size": (0 if _canonical_panel(label) == "ref_heldout_1000000"
                              else int(training_size)) if query_role == "test_queries" else None,
            "test_embeddings_opened": query_role == "test_queries",
            "test_query_vectors_opened": query_role == "test_queries",
        })
        if query_role == "test_queries":
            truth["test_gate"] = test_gate_receipts[label]
        target = out / manifest["dataset_id"] / f"{query_role}__{label}"
        saved = save_truth(truth, target)
        pair_receipt = {"query_role": query_role, "reference_role": label,
                        "reference_component_roles": component_roles,
                        "truth_dir": str(target), "manifest_id": manifest["manifest_id"],
                        "truth_ids": int(len(truth["ids"])),
                        "query_count": int(len(query_ids)),
                        "reference_count": int(len(ref_ids)),
                        "test_gate": test_gate_receipts.get(label),
                        "global_scalar_witnesses": truth["cuda_receipt"]["global_scalar_witnesses"],
                        "cuda_receipt": truth["cuda_receipt"],
                        "truth_metadata_sha256": _sha(target / "truth.json")}
        pair_receipts.append(pair_receipt)
    code_files = [Path(__file__).resolve(), Path(__file__).with_name("truth_gpu.py").resolve(),
                  Path(__file__).with_name("source_store.py").resolve(),
                  Path(__file__).with_name("truth.py").resolve()]
    config = {"query_batch": query_batch, "reference_chunk_rows": reference_chunk_rows,
              "max_resident_reference_bytes": max_resident_reference_bytes,
              "max_staged_reference_bytes": max_staged_reference_bytes,
              "staging_chunk_rows": staging_chunk_rows,
              "audit_query_count": audit_query_count,
              "global_audit_query_count": global_audit_query_count,
              "only_panels": [label for label, _ in registered_pairs],
              "query_role": query_role, "query_prefix_rows": query_prefix_rows,
              "training_size": training_size}
    receipt = {"schema": "benchmark-density-truth-build-v2", "dataset_id": manifest["dataset_id"],
               "manifest_id": manifest["manifest_id"], "identity_status": manifest["identity_status"],
               "manifest_file_sha256": manifest_sha256, "source_store": store_binding,
               "query_role": query_role, "query_prefix_rows": query_prefix_rows,
               "test_vectors_opened": query_role == "test_queries",
               "test_gate_receipts": test_gate_receipts,
               "metric": metric, "source_metric_declaration": source["metric"], "k": 15,
               "config": config,
               "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True,
                                                              separators=(",", ":")).encode()).hexdigest(),
               "code_sha256": {str(path): _sha(path) for path in code_files},
               "pairs": pair_receipts}
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True,
                                                           separators=(",", ":")).encode()).hexdigest()
    (out / manifest["dataset_id"] / "density_truth_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--query-batch", type=int, default=128)
    parser.add_argument("--reference-tile", type=int, default=262144)
    parser.add_argument("--resident-reference-bytes", type=int, default=4 * 1024**3)
    parser.add_argument("--stage-reference-bytes", type=int, default=0,
                        help="maximum host bytes for a source-dtype reference staging copy")
    parser.add_argument("--staging-chunk-rows", type=int, default=8192)
    parser.add_argument("--query-role", choices=("dev_queries", "train_512k", "train_2m", "train_4m", "test_queries"),
                        default="dev_queries")
    parser.add_argument("--query-prefix-rows", type=int,
                        help="use the first N ordered IDs in the query role; default uses the full role")
    parser.add_argument("--audit-queries", type=int, default=4)
    parser.add_argument("--global-audit-queries", type=int, default=4)
    parser.add_argument("--reference-panel", action="append", dest="reference_panels",
                        help="score only one or more registered panels (repeat flag); default scores all")
    parser.add_argument("--training-size", type=int,
                        help="frozen fitted training size required for sealed test truth")
    parser.add_argument("--test-gate-spec", action="append", default=[], metavar="PANEL=JSON",
                        help="hash-bound manager gate spec for this sealed test truth panel")
    parser.add_argument("--test-artifact", action="append", default=[], metavar="NAME=PATH",
                        help="actual consumed artifact binding required by the manager gate")
    args = parser.parse_args()
    def parse_bindings(values, label):
        result = {}
        for value in values:
            if "=" not in value:
                parser.error(f"{label} must be NAME=VALUE")
            key, val = value.split("=", 1)
            if key in result:
                parser.error(f"duplicate {label} key: {key}")
            result[key] = val
        return result
    gate_specs = {}
    for panel, path_text in parse_bindings(args.test_gate_spec, "--test-gate-spec").items():
        gate_specs[panel] = json.loads(Path(path_text).read_text())
    receipt = build_density_truth(args.manifest, args.out,
                                  query_batch=args.query_batch,
                                  reference_chunk_rows=args.reference_tile,
                                  max_resident_reference_bytes=args.resident_reference_bytes,
                                  max_staged_reference_bytes=args.stage_reference_bytes,
                                  staging_chunk_rows=args.staging_chunk_rows,
                                  audit_query_count=args.audit_queries,
                                  global_audit_query_count=args.global_audit_queries,
                                  only_panels=args.reference_panels,
                                  query_role=args.query_role,
                                  query_prefix_rows=args.query_prefix_rows,
                                  training_size=args.training_size,
                                  test_gate_specs=gate_specs,
                                  test_artifacts=parse_bindings(args.test_artifact, "--test-artifact"))
    print(json.dumps({"dataset_id": receipt["dataset_id"], "pairs": len(receipt["pairs"]),
                      "receipt_sha256": receipt["receipt_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
