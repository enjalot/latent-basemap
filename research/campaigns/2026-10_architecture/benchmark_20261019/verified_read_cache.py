"""Run frozen public producers with an exact, role-indexed read-only cache.

The frozen producer remains responsible for batching, normalization, GPU
calls, candidate ranking, and scatter order.  This wrapper replaces only its
``open_verified_store`` factory, and only when the requested source identity
matches the cache's independently reviewed source identity.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_json(path: Path, expected_sha: str) -> dict:
    path = Path(path).resolve()
    if not path.is_file() or _sha(path) != expected_sha:
        raise ValueError(f"bound JSON changed: {path}")
    return json.loads(path.read_text())


def _madvise(array) -> None:
    import mmap
    mm = getattr(array, "_mmap", None)
    if mm is not None and not mm.closed and hasattr(mm, "madvise"):
        try:
            mm.madvise(mmap.MADV_DONTNEED)
        except OSError:
            pass


class VerifiedRoleReadCache:
    """A sparse store facade addressed by original global source row IDs."""

    ndim = 2

    def __init__(self, *, shape, dtype, identity, role_bindings):
        self.shape = tuple(int(x) for x in shape)
        self.dtype = np.dtype(dtype)
        if len(self.shape) != 2 or min(self.shape) < 1:
            raise ValueError("cache global shape must be a positive matrix")
        self.identity = identity
        self.read_chunk_rows = 8192
        self._roles = []
        self._closed = False
        all_rows = []
        try:
            for name, binding in sorted(role_bindings.items()):
                selector = np.load(binding["selector_path"], mmap_mode="r", allow_pickle=False)
                vectors = np.load(binding["vectors_path"], mmap_mode="r", allow_pickle=False)
                if (selector.ndim != 1 or selector.dtype.kind not in "iu" or
                        vectors.ndim != 2 or vectors.shape != (len(selector), self.shape[1]) or
                        vectors.dtype != self.dtype or not len(selector) or
                        int(selector.min()) < 0 or int(selector.max()) >= self.shape[0]):
                    raise ValueError(f"cached role has invalid selector/vector shape or dtype: {name}")
                order = np.argsort(selector, kind="stable")
                sorted_rows = np.asarray(selector[order], dtype=np.int64)
                if np.any(sorted_rows[1:] == sorted_rows[:-1]):
                    raise ValueError(f"duplicate global row in cached role: {name}")
                all_rows.append(sorted_rows)
                self._roles.append({"name": name, "selector": selector,
                                    "vectors": vectors, "order": order,
                                    "sorted_rows": sorted_rows})
            joined = np.concatenate(all_rows)
            joined.sort(kind="stable")
            if np.any(joined[1:] == joined[:-1]):
                raise ValueError("ambiguous global row appears in multiple cached roles")
        except BaseException:
            self.close()
            raise

    def __len__(self):
        return self.shape[0]

    def read_rows(self, rows, dtype=None):
        if self._closed:
            raise ValueError("verified read cache is closed")
        rows = np.asarray(rows)
        scalar = rows.ndim == 0
        if scalar:
            rows = rows.reshape(1)
        if rows.ndim != 1 or rows.dtype.kind not in "iu":
            raise ValueError("source selectors must be a one-dimensional integer array")
        rows = rows.astype(np.int64, copy=False)
        if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= self.shape[0]):
            raise ValueError("source selector is outside the global source shape")
        out_dtype = self.dtype if dtype is None else np.dtype(dtype)
        result = np.empty((len(rows), self.shape[1]), dtype=out_dtype)
        found = np.zeros(len(rows), dtype=np.bool_)
        for role in self._roles:
            sorted_rows = role["sorted_rows"]
            positions = np.searchsorted(sorted_rows, rows)
            present = positions < len(sorted_rows)
            if np.any(present):
                safe = np.minimum(positions, len(sorted_rows) - 1)
                present &= sorted_rows[safe] == rows
            if np.any(present):
                request_positions = np.flatnonzero(present)
                cache_positions = role["order"][positions[present]]
                result[request_positions] = role["vectors"][cache_positions]
                found[request_positions] = True
        if not np.all(found):
            missing = rows[np.flatnonzero(~found)[:8]].tolist()
            raise ValueError(f"requested source rows are absent from verified cache: {missing}")
        return result[0] if scalar else result

    def release(self):
        for role in self._roles:
            _madvise(role["vectors"])
            _madvise(role["selector"])

    def close(self):
        if self._closed:
            return
        for role in self._roles:
            for key in ("vectors", "selector"):
                mm = getattr(role.get(key), "_mmap", None)
                if mm is not None and not mm.closed:
                    mm.close()
        self._roles.clear()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class CacheBackedVerifiedStore:
    """Cache row reads with metadata and lifecycle delegated to the verified source."""

    ndim = 2

    def __init__(self, original_store, cache_store, counters):
        self._original_store = original_store
        self._cache_store = cache_store
        self._counters = counters
        self._closed = False
        # The frozen native metadata audit needs the original verification
        # records, offsets, shape, dtype, and identity before it closes this view.
        for name in ("shape", "dtype", "identity", "records", "offsets", "read_chunk_rows"):
            if hasattr(original_store, name):
                setattr(self, name, getattr(original_store, name))

    def __len__(self):
        return len(self._original_store)

    def __getattr__(self, name):
        return getattr(self._original_store, name)

    def read_rows(self, rows, dtype=None):
        row_array = np.asarray(rows)
        self._counters["read_calls"] += 1
        self._counters["requested_rows"] += int(row_array.size if row_array.ndim else 1)
        return self._cache_store.read_rows(rows, dtype=dtype)

    def release(self):
        self._cache_store.release()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._cache_store.close()
        finally:
            self._original_store.close()


def _verify_packet(spec_path: Path, spec: dict):
    wrapper_path = Path(__file__).resolve()
    if (Path(spec["implementation"]["path"]).resolve() != wrapper_path or
            _sha(wrapper_path) != spec["implementation"]["sha256"]):
        raise ValueError("verified read-cache wrapper implementation changed")
    producer_path = Path(spec["producer"]["path"]).resolve()
    if _sha(producer_path) != spec["producer"]["sha256"]:
        raise ValueError("frozen producer source changed")
    producer_spec_path = Path(spec["producer_spec"]["path"]).resolve()
    producer_spec = _read_json(producer_spec_path, spec["producer_spec"]["sha256"])
    consumer_path = Path(spec["cache_consumer"]["path"]).resolve()
    if _sha(consumer_path) != spec["cache_consumer"]["sha256"]:
        raise ValueError("cache verifier implementation changed")
    consumer_spec_path = Path(spec["cache_consumer_spec"]["path"]).resolve()
    consumer_spec = _read_json(consumer_spec_path, spec["cache_consumer_spec"]["sha256"])
    base_search_path = Path(spec["producer_spec"].get("derived_from_path", "")).resolve()
    if (base_search_path != Path(consumer_spec["search_spec_path"]).resolve() or
            spec["producer_spec"].get("derived_from_sha256") != consumer_spec["search_spec_sha256"]):
        raise ValueError("derived producer spec does not name the exact accepted base search spec")
    base_search_spec = _read_json(base_search_path, consumer_spec["search_spec_sha256"])
    expected_producer_spec = dict(base_search_spec)
    expected_producer_spec["output_dir"] = producer_spec.get("output_dir")
    if producer_spec != expected_producer_spec or producer_spec.get("output_dir") == base_search_spec.get("output_dir"):
        raise ValueError("producer spec must preserve the accepted base recipe and change only output_dir")
    if Path(producer_spec["output_dir"]).exists():
        raise FileExistsError("fresh producer output directory already exists")
    stage_path = Path(spec["stage_receipt"]["path"]).resolve()
    if _sha(stage_path) != spec["stage_receipt"]["sha256"]:
        raise ValueError("cache stage receipt changed")
    producer_module_name = spec["producer"].get("module")
    if producer_module_name != "experiments.benchmark_20261019.projection_search":
        raise ValueError("only the reviewed projection_search producer is supported")
    producer = importlib.import_module(producer_module_name)
    if Path(producer.__file__).resolve() != producer_path:
        raise ValueError("producer module path differs from the bound source file")
    if not callable(getattr(producer, "build", None)):
        raise ValueError("frozen producer has no bound build(spec) entry point")
    # Reuse the existing cache verifier; it validates the source, independent
    # role audit, public selectors, cache payload hashes, and normalization proof.
    consumer = importlib.import_module("experiments.benchmark_20261019.staged_projection_search_v2")
    if Path(consumer.__file__).resolve() != consumer_path:
        raise ValueError("imported cache verifier module differs from its bound file")
    source_store_module = importlib.import_module("experiments.benchmark_20261019.source_store")
    source_store_path = Path(spec["source_store_implementation"]["path"]).resolve()
    if (Path(source_store_module.__file__).resolve() != source_store_path or
            _sha(source_store_path) != spec["source_store_implementation"]["sha256"]):
        raise ValueError("imported source-store module differs from its bound implementation")
    receipt_path = Path(spec["receipt_path"]).resolve()
    if receipt_path.exists():
        raise FileExistsError("refusing to overwrite an existing wrapper receipt")
    stage, role_bindings = consumer._verify_stage(
        consumer_spec, producer_spec, stage_path, require_production_qualification=False)
    if (Path(consumer_spec["search_spec_path"]).resolve() != base_search_path or
            consumer_spec["search_spec_sha256"] != spec["producer_spec"]["derived_from_sha256"] or
            Path(consumer_spec["stage_receipt_path"]).resolve() != stage_path or
            consumer_spec["stage_receipt_sha256"] != spec["stage_receipt"]["sha256"]):
        raise ValueError("cache consumer is not bound to the same accepted producer and stage receipt")
    if _sha(producer_spec_path) != spec["producer_spec"]["sha256"]:
        raise ValueError("producer spec changed during preflight")
    if _sha(consumer_spec_path) != spec["cache_consumer_spec"]["sha256"]:
        raise ValueError("cache consumer spec changed during preflight")
    if _sha(stage_path) != spec["stage_receipt"]["sha256"]:
        raise ValueError("stage receipt changed during preflight")

    source = producer_spec["inputs"].get("source_vector_store_manifest")
    if not isinstance(source, dict):
        raise ValueError("frozen producer spec has no verified sharded source identity")
    expected_source = stage.get("source", {})
    for key in ("shape", "dtype", "vector_manifest_path", "vector_manifest_sha256",
                "vector_receipt_path", "vector_receipt_sha256"):
        if key in {"vector_manifest_path", "vector_receipt_path"}:
            if Path(source[key]).resolve() != Path(expected_source[key]).resolve():
                raise ValueError(f"cache source differs from producer source: {key}")
        elif source.get(key) != expected_source.get(key):
            raise ValueError(f"cache source differs from producer source: {key}")

    # The producer's role selectors must be exactly those represented by the
    # cache's manifest roles. Alias resolution comes only from manifest_role.
    manifest_path = Path(producer_spec["role_manifest_path"]).resolve()
    manifest = json.loads(manifest_path.read_text())
    stage_roles = set(role_bindings)
    for query_name in producer_spec["query_roles"]:
        query = producer_spec["roles"][query_name]
        manifest_role = query.get("manifest_role")
        if manifest_role not in stage_roles:
            raise ValueError(f"producer query role is not present in cache: {query_name}")
        binding = role_bindings[manifest_role]
        if (Path(query["store_rows"]).resolve() != Path(binding["selector_path"]).resolve()
                or _sha(Path(query["store_rows"])) != binding["selector_sha256"]
                or Path(query["ids"]).resolve() != Path(binding["stable_ids_path"]).resolve()
                or _sha(Path(query["ids"])) != binding["stable_ids_sha256"]
                or int(query["rows"]) != int(binding["rows"])
                or int(manifest["role_sizes"][manifest_role]) != int(query["rows"])):
            raise ValueError(f"producer query role binding differs from reviewed cache: {query_name}")
    if any("test" in name.lower() for name in producer_spec["query_roles"]):
        raise ValueError("test queries cannot use the public verified-read cache")
    return producer, producer_spec_path, producer_spec, consumer, consumer_spec_path, consumer_spec, stage, role_bindings


def run_frozen_producer(producer, producer_spec_path: Path, source_spec: dict,
                        make_cache_view, counters=None) -> tuple[dict, dict]:
    """Call the frozen build entry point with a fresh view for every store open."""
    source_store_module = importlib.import_module("experiments.benchmark_20261019.source_store")
    original_factory = source_store_module.open_verified_store
    if counters is None:
        counters = {"open_calls": 0, "read_calls": 0, "requested_rows": 0}

    def cache_factory(requested_source, *, read_chunk_rows=8192):
        counters["open_calls"] += 1
        if requested_source != source_spec:
            raise ValueError("frozen producer requested a different source identity")
        return make_cache_view(requested_source, read_chunk_rows, original_factory, counters)

    source_store_module.open_verified_store = cache_factory
    try:
        return producer.build(str(producer_spec_path)), counters
    finally:
        source_store_module.open_verified_store = original_factory


def run(spec_file: str | Path) -> dict:
    spec_path = Path(spec_file).resolve()
    spec_sha = _sha(spec_path)
    spec = json.loads(spec_path.read_text())
    if spec.get("schema") != "benchmark-verified-read-cache-wrapper-v1":
        raise ValueError("unsupported verified read-cache wrapper schema")
    out = Path(spec["receipt_path"]).resolve()
    if out.exists():
        raise FileExistsError("refusing to overwrite an existing wrapper receipt")
    started = time.monotonic()
    stores = []
    counters = {"open_calls": 0, "read_calls": 0, "requested_rows": 0}
    try:
        (producer, producer_spec_path, producer_spec, consumer, consumer_spec_path,
         consumer_spec, stage, role_bindings) = _verify_packet(spec_path, spec)
        source_spec = producer_spec["inputs"]["source_vector_store_manifest"]
        identity = {
            key: source_spec[key] for key in (
                "vector_manifest_path", "vector_manifest_sha256",
                "vector_receipt_path", "vector_receipt_sha256")}
        def make_cache_view(requested_source, read_chunk_rows, original_factory, call_counters):
            original = original_factory(requested_source, read_chunk_rows=read_chunk_rows)
            cache_store = None
            try:
                cache_store = VerifiedRoleReadCache(
                    shape=source_spec["shape"], dtype=source_spec["dtype"],
                    identity=identity, role_bindings=role_bindings)
                overlay = CacheBackedVerifiedStore(original, cache_store, call_counters)
                stores.append(overlay)
                return overlay
            except BaseException:
                if cache_store is not None:
                    cache_store.close()
                original.close()
                raise

        try:
            result, counters = run_frozen_producer(producer, producer_spec_path,
                                                    source_spec, make_cache_view, counters=counters)
        finally:
            for store in stores:
                store.close()
        search_receipt_path = Path(producer_spec["output_dir"]).resolve() / "search_receipt.json"
        search_receipt_sha = _sha(search_receipt_path) if search_receipt_path.is_file() else None
        receipt = {
            "schema": "benchmark-verified-read-cache-execution-v1",
            "status": "complete" if result.get("status") == "complete" and counters["open_calls"] >= 2 else "failed",
            "producer_status": result.get("status"),
            "source_calls": counters,
            "wrapper_spec": {"path": str(spec_path), "sha256": spec_sha},
            "producer": {"module": spec["producer"]["module"],
                         "path": str(Path(producer.__file__).resolve()),
                         "sha256": spec["producer"]["sha256"],
                         "spec_path": str(producer_spec_path),
                         "spec_sha256": spec["producer_spec"]["sha256"],
                         "search_receipt_path": str(search_receipt_path),
                         "search_receipt_sha256": search_receipt_sha},
            "cache_wrapper": {"path": str(Path(__file__).resolve()), "sha256": _sha(Path(__file__).resolve())},
            "cache_consumer": {"path": str(consumer_spec_path),
                               "sha256": spec["cache_consumer_spec"]["sha256"],
                               "implementation_path": str(Path(consumer.__file__).resolve()),
                               "implementation_sha256": spec["cache_consumer"]["sha256"]},
            "source_store_implementation": spec["source_store_implementation"],
            "cache_validation": {
                "manager_review_path": consumer_spec["cache_manager_review_path"],
                "manager_review_sha256": consumer_spec["cache_manager_review_sha256"],
                "independent_role_audit_path": consumer_spec["role_audit_path"],
                "independent_role_audit_sha256": consumer_spec["role_audit_sha256"],
                "stage_implementation_path": consumer_spec["stage_implementation_path"],
                "stage_implementation_sha256": consumer_spec["stage_implementation_sha256"],
                "source_row_digest_identity": stage.get("source_row_digest_identity"),
            },
            "stage_receipt": spec["stage_receipt"],
            "source_identity": {"shape": source_spec["shape"], "dtype": np.dtype(source_spec["dtype"]).str,
                                **{k: source_spec[k] for k in (
                                    "vector_manifest_path", "vector_manifest_sha256",
                                    "vector_receipt_path", "vector_receipt_sha256")}},
            "cache_role_bindings": role_bindings,
            "read_contract": "exact raw source dtype, global source row IDs, requested row order; no normalization or producer batching changed",
            "elapsed_seconds": time.monotonic() - started,
        }
    except BaseException as exc:
        receipt = {"schema": "benchmark-verified-read-cache-execution-v1", "status": "failed",
                   "error": repr(exc), "traceback": traceback.format_exc(),
                   "source_calls": counters,
                   "wrapper_spec": {"path": str(spec_path), "sha256": spec_sha},
                   "cache_wrapper": {"path": str(Path(__file__).resolve()),
                                     "sha256": _sha(Path(__file__).resolve())},
                   "elapsed_seconds": time.monotonic() - started}
    finally:
        for store in stores:
            store.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + f".{os.getpid()}.tmp")
    with tmp.open("x") as stream:
        stream.write(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    try:
        os.link(tmp, out)
    except FileExistsError:
        tmp.unlink(missing_ok=True)
        raise FileExistsError("refusing to overwrite an existing wrapper receipt")
    tmp.unlink()
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    args = parser.parse_args()
    result = run(args.spec)
    print(json.dumps({k: result.get(k) for k in ("status", "producer_status", "source_calls", "error")},
                      sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
