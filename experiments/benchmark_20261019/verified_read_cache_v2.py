"""Dataset-neutral public-source cache wrapper for frozen source search.

The registered ``projection_search.build`` implementation remains the sole
owner of selector batching, FP32 normalization, GPU search, reranking, and
scatter order. This adapter changes only the verified source-store factory,
serving exact raw rows by their original global source-row IDs.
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

from . import verified_read_cache as _cache_facade


SCHEMA = "benchmark-verified-read-cache-wrapper-v2"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_bound_json(path: Path, expected_sha: str) -> dict:
    path = Path(path).resolve()
    if not path.is_file() or _sha(path) != expected_sha:
        raise ValueError(f"bound JSON changed: {path}")
    return json.loads(path.read_text())


def _producer_status(result: dict, counters: dict, search_receipt_sha: str | None) -> str:
    return ("complete" if result.get("status") == "complete"
            and int(counters.get("open_calls", 0)) >= 2
            and bool(search_receipt_sha) else "failed")


def _resolve_role_contract(producer_spec: dict, manifest: dict,
                           cache_roles: tuple[str, ...]) -> tuple[tuple[str, ...], dict[str, str]]:
    requested = []
    aliases = {}
    roles = producer_spec.get("roles", {})
    queries = producer_spec.get("query_roles", [])
    if not queries or len(set(queries)) != len(queries):
        raise ValueError("producer query_roles must be a nonempty unique list")
    for name in queries:
        if "test" in name.lower():
            raise ValueError("test query roles cannot use the public verified-read cache")
        role = roles.get(name)
        if not isinstance(role, dict):
            raise ValueError(f"producer role is missing: {name}")
        manifest_role = role.get("manifest_role")
        if not manifest_role or manifest_role not in manifest.get("role_sizes", {}):
            raise ValueError(f"producer role has no audited manifest_role: {name}")
        if manifest_role in requested:
            continue
        requested.append(manifest_role)
        if manifest_role not in cache_roles:
            # The only supported alias is a registered smaller projection that
            # is an exact selector+ID prefix of its staged larger role. The
            # generic verifier proves that prefix before returning bindings.
            if manifest_role == "proj_1m" and "proj_4m" in cache_roles:
                aliases[manifest_role] = "proj_4m"
            else:
                raise ValueError(f"requested role is absent from staged public cache: {manifest_role}")
    return tuple(requested), aliases


def verify_packet(spec_path: str | Path, spec: dict):
    """Validate every producer, source, and reviewed cache binding pre-run."""
    wrapper_path = Path(__file__).resolve()
    if (Path(spec.get("implementation", {}).get("path", "")).resolve() != wrapper_path
            or _sha(wrapper_path) != spec.get("implementation", {}).get("sha256")):
        raise ValueError("v2 wrapper implementation path/SHA changed")
    facade_path = Path(_cache_facade.__file__).resolve()
    if (_sha(facade_path) != spec.get("cache_facade", {}).get("sha256")
            or Path(spec.get("cache_facade", {}).get("path", "")).resolve() != facade_path):
        raise ValueError("bound cache read facade changed")

    producer_record = spec["producer"]
    producer_path = Path(producer_record["path"]).resolve()
    if _sha(producer_path) != producer_record["sha256"]:
        raise ValueError("frozen producer source changed")
    projection_record = spec["projection_search_implementation"]
    if (producer_record.get("module") != "experiments.benchmark_20261019.projection_search"
            or Path(projection_record.get("path", "")).resolve() != producer_path
            or projection_record.get("sha256") != producer_record["sha256"]):
        raise ValueError("only the exact reviewed projection_search implementation is supported")
    producer = importlib.import_module(producer_record["module"])
    if (Path(producer.__file__).resolve() != producer_path
            or not callable(getattr(producer, "build", None))):
        raise ValueError("producer module does not match the frozen build(spec) contract")

    producer_spec_record = spec["producer_spec"]
    producer_spec_path = Path(producer_spec_record["path"]).resolve()
    producer_spec = _read_bound_json(producer_spec_path, producer_spec_record["sha256"])
    base_path = Path(producer_spec_record["derived_from_path"]).resolve()
    base_spec = _read_bound_json(base_path, producer_spec_record["derived_from_sha256"])
    expected = dict(base_spec)
    expected["output_dir"] = producer_spec.get("output_dir")
    if (producer_spec != expected or not producer_spec.get("output_dir")
            or Path(producer_spec["output_dir"]).resolve() == Path(base_spec["output_dir"]).resolve()):
        raise ValueError("producer spec must preserve the accepted recipe and change only output_dir")
    if Path(producer_spec["output_dir"]).exists():
        raise FileExistsError("fresh producer output directory already exists")

    store_record = spec["source_store_implementation"]
    source_store = importlib.import_module("experiments.benchmark_20261019.source_store")
    store_path = Path(source_store.__file__).resolve()
    if (store_path != Path(store_record["path"]).resolve()
            or _sha(store_path) != store_record["sha256"]):
        raise ValueError("imported verified source-store implementation changed")

    source_spec = producer_spec.get("inputs", {}).get("source_vector_store_manifest")
    if not isinstance(source_spec, dict):
        raise ValueError("producer lacks the registered sharded source-store identity")
    manifest_record = spec["role_manifest"]
    manifest_path = Path(manifest_record["path"]).resolve()
    manifest = _read_bound_json(manifest_path, manifest_record["sha256"])
    if manifest.get("manifest_id") != producer_spec.get("role_manifest_id"):
        raise ValueError("producer and role manifest IDs differ")
    required_roles, aliases = _resolve_role_contract(
        producer_spec, manifest, tuple(spec["cache_roles"]))

    consumer_record = spec["cache_verifier"]
    consumer_path = Path(consumer_record["path"]).resolve()
    if _sha(consumer_path) != consumer_record["sha256"]:
        raise ValueError("generic public cache verifier changed")
    consumer = importlib.import_module(consumer_record["module"])
    if Path(consumer.__file__).resolve() != consumer_path:
        raise ValueError("imported generic verifier differs from its bound module")

    cache = spec["cache"]
    verified = consumer.verify_public_role_cache(
        stage_receipt_path=cache["stage_receipt_path"],
        stage_receipt_sha256=cache["stage_receipt_sha256"],
        manifest_path=manifest_path,
        manifest_sha256=manifest_record["sha256"],
        role_audit_path=spec["role_audit"]["path"],
        role_audit_sha256=spec["role_audit"]["sha256"],
        cache_review_path=cache["manager_review_path"],
        cache_review_sha256=cache["manager_review_sha256"],
        stage_implementation_path=cache["stage_implementation_path"],
        stage_implementation_sha256=cache["stage_implementation_sha256"],
        projection_search_path=spec["projection_search_implementation"]["path"],
        projection_search_sha256=spec["projection_search_implementation"]["sha256"],
        source_store_path=store_path,
        source_store_sha256=store_record["sha256"],
        required_roles=required_roles,
        role_aliases=aliases)

    for key in ("shape", "dtype", "vector_manifest_path", "vector_manifest_sha256",
                "vector_receipt_path", "vector_receipt_sha256"):
        left, right = source_spec.get(key), manifest.get("source", {}).get(key)
        if key.endswith("_path"):
            if Path(str(left)).resolve() != Path(str(right)).resolve():
                raise ValueError(f"producer source differs from manifest: {key}")
        elif left != right:
            raise ValueError(f"producer source differs from manifest: {key}")

    # The accepted producer contract must read exactly the audited role arrays.
    for name in producer_spec["query_roles"]:
        query = producer_spec["roles"][name]
        manifest_role = query["manifest_role"]
        binding = verified["role_bindings"][manifest_role]
        selector_path = (manifest_path.parent / manifest["role_arrays"][manifest_role]).resolve()
        ids_path = (manifest_path.parent / manifest["role_id_arrays"][manifest_role]).resolve()
        if (Path(query["store_rows"]).resolve() != selector_path
                or Path(query["ids"]).resolve() != ids_path
                or int(query["rows"]) != int(binding["requested_rows"])):
            raise ValueError(f"producer selector/ID role differs from reviewed cache: {name}")

    receipt_path = Path(spec["receipt_path"]).resolve()
    if receipt_path.exists():
        raise FileExistsError("refusing to overwrite a v2 wrapper receipt")
    return producer, producer_spec_path, producer_spec, source_store, source_spec, verified, consumer


def _run_build(producer, producer_spec_path: Path, source_store_module,
               source_spec: dict, role_bindings: dict,
               counters: dict | None = None) -> tuple[dict, dict]:
    original_factory = source_store_module.open_verified_store
    if counters is None:
        counters = {"open_calls": 0, "read_calls": 0, "requested_rows": 0}
    stores = []

    def factory(requested_source, *, read_chunk_rows=8192):
        counters["open_calls"] += 1
        if requested_source != source_spec:
            raise ValueError("frozen producer requested a different source identity")
        original = original_factory(requested_source, read_chunk_rows=read_chunk_rows)
        cache_store = None
        try:
            cache_store = _cache_facade.VerifiedRoleReadCache(
                shape=source_spec["shape"], dtype=source_spec["dtype"],
                identity=requested_source, role_bindings=role_bindings)
            view = _cache_facade.CacheBackedVerifiedStore(original, cache_store, counters)
            stores.append(view)
            return view
        except BaseException:
            if cache_store is not None:
                cache_store.close()
            original.close()
            raise

    source_store_module.open_verified_store = factory
    try:
        result = producer.build(str(producer_spec_path))
    finally:
        source_store_module.open_verified_store = original_factory
        # The producer may fail after opening one or more views. Own their
        # cleanup here so exceptions cannot strand cache/source mmaps.
        for store in stores:
            store.close()
    return result, counters


def run(spec_file: str | Path) -> dict:
    spec_path = Path(spec_file).resolve()
    started = time.monotonic()
    spec_sha = _sha(spec_path)
    spec = json.loads(spec_path.read_text())
    out = Path(spec["receipt_path"]).resolve()
    if out.exists():
        raise FileExistsError("refusing to overwrite a v2 wrapper receipt")
    stores = []
    counters = {"open_calls": 0, "read_calls": 0, "requested_rows": 0}
    try:
        if spec.get("schema") != SCHEMA:
            raise ValueError("unsupported v2 wrapper spec")
        (producer, producer_spec_path, producer_spec, store_module, source_spec,
         verified, consumer) = verify_packet(spec_path, spec)
        result, counters = _run_build(
            producer, producer_spec_path, store_module, source_spec,
            verified["role_bindings"], counters=counters)
        search_receipt_path = Path(producer_spec["output_dir"]).resolve() / "search_receipt.json"
        search_receipt_sha = _sha(search_receipt_path) if search_receipt_path.is_file() else None
        receipt = {
            "schema": "benchmark-verified-read-cache-execution-v2",
            "status": _producer_status(result, counters, search_receipt_sha),
            "producer_status": result.get("status"), "source_calls": counters,
            "wrapper_spec": {"path": str(spec_path), "sha256": spec_sha},
            "wrapper_implementation": {"path": str(Path(__file__).resolve()),
                                       "sha256": _sha(Path(__file__).resolve())},
            "producer": {"module": spec["producer"]["module"],
                         "path": str(Path(producer.__file__).resolve()),
                         "sha256": spec["producer"]["sha256"],
                         "spec_path": str(producer_spec_path),
                         "spec_sha256": spec["producer_spec"]["sha256"],
                         "search_receipt_path": str(search_receipt_path),
                         "search_receipt_sha256": search_receipt_sha},
            "source_store_implementation": spec["source_store_implementation"],
            "cache_verifier": spec["cache_verifier"],
            "cache_review": spec["cache"],
            "stage_receipt": {"path": spec["cache"]["stage_receipt_path"],
                              "sha256": spec["cache"]["stage_receipt_sha256"]},
            "source_identity": {key: source_spec[key] for key in (
                "shape", "dtype", "vector_manifest_path", "vector_manifest_sha256",
                "vector_receipt_path", "vector_receipt_sha256")},
            "role_bindings": verified["role_bindings"],
            "read_contract": "exact source dtype and original global row IDs/order; frozen build(spec) owns all batching and numerical operations",
            "elapsed_seconds": time.monotonic() - started,
        }
    except BaseException as exc:
        receipt = {"schema": "benchmark-verified-read-cache-execution-v2", "status": "failed",
                   "error": repr(exc), "traceback": traceback.format_exc(),
                   "source_calls": counters,
                   "wrapper_spec": {"path": str(spec_path), "sha256": spec_sha},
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
        raise FileExistsError("refusing to overwrite a v2 wrapper receipt")
    tmp.unlink()
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    args = parser.parse_args()
    result = run(args.spec)
    print(json.dumps({key: result.get(key) for key in
                      ("status", "producer_status", "source_calls", "error")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
