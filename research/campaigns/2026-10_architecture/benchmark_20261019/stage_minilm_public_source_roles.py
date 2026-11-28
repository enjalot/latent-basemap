"""Stage exact public MiniLM source rows for repeated source-search reads.

This is a byte-preserving read cache. It uses the audited global selectors,
checks every copied row against the full-source BLAKE2b-128 sidecar, and
verifies that the frozen FP32 normalization produces identical bytes from the
source block and staged role block. Test rows are never eligible for staging.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
from pathlib import Path
import time

import numpy as np

from . import projection_search, source_store


ROLE_SET = ("dev_queries", "ref_heldout", "proj_4m")
SCHEMA = "benchmark-minilm-public-source-role-stage-v1"
DIGEST_ALGORITHM = "BLAKE2b-128 over each stored row's exact bytes in C order"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _digest_row(row: np.ndarray) -> bytes:
    return hashlib.blake2b(memoryview(np.ascontiguousarray(row)).cast("B"),
                           digest_size=16).digest()


def _release(array) -> None:
    mapped = getattr(array, "_mmap", None)
    if mapped is not None and not mapped.closed and hasattr(mapped, "madvise"):
        try:
            mapped.madvise(mmap.MADV_DONTNEED)
        except OSError:
            pass


def _same_bits(left: np.ndarray, right: np.ndarray) -> bool:
    left, right = np.asarray(left), np.asarray(right)
    return (left.dtype == right.dtype and left.shape == right.shape and
            np.ascontiguousarray(left).tobytes() == np.ascontiguousarray(right).tobytes())


def _bound_json(path: Path, expected_sha: str) -> dict:
    if not path.is_file() or _sha(path) != expected_sha:
        raise ValueError(f"bound JSON SHA mismatch: {path}")
    return json.loads(path.read_text())


def _checked_numerical_dependencies(spec: dict) -> dict:
    """Validate and return the exact numerical modules used by staging.

    This runs before any source manifest/selector reads or output creation in
    both metadata preflight and the production entrypoint.
    """
    dependencies = spec.get("numerical_dependencies", {})
    bindings = {}
    for key, module in (("projection_search", projection_search),
                        ("source_store", source_store)):
        record = dependencies.get(key, {})
        path = Path(module.__file__).resolve()
        if (Path(record.get("path", "")).resolve() != path
                or not record.get("sha256")
                or _sha(path) != record.get("sha256")):
            raise ValueError(f"bound numerical dependency changed: {key}")
        bindings[key] = {"path": str(path), "sha256": record["sha256"]}
    if set(dependencies) != set(bindings):
        raise ValueError("numerical dependency set differs from the staging contract")
    return bindings


def _role_arrays(manifest_path: Path, manifest: dict, role: str):
    rows_path = Path(manifest_path.parent / manifest["role_arrays"][role]).resolve()
    ids_path = Path(manifest_path.parent / manifest["role_id_arrays"][role]).resolve()
    if (_sha(rows_path) != manifest["role_array_sha256"][role]
            or _sha(ids_path) != manifest["role_id_sha256"][role]):
        raise ValueError(f"audited selector or stable-ID file changed: {role}")
    rows = np.load(rows_path, mmap_mode="r", allow_pickle=False)
    ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
    count = int(manifest["role_sizes"][role])
    if (rows.ndim != 1 or rows.shape != (count,) or rows.dtype.kind not in "iu"
            or ids.ndim != 1 or ids.shape != (count,) or ids.dtype.kind not in "iu"):
        raise ValueError(f"role arrays do not match their registered count: {role}")
    if (rows.size and (int(rows.min()) < 0 or int(rows.max()) >= int(manifest["source"]["shape"][0]))
            or (ids.dtype.kind == "i" and ids.size and int(ids.min()) < 0)):
        raise ValueError(f"role contains invalid source rows or stable IDs: {role}")
    return rows_path, ids_path, rows, ids


def _identity_inputs(manifest_path: Path, manifest: dict, expected: dict):
    source = manifest["source"]
    identity = manifest["identity_audit"]
    sidecars = {item["name"]: item for item in identity.get("sidecars", [])}
    vector_sidecar = sidecars.get("exact stored-vector digests", {})
    receipt_sidecar = sidecars.get("source vector digest receipt", {})
    evidence_path = Path(identity["evidence_path"]).resolve()
    evidence_sha = identity["evidence_sha256"]
    evidence = _bound_json(evidence_path, evidence_sha)
    if (evidence.get("status") != "verified_inputs_for_fresh_role_allocation"
            or identity.get("status") != "verified"
            or identity.get("receipt_sha256") != evidence_sha):
        raise ValueError("MiniLM source identity evidence is not complete and bound")

    digest_path = Path(identity["exact_vector_digests"]).resolve()
    digest_sha = vector_sidecar.get("sha256")
    if (Path(vector_sidecar.get("path", "")).resolve() != digest_path
            or not digest_sha or _sha(digest_path) != digest_sha
            or digest_sha != expected["digest_sidecar_sha256"]):
        raise ValueError("exact-vector digest sidecar differs from the bound MiniLM identity evidence")
    digests = np.load(digest_path, mmap_mode="r", allow_pickle=False)
    if digests.dtype != np.dtype("V16") or digests.shape != (int(source["shape"][0]),):
        raise ValueError("MiniLM exact-vector digest sidecar has wrong shape/dtype")

    digest_receipt_path = Path(receipt_sidecar.get("path", "")).resolve()
    digest_receipt_sha = receipt_sidecar.get("sha256")
    if (not digest_receipt_sha or _sha(digest_receipt_path) != digest_receipt_sha
            or digest_receipt_sha != expected["digest_receipt_sha256"]):
        raise ValueError("MiniLM digest verification receipt changed")
    digest_receipt = json.loads(digest_receipt_path.read_text())
    source_manifest_path = Path(source["vector_manifest_path"]).resolve()
    source_receipt_path = Path(source["vector_receipt_path"]).resolve()
    if (digest_receipt.get("schema") != "benchmark-exact-vector-digests-v1"
            or digest_receipt.get("status") != "complete"
            or digest_receipt.get("checks", {}).get("rows_hashed") != int(source["shape"][0])
            or digest_receipt.get("checks", {}).get("sealed_role_values_read") is not False
            or digest_receipt.get("checks", {}).get("test_results_read") is not False
            or digest_receipt.get("digests", {}).get("algorithm") != DIGEST_ALGORITHM
            or Path(digest_receipt.get("digests", {}).get("path", "")).resolve() != digest_path
            or digest_receipt.get("digests", {}).get("sha256") != digest_sha
            or digest_receipt.get("digests", {}).get("shape") != [int(source["shape"][0])]
            or digest_receipt.get("digests", {}).get("dtype") != "V16"
            or digest_receipt.get("source_dtype") != source["dtype"]
            or Path(digest_receipt.get("source_manifest", {}).get("path", "")).resolve() != source_manifest_path
            or digest_receipt.get("source_manifest", {}).get("sha256") != source["vector_manifest_sha256"]):
        raise ValueError("MiniLM exact-vector digest receipt does not prove the bound full-source sidecar")
    if (_sha(source_manifest_path) != source["vector_manifest_sha256"]
            or _sha(source_receipt_path) != source["vector_receipt_sha256"]):
        raise ValueError("MiniLM source manifest or vector verification receipt changed")
    return digests, {"evidence_path": str(evidence_path), "evidence_sha256": evidence_sha,
                     "digest_sidecar_path": str(digest_path), "digest_sidecar_sha256": digest_sha,
                     "digest_receipt_path": str(digest_receipt_path),
                     "digest_receipt_sha256": digest_receipt_sha,
                     "vector_manifest_path": str(source_manifest_path),
                     "vector_manifest_sha256": source["vector_manifest_sha256"],
                     "vector_receipt_path": str(source_receipt_path),
                     "vector_receipt_sha256": source["vector_receipt_sha256"]}


def preflight_minilm_public_stage(spec_path: str | Path) -> dict:
    """Check source/role metadata and stop before output creation or vector reads.

    The large V16 sidecar is opened only for its NPY header. Its full content
    SHA and every selected vector are verified by the admitted staging job.
    """
    spec_path = Path(spec_path).resolve()
    spec_sha = _sha(spec_path)
    spec = json.loads(spec_path.read_text())
    if spec.get("schema") != "benchmark-minilm-public-source-role-stage-job-v1":
        raise ValueError("unsupported MiniLM public-stage job schema")
    implementation_path = Path(__file__).resolve()
    if (Path(spec.get("implementation_path", "")).resolve() != implementation_path
            or _sha(implementation_path) != spec.get("implementation_sha256")):
        raise ValueError("stage implementation path/SHA differs from the bound spec")
    dependency_bindings = _checked_numerical_dependencies(spec)
    manifest_path = Path(spec["role_manifest_path"]).resolve()
    audit_path = Path(spec["role_audit_path"]).resolve()
    output_dir = Path(spec["output_dir"]).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite MiniLM role cache: {output_dir}")
    manifest = _bound_json(manifest_path, spec["role_manifest_sha256"])
    audit = _bound_json(audit_path, spec["role_audit_sha256"])
    if (manifest.get("schema") != "latent-basemap-benchmark-roles-v1"
            or manifest.get("dataset_id") != "minilm-mix"
            or manifest.get("manifest_id") != spec["role_manifest_id"]):
        raise ValueError("MiniLM role manifest identity mismatch")
    if (audit.get("schema") != "benchmark-manager-independent-role-audit-v1"
            or audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_id") != manifest["manifest_id"]
            or Path(audit.get("manifest_path", "")).resolve() != manifest_path
            or audit.get("manifest_sha256") != spec["role_manifest_sha256"]):
        raise ValueError("independent role audit does not pass for this exact manifest")
    if tuple(spec["roles"]) != ROLE_SET or "test_queries" in spec["roles"]:
        raise ValueError("test role is forbidden in public cache staging")
    source = manifest["source"]
    if list(source["shape"]) != [405547778, 384] or np.dtype(source["dtype"]) != np.dtype("<f4"):
        raise ValueError("MiniLM public stage source shape/dtype mismatch")
    role_info = {}
    for role in ROLE_SET:
        row_path, id_path, rows, ids = _role_arrays(manifest_path, manifest, role)
        role_info[role] = {"rows": int(len(rows)), "selector_path": str(row_path),
                           "selector_sha256": manifest["role_array_sha256"][role],
                           "stable_ids_path": str(id_path),
                           "stable_ids_sha256": manifest["role_id_sha256"][role]}
    short_rows = np.load(manifest_path.parent / manifest["role_arrays"]["proj_1m"],
                         mmap_mode="r", allow_pickle=False)
    long_rows = np.load(manifest_path.parent / manifest["role_arrays"]["proj_4m"],
                        mmap_mode="r", allow_pickle=False)
    short_ids = np.load(manifest_path.parent / manifest["role_id_arrays"]["proj_1m"],
                        mmap_mode="r", allow_pickle=False)
    long_ids = np.load(manifest_path.parent / manifest["role_id_arrays"]["proj_4m"],
                       mmap_mode="r", allow_pickle=False)
    if (len(short_rows) != 1048576 or len(long_rows) != 4000000
            or not np.array_equal(short_rows, long_rows[:len(short_rows)])
            or not np.array_equal(short_ids, long_ids[:len(short_ids)])):
        raise ValueError("512K projection selector/ID is not an exact prefix of 2M projection")
    identity = manifest["identity_audit"]
    evidence_path = Path(identity["evidence_path"]).resolve()
    evidence = _bound_json(evidence_path, identity["evidence_sha256"])
    if (identity.get("status") != "verified"
            or evidence.get("status") != "verified_inputs_for_fresh_role_allocation"):
        raise ValueError("source identity evidence is not verified")
    digest_receipt_path = Path(source["vector_receipt_path"]).resolve()
    digest_receipt = _bound_json(digest_receipt_path, source["vector_receipt_sha256"])
    sidecars = {x["name"]: x for x in identity.get("sidecars", [])}
    digest_entry = sidecars.get("exact stored-vector digests", {})
    digest_path = Path(identity["exact_vector_digests"]).resolve()
    if (Path(digest_entry.get("path", "")).resolve() != digest_path
            or digest_entry.get("sha256") != spec["digest_sidecar_sha256"]
            or digest_receipt.get("digests", {}).get("sha256") != spec["digest_sidecar_sha256"]
            or Path(digest_receipt.get("digests", {}).get("path", "")).resolve() != digest_path
            or digest_receipt.get("rows") != int(source["shape"][0])
            or digest_receipt.get("dimension") != int(source["shape"][1])
            or digest_receipt.get("source_dtype") != source["dtype"]
            or digest_receipt.get("source_manifest", {}).get("path") != str(Path(source["vector_manifest_path"]).resolve())
            or digest_receipt.get("source_manifest", {}).get("sha256") != source["vector_manifest_sha256"]
            or digest_receipt.get("checks", {}).get("rows_hashed") != int(source["shape"][0])
            or digest_receipt.get("checks", {}).get("sealed_role_values_read") is not False
            or digest_receipt.get("checks", {}).get("test_results_read") is not False):
        raise ValueError("V16 digest metadata does not bind the registered MiniLM source")
    digests = np.load(digest_path, mmap_mode="r", allow_pickle=False)
    if digests.dtype != np.dtype("V16") or digests.shape != (int(source["shape"][0]),):
        raise ValueError("full-source digest sidecar header differs from source identity")
    source_manifest_path = Path(source["vector_manifest_path"]).resolve()
    if (_sha(source_manifest_path) != source["vector_manifest_sha256"]
            or _sha(digest_receipt_path) != source["vector_receipt_sha256"]):
        raise ValueError("source manifest or source verification receipt changed")
    total = sum(item["rows"] for item in role_info.values())
    payload_bytes = total * (384 * 4 + 16)
    if payload_bytes != int(spec["expected_payload_bytes"]):
        raise ValueError("staging output size estimate differs from bound spec")
    return {"schema": "benchmark-minilm-public-cache-metadata-preflight-v1",
            "status": "passed", "spec": {"path": str(spec_path), "sha256": spec_sha},
            "implementation": {"path": str(implementation_path), "sha256": _sha(implementation_path)},
            "numerical_dependencies": dependency_bindings,
            "role_manifest": {"path": str(manifest_path), "sha256": spec["role_manifest_sha256"],
                              "manifest_id": manifest["manifest_id"]},
            "role_audit": {"path": str(audit_path), "sha256": spec["role_audit_sha256"]},
            "roles": role_info,
            "prefix_proof": {"role": "proj_1m", "parent": "proj_4m", "rows": len(short_rows),
                             "selectors_equal": True, "stable_ids_equal": True},
            "source": {"shape": list(source["shape"]), "dtype": source["dtype"],
                       "vector_manifest_path": str(source_manifest_path),
                       "vector_manifest_sha256": source["vector_manifest_sha256"],
                       "vector_receipt_path": str(digest_receipt_path),
                       "vector_receipt_sha256": source["vector_receipt_sha256"],
                       "full_digest_sidecar_path": str(digest_path),
                       "full_digest_sidecar_sha256_registered": spec["digest_sidecar_sha256"],
                       "full_digest_sidecar_content_hashed": False,
                       "source_vector_payload_opened": False},
            "output": {"path": str(output_dir), "directory_created": False,
                       "expected_bytes": payload_bytes}}


def stage_minilm_public_source_roles(spec_path: str | Path) -> dict:
    started = time.monotonic()
    spec_path = Path(spec_path).resolve()
    spec_sha = _sha(spec_path)
    spec = json.loads(spec_path.read_text())
    if spec.get("schema") != "benchmark-minilm-public-source-role-stage-job-v1":
        raise ValueError("unsupported MiniLM public-stage job schema")
    implementation_path = Path(__file__).resolve()
    if (Path(spec.get("implementation_path", "")).resolve() != implementation_path
            or _sha(implementation_path) != spec.get("implementation_sha256")):
        raise ValueError("stage implementation path/SHA differs from the bound spec")
    dependency_bindings = _checked_numerical_dependencies(spec)
    manifest_path = Path(spec["role_manifest_path"]).resolve()
    role_audit_path = Path(spec["role_audit_path"]).resolve()
    output_dir = Path(spec["output_dir"]).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite MiniLM role cache: {output_dir}")
    if tuple(spec["roles"]) != ROLE_SET or "test_queries" in spec["roles"]:
        raise ValueError("MiniLM public cache must contain dev_queries, ref_heldout, proj_4m only")
    if not 1 <= int(spec["block_rows"]) <= 8192 or int(spec["normalization_batch_rows"]) != 128:
        raise ValueError("MiniLM staging uses at most 8192 source rows and fixed normalization batches of 128")
    manifest = _bound_json(manifest_path, spec["role_manifest_sha256"])
    if (manifest.get("schema") != "latent-basemap-benchmark-roles-v1"
            or manifest.get("dataset_id") != "minilm-mix"
            or manifest.get("manifest_id") != spec["role_manifest_id"]
            or Path(spec["role_audit_path"]).resolve() != role_audit_path):
        raise ValueError("MiniLM role manifest ID or dataset differs from the stage spec")
    audit = _bound_json(role_audit_path, spec["role_audit_sha256"])
    if (audit.get("schema") != "benchmark-manager-independent-role-audit-v1"
            or audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_id") != manifest["manifest_id"]
            or Path(audit.get("manifest_path", "")).resolve() != manifest_path
            or audit.get("manifest_sha256") != spec["role_manifest_sha256"]):
        raise ValueError("independent role audit does not pass for the exact MiniLM manifest")
    source = manifest["source"]
    if (list(source["shape"]) != [405547778, 384]
            or np.dtype(source["dtype"]) != np.dtype("<f4")):
        raise ValueError("MiniLM staging requires the registered 405547778 x 384 FP32 source")
    digests, identity_bindings = _identity_inputs(manifest_path, manifest, spec)
    role_data = {}
    for role in ROLE_SET:
        row_path, id_path, rows, ids = _role_arrays(manifest_path, manifest, role)
        role_data[role] = {"rows_path": row_path, "ids_path": id_path,
                           "rows": rows, "ids": ids, "count": len(rows)}

    # Exact nested public selectors let this single 4M projection cache serve
    # 512K's 1M projection role without changing the producer's read batches.
    projection_1m = np.load(manifest_path.parent / manifest["role_arrays"]["proj_1m"],
                            mmap_mode="r", allow_pickle=False)
    projection_1m_ids = np.load(manifest_path.parent / manifest["role_id_arrays"]["proj_1m"],
                                mmap_mode="r", allow_pickle=False)
    projection_4m = role_data["proj_4m"]["rows"]
    projection_4m_ids = role_data["proj_4m"]["ids"]
    if (len(projection_1m) != 1_048_576 or len(projection_4m) != 4_000_000
            or not np.array_equal(projection_1m, projection_4m[:len(projection_1m)])
            or not np.array_equal(projection_1m_ids, projection_4m_ids[:len(projection_1m_ids)])):
        raise ValueError("registered proj_1m selectors/IDs are not exact prefixes of proj_4m")
    del projection_1m, projection_1m_ids, projection_4m, projection_4m_ids

    counts = [role_data[name]["count"] for name in ROLE_SET]
    dimension = int(source["shape"][1])
    dtype = np.dtype(source["dtype"])
    expected_output_bytes = sum(counts) * (dimension * dtype.itemsize + 16)
    if expected_output_bytes > int(spec["max_output_bytes"]):
        raise ValueError("role cache exceeds the registered output-byte cap")
    rows_all = np.concatenate([np.asarray(role_data[r]["rows"], dtype=np.int64) for r in ROLE_SET])
    role_codes = np.concatenate([np.full(role_data[r]["count"], i, dtype=np.uint8)
                                 for i, r in enumerate(ROLE_SET)])
    role_positions = np.concatenate([np.arange(role_data[r]["count"], dtype=np.int64)
                                     for r in ROLE_SET])
    order = np.argsort(rows_all, kind="stable")
    ordered_rows = rows_all[order]
    if np.any(ordered_rows[1:] == ordered_rows[:-1]):
        raise ValueError("public role selectors overlap in global source rows")
    ordered_codes, ordered_positions = role_codes[order], role_positions[order]
    del rows_all, role_codes, role_positions, order

    output_dir.mkdir(parents=True, exist_ok=False)
    vectors, row_digests, roles_receipt = {}, {}, {}
    for role in ROLE_SET:
        count = role_data[role]["count"]
        vectors_path = output_dir / f"{role}.vectors.npy"
        digest_path = output_dir / f"{role}.row_digests.v16.npy"
        vectors[role] = np.lib.format.open_memmap(vectors_path, mode="w+", dtype=dtype,
                                                  shape=(count, dimension))
        row_digests[role] = np.lib.format.open_memmap(digest_path, mode="w+", dtype="V16",
                                                       shape=(count,))
        roles_receipt[role] = {"rows": count, "shape": [count, dimension], "dtype": dtype.str,
                               "vectors_path": str(vectors_path), "row_digests_path": str(digest_path),
                               "role_selector_path": str(role_data[role]["rows_path"]),
                               "role_selector_sha256": manifest["role_array_sha256"][role],
                               "stable_ids_path": str(role_data[role]["ids_path"]),
                               "stable_ids_sha256": manifest["role_id_sha256"][role]}

    store = source_store.open_verified_store(source, read_chunk_rows=min(int(spec["block_rows"]), 8192))
    raw_normalized_hash, staged_normalized_hash = hashlib.sha256(), hashlib.sha256()
    matched = 0
    try:
        for begin in range(0, len(ordered_rows), int(spec["block_rows"])):
            end = min(begin + int(spec["block_rows"]), len(ordered_rows))
            selected = ordered_rows[begin:end]
            block = store.read_rows(selected, dtype=dtype)
            if block.dtype != dtype or block.shape != (len(selected), dimension):
                raise ValueError("verified source read changed dtype, shape, or row count")
            expected = np.asarray(digests[selected])
            actual = np.empty(len(selected), dtype="V16")
            for i in range(len(selected)):
                actual[i] = _digest_row(block[i])
            if not np.array_equal(actual, expected):
                bad = int(np.flatnonzero(actual != expected)[0])
                raise ValueError(f"source/cache digest mismatch at global row {int(selected[bad])}")
            for role_index, role in enumerate(ROLE_SET):
                mask = ordered_codes[begin:end] == role_index
                if np.any(mask):
                    positions = ordered_positions[begin:end][mask]
                    vectors[role][positions] = block[mask]
                    row_digests[role][positions] = expected[mask]
            staged = np.empty_like(block)
            for role_index, role in enumerate(ROLE_SET):
                mask = ordered_codes[begin:end] == role_index
                if np.any(mask):
                    staged[mask] = vectors[role][ordered_positions[begin:end][mask]]
            for norm_begin in range(0, len(block), 128):
                norm_end = min(norm_begin + 128, len(block))
                raw_norm = projection_search._read_block(block, None, norm_begin, norm_end)
                staged_norm = projection_search._read_block(staged, None, norm_begin, norm_end)
                if not _same_bits(raw_norm, staged_norm):
                    raise ValueError("frozen FP32 normalization differs between source/cache rows")
                raw_normalized_hash.update(np.ascontiguousarray(raw_norm).view(np.uint8))
                staged_normalized_hash.update(np.ascontiguousarray(staged_norm).view(np.uint8))
            matched += len(selected)
            store.release()
            del expected, actual, staged, block
            if end == len(ordered_rows) or end % (int(spec["block_rows"]) * 8) == 0:
                for role in ROLE_SET:
                    vectors[role].flush(); row_digests[role].flush()
                    _release(vectors[role]); _release(row_digests[role])
                _release(digests)
    finally:
        store.close()
    if (matched != len(ordered_rows)
            or raw_normalized_hash.digest() != staged_normalized_hash.digest()):
        raise ValueError("not all staged rows passed source digest/normalization checks")

    # Independently reread public dev rows through the verified source reader.
    dev_rows = np.asarray(role_data["dev_queries"]["rows"], dtype=np.int64)
    dev_order = np.argsort(dev_rows, kind="stable")
    verify_store = source_store.open_verified_store(source, read_chunk_rows=min(int(spec["block_rows"]), 8192))
    independent_source_hash, independent_cache_hash = hashlib.sha256(), hashlib.sha256()
    try:
        for begin in range(0, len(dev_order), 128):
            end = min(begin + 128, len(dev_order))
            positions = dev_order[begin:end]
            selected = dev_rows[positions]
            raw = verify_store.read_rows(selected, dtype=dtype)
            source_digest = np.asarray(digests[selected])
            for i in range(len(selected)):
                if _digest_row(raw[i]) != bytes(source_digest[i]):
                    raise ValueError(f"independent dev reread mismatch at global row {int(selected[i])}")
            original_norm = projection_search._read_block(raw, None, 0, len(raw))
            # The original role order can be noncontiguous in physical source order;
            # stage output is in manifest role order, so gather exact same positions.
            cached_raw = vectors["dev_queries"][positions]
            cached_norm = projection_search._read_block(cached_raw, None, 0, len(cached_raw))
            if not _same_bits(original_norm, cached_norm):
                raise ValueError("independently reread dev normalization differs from cache")
            independent_source_hash.update(np.ascontiguousarray(original_norm).view(np.uint8))
            independent_cache_hash.update(np.ascontiguousarray(cached_norm).view(np.uint8))
            verify_store.release()
    finally:
        verify_store.close()
    if independent_source_hash.digest() != independent_cache_hash.digest():
        raise ValueError("independent dev normalization witness hashes differ")

    role_artifacts = {}
    for role in ROLE_SET:
        vectors[role].flush(); row_digests[role].flush()
        vectors_path = Path(roles_receipt[role]["vectors_path"])
        digest_path = Path(roles_receipt[role]["row_digests_path"])
        role_artifacts[role] = {**roles_receipt[role],
            "vectors_sha256": _sha(vectors_path), "vectors_bytes": vectors_path.stat().st_size,
            "row_digests_sha256": _sha(digest_path), "row_digests_bytes": digest_path.stat().st_size,
            "source_row_digest_content_sha256": hashlib.sha256(
                np.ascontiguousarray(row_digests[role]).view(np.uint8)).hexdigest()}
        del vectors[role], row_digests[role]
    for record in json.loads(Path(source["vector_receipt_path"]).read_text())["sources"]:
        path = Path(record["path"]); stat = path.stat()
        if stat.st_size != record["bytes"] or stat.st_mtime_ns != record["mtime_ns"]:
            raise ValueError(f"source shard changed during stage: {path}")
    if _sha(manifest_path) != spec["role_manifest_sha256"] or _sha(role_audit_path) != spec["role_audit_sha256"]:
        raise ValueError("role manifest/audit changed during stage")
    if any(_sha(Path(value["path"])) != value["sha256"] for value in dependency_bindings.values()):
        raise ValueError("a numerical dependency changed during stage")
    if (_sha(Path(identity_bindings["digest_sidecar_path"])) != identity_bindings["digest_sidecar_sha256"]
            or _sha(Path(identity_bindings["digest_receipt_path"])) != identity_bindings["digest_receipt_sha256"]
            or _sha(Path(identity_bindings["evidence_path"])) != identity_bindings["evidence_sha256"]
            or _sha(Path(identity_bindings["vector_manifest_path"])) != identity_bindings["vector_manifest_sha256"]
            or _sha(Path(identity_bindings["vector_receipt_path"])) != identity_bindings["vector_receipt_sha256"]):
        raise ValueError("a bound identity input changed during stage")
    output_receipt = {
        "schema": SCHEMA, "status": "complete", "dataset_id": "minilm-mix",
        "implementation": {"path": str(implementation_path), "sha256": _sha(implementation_path)},
        "spec": {"path": str(spec_path), "sha256": spec_sha},
        "role_manifest": {"path": str(manifest_path), "sha256": spec["role_manifest_sha256"],
                          "manifest_id": manifest["manifest_id"]},
        "role_audit": {"path": str(role_audit_path), "sha256": spec["role_audit_sha256"]},
        "source": {"shape": list(source["shape"]), "dtype": dtype.str,
                   "store_identity": {"vector_manifest_path": source["vector_manifest_path"],
                                      "vector_manifest_sha256": source["vector_manifest_sha256"],
                                      "vector_receipt_path": source["vector_receipt_path"],
                                      "vector_receipt_sha256": source["vector_receipt_sha256"]},
                   "vector_manifest_path": source["vector_manifest_path"],
                   "vector_manifest_sha256": source["vector_manifest_sha256"],
                   "vector_receipt_path": source["vector_receipt_path"],
                   "vector_receipt_sha256": source["vector_receipt_sha256"]},
        "identity_bindings": identity_bindings,
        "source_row_digest_identity": {"path": identity_bindings["digest_sidecar_path"],
                                       "sha256": identity_bindings["digest_sidecar_sha256"],
                                       "receipt_path": identity_bindings["digest_receipt_path"],
                                       "receipt_sha256": identity_bindings["digest_receipt_sha256"],
                                       "identity_audit_receipt_path": identity_bindings["evidence_path"],
                                       "identity_audit_receipt_sha256": identity_bindings["evidence_sha256"]},
        "roles": role_artifacts,
        "test_role_values_read": False,
        "selection": {"role_order": list(ROLE_SET), "physical_read_order": "ascending global source row",
                      "selected_rows": int(matched), "row_digest_matches": int(matched),
                      "test_role_values_read": False},
        "joint_read": {"selected_rows": int(matched), "row_digest_matches": int(matched),
                       "duplicate_global_rows": 0, "ordering": "ascending global source row"},
        "normalization": {"status": "passed", "function": "projection_search._read_block",
                          "arithmetic": "FP32 conversion followed by FP32 L2 normalization",
                          "batch_rows": 128, "all_staged_source_sha256": raw_normalized_hash.hexdigest(),
                          "all_staged_cache_sha256": staged_normalized_hash.hexdigest(),
                          "independent_dev_source_sha256": independent_source_hash.hexdigest(),
                          "independent_dev_cache_sha256": independent_cache_hash.hexdigest()},
        "normalization_qualification": {
            "status": "passed", "batch_rows": 128,
            "all_gathered_rows": {"passed": True, "rows": int(matched),
                "source_normalized_sha256": raw_normalized_hash.hexdigest(),
                "staged_normalized_sha256": staged_normalized_hash.hexdigest()},
            "public_dev_queries": {"passed": True, "rows": int(role_data["dev_queries"]["count"]),
                "source_normalized_sha256": independent_source_hash.hexdigest(),
                "staged_normalized_sha256": independent_cache_hash.hexdigest()},
            "arithmetic": "projection_search._read_block; FP32 conversion then FP32 L2 normalization",
            "source_code_path": str(Path(projection_search.__file__).resolve()),
            "source_code_sha256": dependency_bindings["projection_search"]["sha256"]},
        "numerical_dependencies": dependency_bindings,
        "output_bytes": sum(item["vectors_bytes"] + item["row_digests_bytes"]
                             for item in role_artifacts.values()),
        "elapsed_seconds": time.monotonic() - started,
    }
    receipt_path = output_dir / "stage_receipt.json"
    receipt_path.write_text(json.dumps(output_receipt, sort_keys=True, indent=2) + "\n")
    return output_receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--preflight", action="store_true",
                        help="validate metadata only; do not create cache output or read source vectors")
    parser.add_argument("--receipt", type=Path,
                        help="fresh path for the metadata-only preflight receipt")
    args = parser.parse_args()
    if args.preflight:
        if args.receipt is None:
            parser.error("--preflight requires --receipt")
        if args.receipt.exists():
            raise FileExistsError(f"refusing to overwrite preflight receipt: {args.receipt}")
        result = preflight_minilm_public_stage(args.spec)
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"status": result["status"], "source_vector_payload_opened": False,
                          "output_directory_created": False}, sort_keys=True), flush=True)
        return 0
    receipt = stage_minilm_public_source_roles(args.spec)
    print(json.dumps({"status": receipt["status"], "output_bytes": receipt["output_bytes"],
                      "rows": receipt["selection"]["selected_rows"]}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
