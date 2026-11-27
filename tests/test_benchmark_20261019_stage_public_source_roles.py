import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019 import stage_public_source_roles as stage


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest_rows(values):
    out = np.empty(len(values), dtype="V16")
    for i, row in enumerate(values):
        out[i] = stage._row_digest(row)
    return out


def _fixture(tmp_path, monkeypatch):
    rng = np.random.default_rng(20261019)
    values = rng.normal(size=(40, 1536)).astype("<f2")
    rows_by_role = {
        "dev_queries": np.array([19, 2, 35, 11], dtype=np.uint32),
        "ref_heldout": np.arange(4, 11, dtype=np.int64),
        "proj_1m": np.arange(20, 32, dtype=np.int64),
        "proj_4m": np.array([32, 33, 34, 36, 37, 38, 39], dtype=np.int64),
    }
    ids_by_role = {k: np.arange(len(v), dtype=np.uint64) + i * 100
                   for i, (k, v) in enumerate(rows_by_role.items())}
    role_arrays, role_ids, role_array_sha, role_id_sha = {}, {}, {}, {}
    for role, rows in rows_by_role.items():
        rp, ip = tmp_path / f"{role}.rows.npy", tmp_path / f"{role}.ids.npy"
        np.save(rp, rows, allow_pickle=False)
        np.save(ip, ids_by_role[role], allow_pickle=False)
        role_arrays[role], role_ids[role] = str(rp), str(ip)
        role_array_sha[role], role_id_sha[role] = _sha(rp), _sha(ip)

    source_manifest = tmp_path / "source-manifest.json"
    source_paths = [tmp_path / "source-0.npy", tmp_path / "source-1.npy"]
    source_arrays = [values[:17], values[17:]]
    for path, array in zip(source_paths, source_arrays):
        np.save(path, array, allow_pickle=False)
    declared_sources = [
        {"path": str(path), "format": "npy", "shape": list(array.shape), "dtype": "<f2"}
        for path, array in zip(source_paths, source_arrays)
    ]
    source_manifest.write_text(json.dumps({
        "expected_rows": len(values), "dimension": values.shape[1], "dtype": "<f2",
        "source_records": declared_sources,
    }, sort_keys=True))
    source_receipt = tmp_path / "source-receipt.json"
    source_records = []
    for path, array in zip(source_paths, source_arrays):
        stat = path.stat()
        source_records.append({
            "path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "format": "npy", "shape": list(array.shape), "dtype": "<f2",
            "sha256": _sha(path),
        })
    source_receipt.write_text(json.dumps({
        "status": "complete",
        "rows": len(values), "dimension": values.shape[1], "source_dtype": "<f2",
        "source_manifest": {"path": str(source_manifest), "sha256": _sha(source_manifest)},
        "sources": source_records,
    }))

    digest_path = tmp_path / "full-digests.v16.npy"
    np.save(digest_path, _digest_rows(values), allow_pickle=False)
    identity_receipt = tmp_path / "identity-summary.json"
    identity_receipt.write_text("{}\n")
    digest_receipt_path = tmp_path / "vector-digest-receipt.json"
    digest_receipt_path.write_text(json.dumps({
        "status": "complete", "checks": {"rows_hashed": len(values),
                                                "sealed_role_values_read": False},
        "digests": {"path": str(digest_path), "sha256": _sha(digest_path),
                    "dtype": "V16", "shape": [len(values)],
                    "algorithm": "BLAKE2b-128 over each stored row's exact bytes in C order"},
        "rows": len(values), "dimension": values.shape[1], "source_dtype": "<f2",
        "source_manifest": {"path": str(source_manifest), "sha256": _sha(source_manifest)},
    }))
    manifest_path = tmp_path / "manifest.json"
    source = {
        "shape": [len(values), values.shape[1]], "dtype": "<f2",
        "vector_manifest_path": str(source_manifest),
        "vector_manifest_sha256": _sha(source_manifest),
        "vector_receipt_path": str(source_receipt),
        "vector_receipt_sha256": _sha(source_receipt),
    }
    manifest = {
        "schema": "latent-basemap-benchmark-roles-v1", "dataset_id": "monet-dino-full",
        "manifest_id": "synthetic-dino-manifest", "source": source,
        "role_arrays": role_arrays, "role_id_arrays": role_ids,
        "role_array_sha256": role_array_sha, "role_id_sha256": role_id_sha,
        "role_sizes": {k: len(v) for k, v in rows_by_role.items()},
        "identity_audit": {
            "exact_vector_digests": {
                "path": str(digest_path), "sha256": _sha(digest_path),
                "algorithm": "BLAKE2b-128 of exact stored fp16 full DINO row bytes",
            },
            "receipt_path": str(identity_receipt), "receipt_sha256": _sha(identity_receipt),
            "sidecars": [{"name": "vector-digest-receipt.json",
                          "path": str(digest_receipt_path), "sha256": _sha(digest_receipt_path)}],
        },
    }
    manifest_path.write_text(json.dumps(manifest, sort_keys=True))
    audit_path = tmp_path / "role-audit.json"
    audit_path.write_text(json.dumps({
        "schema": "benchmark-manager-independent-role-audit-v1", "status": "passed",
        "manifest_id": manifest["manifest_id"], "manifest_path": str(manifest_path),
        "manifest_sha256": _sha(manifest_path), "failures": [],
    }))
    return manifest_path, audit_path, _sha(audit_path), values, rows_by_role, source_paths, source_receipt


def test_public_roles_stage_byte_exact_and_normalization_qualified(tmp_path, monkeypatch):
    manifest, audit, audit_sha, values, rows, _, _ = _fixture(tmp_path, monkeypatch)
    output = tmp_path / "stage"
    receipt = stage.stage_public_source_roles(
        manifest_path=manifest, role_audit_path=audit, role_audit_sha256=audit_sha,
        output_dir=output, roles=("dev_queries", "ref_heldout", "proj_1m"), block_rows=7)
    assert receipt["status"] == "complete"
    assert receipt["joint_read"]["row_digest_matches"] == sum(
        len(rows[name]) for name in ("dev_queries", "ref_heldout", "proj_1m"))
    assert receipt["normalization_qualification"]["public_dev_queries"]["rows"] == 4
    for role in ("dev_queries", "ref_heldout", "proj_1m"):
        selected = rows[role]
        actual = np.load(output / f"{role}.vectors.npy", allow_pickle=False)
        np.testing.assert_array_equal(actual, values[selected])
    assert receipt["test_role_values_read"] is False


def test_stage_rejects_test_role_and_existing_output(tmp_path, monkeypatch):
    manifest, audit, audit_sha, _, _, _, _ = _fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="registered public roles"):
        stage.stage_public_source_roles(
            manifest_path=manifest, role_audit_path=audit, role_audit_sha256=audit_sha,
            output_dir=tmp_path / "test-role", roles=("dev_queries", "ref_heldout", "test"))
    with pytest.raises(ValueError, match="registered public roles"):
        stage.stage_public_source_roles(
            manifest_path=manifest, role_audit_path=audit, role_audit_sha256=audit_sha,
            output_dir=tmp_path / "two-projections",
            roles=("dev_queries", "ref_heldout", "proj_1m", "proj_4m"))
    existing = tmp_path / "exists"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        stage.stage_public_source_roles(
            manifest_path=manifest, role_audit_path=audit, role_audit_sha256=audit_sha,
            output_dir=existing, roles=("dev_queries", "ref_heldout", "proj_1m"))


def test_four_million_panel_projection_alias_is_supported(tmp_path, monkeypatch):
    manifest, audit, audit_sha, values, rows, _, _ = _fixture(tmp_path, monkeypatch)
    output = tmp_path / "stage-4m"
    receipt = stage.stage_public_source_roles(
        manifest_path=manifest, role_audit_path=audit, role_audit_sha256=audit_sha,
        output_dir=output, roles=("dev_queries", "ref_heldout", "proj_4m"), block_rows=9)
    assert receipt["roles"]["proj_4m"]["rows"] == len(rows["proj_4m"])
    np.testing.assert_array_equal(
        np.load(output / "proj_4m.vectors.npy", allow_pickle=False), values[rows["proj_4m"]])


def test_verified_two_shard_source_rejects_digest_mismatched_raw_row(tmp_path, monkeypatch):
    manifest_path, audit_path, _, _, _, source_paths, source_receipt_path = _fixture(tmp_path, monkeypatch)
    source_receipt = json.loads(source_receipt_path.read_text())
    second = np.load(source_paths[1], allow_pickle=False)
    second[19 - 17, 5] += np.float16(0.25)
    np.save(source_paths[1], second, allow_pickle=False)
    stat = source_paths[1].stat()
    record = source_receipt["sources"][1]
    record.update({"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                   "sha256": _sha(source_paths[1])})
    source_receipt_path.write_text(json.dumps(source_receipt))
    manifest = json.loads(manifest_path.read_text())
    manifest["source"]["vector_receipt_sha256"] = _sha(source_receipt_path)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True))
    audit = json.loads(audit_path.read_text())
    audit["manifest_sha256"] = _sha(manifest_path)
    audit_path.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="differs from original full-row digest"):
        stage.stage_public_source_roles(
            manifest_path=manifest_path, role_audit_path=audit_path,
            role_audit_sha256=_sha(audit_path), output_dir=tmp_path / "tampered-stage",
            roles=("dev_queries", "ref_heldout", "proj_1m"), block_rows=7)
