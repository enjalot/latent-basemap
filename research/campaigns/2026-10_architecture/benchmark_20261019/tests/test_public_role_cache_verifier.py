import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019 import projection_search, source_store, stage_minilm_public_source_roles
from experiments.benchmark_20261019.public_role_cache_verifier import verify_public_role_cache


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return _sha(path)


def _make_review(path, stage_path, stage_sha, stage):
    roles = []
    for role, record in stage["roles"].items():
        roles.append({"role": role, "rows": record["rows"],
            "all_raw_row_blake2b_digests_equal_original_source": True,
            "stored_role_digests_equal_original_selected_rows": True,
            "cached_vectors": {"path": record["vectors_path"], "sha256": record["vectors_sha256"]}})
    sha = _json(path, {"schema": "benchmark-manager-public-source-cache-review-v1", "status": "passed",
        "failures": [], "test_role_values_read": False,
        "stage_receipt": {"path": str(stage_path), "sha256": stage_sha},
        "roles": roles, "rows_independently_rehashed": sum(x["rows"] for x in roles)})
    return sha


def _fixture(tmp_path):
    root = Path(tmp_path)
    arrays = {}
    for name, value in {
        "proj4_rows": np.array([11, 4, 19, 7], dtype=np.uint64),
        "proj4_ids": np.array([501, 502, 503, 504], dtype=np.uint64),
        "proj1_rows": np.array([11, 4], dtype=np.uint64),
        "proj1_ids": np.array([501, 502], dtype=np.uint64),
        "dev_rows": np.array([2], dtype=np.uint64),
        "dev_ids": np.array([900], dtype=np.uint64),
    }.items():
        p = root / f"{name}.npy"; np.save(p, value); arrays[name] = p
    vectors = np.arange(16, dtype=np.float32).reshape(4, 4)
    digests = np.array([bytes([i]) * 16 for i in range(4)], dtype="V16")
    dev_vectors = np.array([[5, 6, 7, 8]], dtype=np.float32)
    dev_digest = np.array([b"d" * 16], dtype="V16")
    vpath, dpath = root / "proj4_vectors.npy", root / "proj4_digests.npy"
    np.save(vpath, vectors); np.save(dpath, digests)
    dev_vpath, dev_dpath = root / "dev_vectors.npy", root / "dev_digests.npy"
    np.save(dev_vpath, dev_vectors); np.save(dev_dpath, dev_digest)
    full_digests = np.zeros(32, dtype="V16")
    for row, digest in zip(np.load(arrays["proj4_rows"]), digests): full_digests[int(row)] = digest
    full_digests[2] = dev_digest[0]
    full_digest_path = root / "full_digests.npy"; np.save(full_digest_path, full_digests)
    source_manifest_path = root / "source.json"
    source_manifest_sha = _json(source_manifest_path, {"sources": []})
    source_receipt_path = root / "source_receipt.json"
    source_receipt_sha = _json(source_receipt_path, {"schema": "benchmark-exact-vector-digests-v1", "status": "complete",
        "rows": 32, "dimension": 4, "source_dtype": "<f4",
        "source_manifest": {"path": str(source_manifest_path), "sha256": source_manifest_sha},
        "digests": {"path": str(full_digest_path), "sha256": _sha(full_digest_path)}})
    identity_path = root / "identity.json"; identity_sha = _json(identity_path, {"status": "verified"})
    projection_path = Path(projection_search.__file__).resolve(); projection_sha = _sha(projection_path)
    store_path = Path(source_store.__file__).resolve(); store_sha = _sha(store_path)
    manifest = {"schema": "latent-basemap-benchmark-roles-v1", "dataset_id": "toy",
        "manifest_id": "toy-manifest", "source": {"shape": [32, 4], "dtype": "<f4",
            "vector_manifest_path": str(source_manifest_path), "vector_manifest_sha256": source_manifest_sha,
            "vector_receipt_path": str(source_receipt_path), "vector_receipt_sha256": source_receipt_sha},
        "role_sizes": {"dev_queries": 1, "proj_1m": 2, "proj_4m": 4},
        "role_arrays": {"dev_queries": str(arrays["dev_rows"]), "proj_1m": str(arrays["proj1_rows"]), "proj_4m": str(arrays["proj4_rows"])},
        "role_id_arrays": {"dev_queries": str(arrays["dev_ids"]), "proj_1m": str(arrays["proj1_ids"]), "proj_4m": str(arrays["proj4_ids"])},
        "role_array_sha256": {"dev_queries": _sha(arrays["dev_rows"]), "proj_1m": _sha(arrays["proj1_rows"]), "proj_4m": _sha(arrays["proj4_rows"])},
        "role_id_sha256": {"dev_queries": _sha(arrays["dev_ids"]), "proj_1m": _sha(arrays["proj1_ids"]), "proj_4m": _sha(arrays["proj4_ids"])} }
    manifest_path = root / "manifest.json"; manifest_sha = _json(manifest_path, manifest)
    audit_path = root / "audit.json"; audit_sha = _json(audit_path, {
        "schema": "benchmark-manager-independent-role-audit-v1", "status": "passed", "failures": [],
        "manifest_id": "toy-manifest", "manifest_path": str(manifest_path), "manifest_sha256": manifest_sha})
    impl = Path(stage_minilm_public_source_roles.__file__).resolve(); impl_sha = _sha(impl)
    stage_path = root / "stage.json"
    stage = {"schema": "benchmark-minilm-public-source-role-stage-v1", "status": "complete",
        "implementation": {"path": str(impl), "sha256": impl_sha}, "test_role_values_read": False,
        "role_manifest": {"path": str(manifest_path), "sha256": manifest_sha, "manifest_id": "toy-manifest"},
        "role_audit": {"path": str(audit_path), "sha256": audit_sha},
        "source": {"shape": [32, 4], "dtype": "<f4", "vector_manifest_path": str(source_manifest_path),
            "vector_manifest_sha256": source_manifest_sha, "vector_receipt_path": str(source_receipt_path),
            "vector_receipt_sha256": source_receipt_sha},
        "source_row_digest_identity": {"path": str(full_digest_path), "sha256": _sha(full_digest_path),
            "receipt_path": str(source_receipt_path), "receipt_sha256": source_receipt_sha,
            "identity_audit_receipt_path": str(identity_path), "identity_audit_receipt_sha256": identity_sha},
        "numerical_dependencies": {"projection_search": {"path": str(projection_path), "sha256": projection_sha},
            "source_store": {"path": str(store_path), "sha256": store_sha}},
        "normalization_qualification": {"status": "passed", "batch_rows": 128,
            "all_gathered_rows": {"passed": True, "rows": 5, "source_normalized_sha256": "1"*64,
                "staged_normalized_sha256": "1"*64},
            "public_dev_queries": {"passed": True, "rows": 1, "source_normalized_sha256": "2"*64,
                "staged_normalized_sha256": "2"*64}, "source_code_path": str(projection_path),
            "source_code_sha256": projection_sha},
        "selection": {"role_order": ["dev_queries", "proj_4m"], "selected_rows": 5, "test_role_values_read": False},
        "roles": {"dev_queries": {"rows": 1, "role_selector_path": str(arrays["dev_rows"]),
            "stable_ids_path": str(arrays["dev_ids"]), "role_selector_sha256": _sha(arrays["dev_rows"]),
            "stable_ids_sha256": _sha(arrays["dev_ids"]), "vectors_path": str(dev_vpath),
            "vectors_sha256": _sha(dev_vpath), "row_digests_path": str(dev_dpath),
            "row_digests_sha256": _sha(dev_dpath),
            "source_row_digest_content_sha256": hashlib.sha256(dev_digest.view(np.uint8)).hexdigest()},
            "proj_4m": {"rows": 4, "role_selector_path": str(arrays["proj4_rows"]),
            "stable_ids_path": str(arrays["proj4_ids"]), "role_selector_sha256": _sha(arrays["proj4_rows"]),
            "stable_ids_sha256": _sha(arrays["proj4_ids"]), "vectors_path": str(vpath),
            "vectors_sha256": _sha(vpath), "row_digests_path": str(dpath), "row_digests_sha256": _sha(dpath),
            "source_row_digest_content_sha256": hashlib.sha256(digests.view(np.uint8)).hexdigest()}}}
    _json(stage_path, stage); stage_sha = _sha(stage_path)
    review_path = root / "review.json"; review_sha = _make_review(review_path, stage_path, stage_sha, stage)
    return {"manifest": manifest_path, "manifest_sha": manifest_sha, "audit": audit_path,
        "audit_sha": audit_sha, "stage": stage_path, "stage_sha": stage_sha,
        "review": review_path, "review_sha": review_sha, "impl": impl, "impl_sha": impl_sha,
        "projection": projection_path, "projection_sha": projection_sha,
        "store": store_path, "store_sha": store_sha, "stage_obj": stage, "full_digests": full_digest_path}


def _verify(f, roles=("proj_1m",), aliases=None):
    if aliases is None and roles == ("proj_1m",):
        aliases = {"proj_1m": "proj_4m"}
    return verify_public_role_cache(stage_receipt_path=f["stage"], stage_receipt_sha256=f["stage_sha"],
        manifest_path=f["manifest"], manifest_sha256=f["manifest_sha"], role_audit_path=f["audit"],
        role_audit_sha256=f["audit_sha"], cache_review_path=f["review"], cache_review_sha256=f["review_sha"],
        stage_implementation_path=f["impl"], stage_implementation_sha256=f["impl_sha"],
        projection_search_path=f["projection"], projection_search_sha256=f["projection_sha"],
        source_store_path=f["store"], source_store_sha256=f["store_sha"], required_roles=roles, role_aliases=aliases)


def test_verifier_accepts_reviewed_exact_nested_global_row_cache(tmp_path):
    f = _fixture(tmp_path); result = _verify(f, aliases={"proj_1m": "proj_4m"})
    assert result["role_bindings"]["proj_1m"]["requested_rows"] == 2
    assert np.load(result["role_bindings"]["proj_1m"]["selector_path"])[:2].tolist() == [11, 4]


def test_verifier_accepts_dino_stage_schema_without_selection_order(tmp_path):
    f = _fixture(tmp_path)
    f["stage_obj"]["schema"] = "benchmark-public-source-role-stage-v1"
    f["stage_obj"].pop("selection")
    f["stage_obj"].pop("numerical_dependencies")
    _json(f["stage"], f["stage_obj"]); f["stage_sha"] = _sha(f["stage"])
    review = json.loads(f["review"].read_text())
    review["stage_receipt"]["sha256"] = f["stage_sha"]
    review["unchanged_execution_code"] = {str(f["store"]): f["store_sha"]}
    f["review_sha"] = _json(f["review"], review)
    result = _verify(f, roles=("dev_queries", "proj_4m"))
    assert set(result["role_bindings"]) == {"dev_queries", "proj_4m"}


def test_verifier_resolves_role_files_relative_to_manifest_directory(tmp_path):
    f = _fixture(tmp_path)
    manifest = json.loads(f["manifest"].read_text())
    for key in ("role_arrays", "role_id_arrays"):
        manifest[key] = {name: Path(value).name for name, value in manifest[key].items()}
    f["manifest_sha"] = _json(f["manifest"], manifest)
    audit = json.loads(f["audit"].read_text()); audit["manifest_sha256"] = f["manifest_sha"]
    f["audit_sha"] = _json(f["audit"], audit)
    stage = json.loads(f["stage"].read_text())
    stage["role_manifest"]["sha256"] = f["manifest_sha"]
    stage["role_audit"]["sha256"] = f["audit_sha"]
    f["stage_sha"] = _json(f["stage"], stage)
    f["review_sha"] = _make_review(f["review"], f["stage"], f["stage_sha"], stage)
    result = _verify(f, roles=("dev_queries", "proj_4m"))
    assert set(result["role_bindings"]) == {"dev_queries", "proj_4m"}


def test_verifier_rejects_test_role_even_if_stage_claims_public(tmp_path):
    f = _fixture(tmp_path)
    f["stage_obj"]["roles"]["test_queries"] = f["stage_obj"]["roles"]["proj_4m"]
    _json(f["stage"], f["stage_obj"]); f["stage_sha"] = _sha(f["stage"])
    f["review_sha"] = _make_review(f["review"], f["stage"], f["stage_sha"], f["stage_obj"])
    with pytest.raises(ValueError, match="test_queries"):
        _verify(f)


def test_verifier_rejects_tampered_selector_hash_and_cache_review(tmp_path):
    f = _fixture(tmp_path)
    m = json.loads(f["manifest"].read_text()); rows = np.load(m["role_arrays"]["proj_4m"]).copy()
    rows[0] = 20; np.save(m["role_arrays"]["proj_4m"], rows)
    with pytest.raises(ValueError, match="selector/ID identity"):
        _verify(f)


def test_verifier_rejects_tampered_source_digest_or_review(tmp_path):
    f = _fixture(tmp_path)
    full = np.load(f["full_digests"]).copy(); full[11] = bytes([99]) * 16; np.save(f["full_digests"], full)
    with pytest.raises(ValueError, match="cached row digests differ"):
        _verify(f)
    f = _fixture(tmp_path)
    review = json.loads(f["review"].read_text()); review["status"] = "failed"
    f["review_sha"] = _json(f["review"], review)
    with pytest.raises(ValueError, match="manager cache review"):
        _verify(f)
