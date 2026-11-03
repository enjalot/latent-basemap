import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019 import registered_diagnostics as runner
from experiments.benchmark_20261019.registered_diagnostics_v2 import _canonical_scored_panel


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True) + "\n")
    return Path(path)


def test_known_score_panel_alias_maps_to_canonical_population_name():
    assert _canonical_scored_panel("ref_train_512k") == "ref-train-512k"
    assert _canonical_scored_panel("ref-train-512k") == "ref-train-512k"
    assert _canonical_scored_panel("ref_heldout_1000000") == "ref_heldout_1000000"
    assert _canonical_scored_panel("ref-heldout") == "ref_heldout_1000000"
    assert _canonical_scored_panel("3x-train-512k") == "train_union_proj_3x"


def test_registered_diagnostics_binds_geometry_and_all_collapse_panels(tmp_path, monkeypatch):
    rng = np.random.default_rng(19)
    source = rng.normal(size=(4096, 5)).astype(np.float32)
    ids = np.arange(10000, 14096, dtype=np.uint32)
    selectors = np.arange(4096, dtype=np.int64)
    dev_map = rng.normal(size=(4096, 2)).astype(np.float32)
    roles = {"dev_queries": (selectors, ids)}
    coords = {"dev_queries": dev_map}
    next_row = 5000
    for role in ("train_512k", "ref_heldout", "proj_1m"):
        role_sel = np.arange(next_row, next_row + 4, dtype=np.int64)
        role_ids = np.arange(next_row + 20000, next_row + 20004, dtype=np.uint32)
        roles[role] = (role_sel, role_ids)
        coords[{"train_512k": "train", "ref_heldout": "ref_heldout", "proj_1m": "projection"}[role]] = rng.normal(size=(4, 2)).astype(np.float32)
        next_row += 10

    manifest_path = tmp_path / "manifest.json"
    role_arrays, role_id_arrays, selector_sha, id_sha, role_sizes = {}, {}, {}, {}, {}
    for role, (sel, role_ids) in roles.items():
        sp, ip = tmp_path / f"{role}.selector.npy", tmp_path / f"{role}.ids.npy"
        np.save(sp, sel, allow_pickle=False); np.save(ip, role_ids, allow_pickle=False)
        role_arrays[role], role_id_arrays[role] = str(sp), str(ip)
        selector_sha[role], id_sha[role] = _sha(sp), _sha(ip)
        role_sizes[role] = len(sel)
    digests = np.zeros(6000, dtype="V16")
    digests[0:4096] = np.frombuffer(b"".join(int(i).to_bytes(8, "little") + bytes(8) for i in range(4096)), dtype="V16")
    for i in range(4096, len(digests)):
        digests[i] = int(i).to_bytes(8, "little") + bytes(8)
    digest_path = tmp_path / "digests.npy"
    np.save(digest_path, digests, allow_pickle=False)
    manifest = {
        "dataset_id": "toy", "manifest_id": "toy-manifest", "source": {
            "shape": [6000, 5], "dtype": "float32", "metric": "cosine"},
        "role_arrays": role_arrays, "role_id_arrays": role_id_arrays,
        "role_array_sha256": selector_sha, "role_id_sha256": id_sha, "role_sizes": role_sizes,
        "identity_audit": {"exact_vector_digests": {"path": str(digest_path), "sha256": _sha(digest_path)}},
    }
    _write_json(manifest_path, manifest)
    audit_path = _write_json(tmp_path / "audit.json", {
        "status": "passed", "failures": [], "manifest_id": "toy-manifest", "manifest_sha256": _sha(manifest_path),
        "checked_sidecars": [{"path": str(digest_path), "sha256": _sha(digest_path)}],
    })
    coord_paths = {}
    for role, arr in coords.items():
        p = tmp_path / f"{role}.coords.npy"
        np.save(p, arr, allow_pickle=False); coord_paths[role] = p
    fit_path = _write_json(tmp_path / "fit.json", {
        "status": "complete", "rows": 524288, "dimension": 2,
        "role_manifest_id": "toy-manifest",
        "inference_roles": {
            role: {
                "coordinates": {"path": str(path), "sha256": _sha(path)},
                "ids_path": role_id_arrays[{
                    "train": "train_512k", "projection": "proj_1m",
                    "ref_heldout": "ref_heldout", "dev_queries": "dev_queries",
                }[role]],
                "ids_sha256": id_sha[{
                    "train": "train_512k", "projection": "proj_1m",
                    "ref_heldout": "ref_heldout", "dev_queries": "dev_queries",
                }[role]],
                "role_manifest_id": "toy-manifest",
            }
            for role, path in coord_paths.items()
        },
    })
    fit_review_path = _write_json(tmp_path / "fit-review.json", {
        "status": "passed", "failures": [], "test_queries_opened": False,
        "fit_receipt": {"path": str(fit_path), "sha256": _sha(fit_path)},
        "role_audit": {"path": str(audit_path), "sha256": _sha(audit_path)},
        "checked_files": [{"path": str(manifest_path), "sha256": _sha(manifest_path)}],
        "coordinates": {role: {"sha256": _sha(path)} for role, path in coord_paths.items()},
    })
    registration_path = _write_json(tmp_path / "diagnostics.json", {
        "schema": "benchmark-diagnostics-registration-v1", "test_access": "sealed",
        "bounded_geometry": {"panel": "all 4096 dev_queries in their frozen order",
                             "k_values": [5, 15, 50, 100, 250, 500, 1000]},
        "collapse": {"definition": "exact coordinate rows with at least two distinct source vector digests"},
    })
    source_path = tmp_path / "out" / "dev-source.npy"
    output_path = tmp_path / "out" / "diagnostics.json"
    opened = []
    fake_store = type("Store", (), {
        "dtype": source.dtype,
        "identity": {"fixture": "toy-store"},
        "read_rows": lambda self, row_ix, dtype=None: np.asarray(source[np.asarray(row_ix)], dtype=dtype),
        "release": lambda self: None,
    })()
    monkeypatch.setattr(runner, "open_verified_store", lambda _: (opened.append(True), fake_store)[1])
    spec = {
        "dataset_id": "toy", "method": "N2", "training_rows": 524288, "map_dimensions": 2,
        "claim_scope": "pipeline/pilot diagnostic only", "source_metric": "cosine",
        "role_manifest_path": str(manifest_path), "role_manifest_sha256": _sha(manifest_path),
        "role_manifest_id": "toy-manifest", "role_audit_path": str(audit_path), "role_audit_sha256": _sha(audit_path),
        "diagnostics_registration_path": str(registration_path), "diagnostics_registration_sha256": _sha(registration_path),
        "fit_receipt_path": str(fit_path), "fit_receipt_sha256": _sha(fit_path),
        "fit_review_path": str(fit_review_path), "fit_review_sha256": _sha(fit_review_path),
        "source_artifact_path": str(source_path), "output": str(output_path),
    }
    spec_path = _write_json(tmp_path / "spec.json", spec)
    result = runner.run(spec_path)
    assert result["status"] == "complete"
    assert result["geometry"]["query_count"] == 4096
    assert result["source_dtype"] == "float32"
    assert result["test_role_accessed"] is False
    assert [item["panel"] for item in result["collapse"]] == [
        "ref-train-512k", "ref_heldout_1000000", "train_union_proj_3x"]
    assert _sha(source_path) == result["role_bindings"]["source_vectors"]["sha256"]
    assert len(opened) == 1

    # A wrong-dtype saved reference coordinate array must fail during the
    # metadata/artifact preflight, before the verified source store is opened.
    bad_train_path = tmp_path / "train.bad-dtype.npy"
    np.save(bad_train_path, coords["train"].astype(np.float64), allow_pickle=False)
    fit = json.loads(fit_path.read_text())
    fit["inference_roles"]["train"]["coordinates"] = {
        "path": str(bad_train_path), "sha256": _sha(bad_train_path)}
    _write_json(fit_path, fit)
    review = json.loads(fit_review_path.read_text())
    review["fit_receipt"]["sha256"] = _sha(fit_path)
    review["coordinates"]["train"]["sha256"] = _sha(bad_train_path)
    _write_json(fit_review_path, review)
    bad_spec = dict(spec)
    bad_spec.update({
        "fit_receipt_sha256": _sha(fit_path), "fit_review_sha256": _sha(fit_review_path),
        "source_artifact_path": str(tmp_path / "bad-out" / "source.npy"),
        "output": str(tmp_path / "bad-out" / "diagnostics.json"),
    })
    bad_spec_path = _write_json(tmp_path / "bad-spec.json", bad_spec)
    with pytest.raises(ValueError, match="finite FP32 2D"):
        runner.run(bad_spec_path)
    assert len(opened) == 1


def test_registered_diagnostics_rejects_role_manifest_hash_mismatch(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}\n")
    spec_path = _write_json(tmp_path / "spec.json", {
        "output": str(tmp_path / "out.json"),
        "role_manifest_path": str(manifest_path), "role_manifest_sha256": "0" * 64,
    })
    with pytest.raises(ValueError, match="role_manifest_path expected SHA mismatch"):
        runner.run(spec_path)
