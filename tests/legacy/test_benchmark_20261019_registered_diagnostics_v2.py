import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019.registered_diagnostics_v2 import (
    _receipt_coordinate,
    resolve_digest_sidecar,
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.mark.parametrize("manifest_value", [
    "digest.npy",
    {"path": "digest.npy"},
    {"path": "digest.npy", "sha256": "set-at-test"},
])
def test_digest_sidecar_manifest_encodings_use_unique_audited_sha(tmp_path, manifest_value):
    path = tmp_path / "digest.npy"
    np.save(path, np.zeros(3, dtype="V16"), allow_pickle=False)
    digest = _sha(path)
    if isinstance(manifest_value, dict) and manifest_value.get("sha256"):
        manifest_value = {**manifest_value, "sha256": digest}
    manifest = {"identity_audit": {"exact_vector_digests": manifest_value}}
    audit = {"checked_sidecars": [{"path": str(path), "sha256": digest}]}
    actual_path, actual_sha = resolve_digest_sidecar(manifest, audit, tmp_path / "manifest.json")
    assert actual_path == path.resolve()
    assert actual_sha == digest


def test_digest_sidecar_rejects_missing_or_ambiguous_audit_binding(tmp_path):
    path = tmp_path / "digest.npy"
    np.save(path, np.zeros(1, dtype="V16"), allow_pickle=False)
    value = {"identity_audit": {"exact_vector_digests": {"path": "digest.npy"}}}
    with pytest.raises(ValueError, match="one audited SHA"):
        resolve_digest_sidecar(value, {"checked_sidecars": []}, tmp_path / "manifest.json")
    binding = {"path": str(path), "sha256": _sha(path)}
    with pytest.raises(ValueError, match="one audited SHA"):
        resolve_digest_sidecar(value, {"checked_sidecars": [binding, binding]}, tmp_path / "manifest.json")


def test_coordinate_adapter_handles_native_and_umap_receipt_shapes(tmp_path):
    for kind, receipt, role, record in [
        ("fit", {"inference_roles": {"train": {"coordinates": {"path": str(tmp_path / "a.npy"), "sha256": "a"}}}}, "train", {"path": str(tmp_path / "a.npy"), "sha256": "a"}),
        ("fit", {"coordinates": {"train": {"path": str(tmp_path / "b.npy"), "sha256": "b"}}}, "train", {"path": str(tmp_path / "b.npy"), "sha256": "b"}),
        ("projection", {}, "ref_heldout", {"path": str(tmp_path / "c.npy"), "sha256": "c"}),
    ]:
        projection = {"projection_roles": {role: record}} if kind == "projection" else {}
        assert _receipt_coordinate(receipt, projection, {"receipt": kind, "receipt_role": role, **record}) == record


def test_coordinate_adapter_rejects_wrong_role_binding(tmp_path):
    record = {"path": str(tmp_path / "a.npy"), "sha256": "a"}
    with pytest.raises(ValueError, match="disagrees"):
        _receipt_coordinate({"coordinates": {"train": record}}, {},
                            {"receipt": "fit", "receipt_role": "train", "path": record["path"], "sha256": "wrong"})


@pytest.mark.parametrize("schema,field", [
    ("benchmark-manager-umap-fit-review-v1", "sealed_test_values_read"),
    ("benchmark-parametric-fit-manager-review-v1", "test_queries_opened"),
    ("benchmark-native-fit-manager-review-v1", "test_queries_opened"),
])
def test_fit_review_sealed_role_flag_uses_known_receipt_schema(schema, field):
    from experiments.benchmark_20261019.registered_diagnostics_v2 import _review_confirms_no_test_values

    assert _review_confirms_no_test_values({"schema": schema, field: False})
    assert not _review_confirms_no_test_values({"schema": schema, field: True})
    assert not _review_confirms_no_test_values({"schema": schema})


def test_fit_review_rejects_unknown_schema_even_with_false_flag():
    from experiments.benchmark_20261019.registered_diagnostics_v2 import _review_confirms_no_test_values

    assert not _review_confirms_no_test_values({"schema": "unrecognized", "test_queries_opened": False})


def test_positive_registered_cli_preflight_and_rejects_substituted_reference_before_source_read(tmp_path, monkeypatch):
    from experiments.benchmark_20261019 import registered_diagnostics_v2 as runner

    n, heldout_n, proj_n, dim = 524288, 1000000, 1048576, 2
    root = tmp_path / "inputs"; root.mkdir()
    rng = np.random.default_rng(90210)
    roles = {
        "dev_queries": (4096, 0), "train_512k": (n, 10000),
        "ref_heldout": (heldout_n, 700000), "proj_1m": (proj_n, 1800000),
    }
    arrays, manifest = {}, {
        "schema": "test", "dataset_id": "synthetic", "manifest_id": "manifest-id",
        "source": {"metric": "euclidean", "shape": [3000000, 3], "dtype": "float32"},
        "role_arrays": {}, "role_id_arrays": {}, "role_sizes": {},
        "role_array_sha256": {}, "role_id_sha256": {},
        "identity_audit": {},
    }
    for role, (count, offset) in roles.items():
        selector = np.arange(offset, offset + count, dtype=np.int64)
        ids = np.arange(offset + 100, offset + count + 100, dtype=np.uint32)
        sel_path, ids_path = root / f"{role}.rows.npy", root / f"{role}.ids.npy"
        np.save(sel_path, selector, allow_pickle=False); np.save(ids_path, ids, allow_pickle=False)
        manifest["role_arrays"][role] = str(sel_path)
        manifest["role_id_arrays"][role] = str(ids_path)
        manifest["role_sizes"][role] = count
        manifest["role_array_sha256"][role] = _sha(sel_path)
        manifest["role_id_sha256"][role] = _sha(ids_path)
        arrays[role] = {"selector": selector, "ids": ids, "selector_path": sel_path,
                        "ids_path": ids_path, "coords": rng.standard_normal((count, dim)).astype(np.float32)}
    # Distinct canonical arrays make wrong-role and wrong-order substitutions observable.
    coordinate_records = {}
    fit_roles = {"dev_queries": "dev_queries", "train_512k": "train",
                 "ref_heldout": "ref_heldout", "proj_1m": "projection"}
    fit = {"schema": "synthetic-fit", "status": "complete", "rows": n, "dimension": dim,
           "method": "N2", "role_manifest_id": manifest["manifest_id"],
           "role_manifest_sha256": None, "inference_roles": {}}
    manifest_path = root / "manifest.json"
    fit["role_manifest_sha256"] = "pending"
    for role, (_, _) in roles.items():
        fit_role = fit_roles[role]
        item = arrays[role]
        coord_path = root / f"{role}.coords.npy"
        np.save(coord_path, item["coords"], allow_pickle=False)
        rec = {"path": str(coord_path), "sha256": _sha(coord_path),
               "dtype": "float32", "shape": list(item["coords"].shape)}
        ids_sha = manifest["role_id_sha256"][role]
        fit["inference_roles"][fit_role] = {
            "coordinates": rec, "ids_path": str(item["ids_path"]), "ids_sha256": ids_sha,
            "rows": len(item["ids"]), "role_manifest_id": manifest["manifest_id"]}
        coordinate_records[role] = {"path": str(coord_path), "sha256": rec["sha256"],
                                     "receipt": "fit", "receipt_role": fit_role}
    fit_path = root / "fit.json"
    fit["role_manifest_sha256"] = _sha(manifest_path) if manifest_path.exists() else ""
    manifest["identity_audit"]["exact_vector_digests"] = {"path": str(root / "digests.npy")}
    digest_len = max(offset + count for count, offset in roles.values())
    digest_path = root / "digests.npy"
    np.save(digest_path, np.zeros(digest_len, dtype="V16"), allow_pickle=False)
    manifest["identity_audit"]["exact_vector_digests"]["sha256"] = _sha(digest_path)
    np.save(digest_path, np.zeros(digest_len, dtype="V16"), allow_pickle=False)
    manifest_path.write_text(json.dumps(manifest))
    fit["role_manifest_sha256"] = _sha(manifest_path)
    fit_path.write_text(json.dumps(fit))

    audit_path = root / "audit.json"
    audit_path.write_text(json.dumps({"status": "passed", "failures": [],
        "manifest_id": manifest["manifest_id"], "manifest_sha256": _sha(manifest_path),
        "checked_sidecars": [{"path": str(digest_path), "sha256": _sha(digest_path)}]}))
    review_path = root / "fit-review.json"
    review_path.write_text(json.dumps({"status": "passed", "failures": [],
        "test_queries_opened": False,
        "fit_receipt": {"path": str(fit_path), "sha256": _sha(fit_path)},
        "role_audit": {"path": str(audit_path), "sha256": _sha(audit_path)},
        "checked_files": [{"path": str(manifest_path), "sha256": _sha(manifest_path)}]}))

    train = arrays["train_512k"]; held = arrays["ref_heldout"]; proj = arrays["proj_1m"]
    union_coords = np.concatenate([train["coords"], proj["coords"]])
    union_path = root / "train_union.coords.npy"; np.save(union_path, union_coords, allow_pickle=False)
    union_sha = _sha(union_path)
    summary_paths = []
    panel_records = []
    for query_kind in ("dev_queries", "fitted_train_prefix4096"):
        qrole = "dev_queries" if query_kind == "dev_queries" else "train_512k"
        q = arrays[qrole]
        qcoords = q["coords"] if query_kind == "dev_queries" else q["coords"][:4096]
        qpath = root / (f"{query_kind}.coords.npy")
        np.save(qpath, qcoords, allow_pickle=False); qsha = _sha(qpath)
        for panel_name, reference_roles, reference_coord_path, reference_sha in (
            ("ref-train-512k", ["train_512k"], train["selector_path"], _sha(train["selector_path"])),
            ("ref_heldout_1000000", ["ref_heldout"], held["selector_path"], _sha(held["selector_path"])),
            ("train_union_proj_3x", ["train_512k", "proj_1m"], union_path, union_sha),
        ):
            if panel_name == "ref-train-512k": ref_coords = train["coords"]
            elif panel_name == "ref_heldout_1000000": ref_coords = held["coords"]
            else: ref_coords = union_coords
            ref_map_path = root / f"{query_kind}.{panel_name}.reference.npy"
            np.save(ref_map_path, ref_coords, allow_pickle=False); ref_sha = _sha(ref_map_path)
            source_query = {"role": qrole, "rows_path": str(q["selector_path"]),
                "rows_sha256": _sha(q["selector_path"]), "ids_path": str(q["ids_path"]),
                "ids_sha256": _sha(q["ids_path"]), "rows": len(q["ids"]),
                "prefix_rows": 4096 if query_kind.startswith("fitted") else None}
            refs = []
            for role in reference_roles:
                value = arrays[role]
                refs.append({"role": role, "rows_path": str(value["selector_path"]),
                    "rows_sha256": _sha(value["selector_path"]), "ids_path": str(value["ids_path"]),
                    "ids_sha256": _sha(value["ids_path"]), "rows": len(value["ids"])})
            summary = {"identity": {
                "config": {"user": {"dataset_id": "synthetic", "method": "N2", "training_rows": n,
                    "role_manifest_id": manifest["manifest_id"], "role_manifest_sha256": _sha(manifest_path),
                    "query_role": query_kind, "reference_panel": panel_name,
                    "coordinate_sha256": {"query": qsha, "reference": ref_sha}}},
                "input_sha256": {str(qpath): qsha, str(ref_map_path): ref_sha},
                "source_role_identity": {"manifest_id": manifest["manifest_id"],
                    "manifest_path": str(manifest_path), "manifest_sha256": _sha(manifest_path),
                    "query": source_query, "reference_roles": refs}}}
            summary_path = root / f"summary-{query_kind}-{panel_name}.json"
            summary_path.write_text(json.dumps(summary)); summary_sha = _sha(summary_path)
            summary_paths.append(summary_path)
            panel_records.append({"summary": {"path": str(summary_path), "sha256": summary_sha},
                "fit": {"path": str(fit_path), "sha256": _sha(fit_path)},
                "fit_review": {"path": str(review_path), "sha256": _sha(review_path)},
                "projection": None, "role_manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
                "exact_registered_query_order": True, "exact_registered_reference_order": True,
                "query_and_reference_coordinates_bitwise_equal_reviewed_model": True})
    coordinate_review_path = root / "coordinate-review.json"
    coordinate_review_path.write_text(json.dumps({"schema": "benchmark-manager-public-score-coordinate-review-v1",
        "status": "passed", "failures": [], "source_vectors_read": False,
        "spec": {"path": str(review_path), "sha256": _sha(review_path)}, "panels": panel_records}))
    registration_path = root / "registration.json"
    registration_path.write_text(json.dumps({"schema": "benchmark-diagnostics-registration-v1",
        "bounded_geometry": {"query_count": 4096, "panel": "all 4096 dev_queries in their frozen order",
                             "k_values": [5, 15, 50, 100, 250, 500, 1000]}}))
    spec = {"dataset_id": "synthetic", "role_manifest_id": manifest["manifest_id"],
        "training_rows": n, "map_dimensions": dim, "method": "N2", "source_metric": "euclidean",
        "claim_scope": "synthetic test", "role_manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
        "implementation": {"path": str(Path(runner.__file__).resolve()), "sha256": _sha(runner.__file__)},
        "role_audit": {"path": str(audit_path), "sha256": _sha(audit_path)},
        "diagnostics_registration": {"path": str(registration_path), "sha256": _sha(registration_path)},
        "fit_receipt": {"path": str(fit_path), "sha256": _sha(fit_path)},
        "fit_review": {"path": str(review_path), "sha256": _sha(review_path)},
        "coordinate_review": {"path": str(coordinate_review_path), "sha256": _sha(coordinate_review_path)},
        "geometry": {"query_role": "dev_queries", "reference_role": "dev_queries"},
        "coordinates": coordinate_records,
        "collapse_panels": [{"name": f"ref-train-512k", "roles": ["train_512k"]},
            {"name": "ref_heldout_1000000", "roles": ["ref_heldout"]},
            {"name": "train_union_proj_3x", "roles": ["train_512k", "proj_1m"]}],
        "source_artifact_path": str(root / "source-dev.npy"), "output": str(root / "result.json")}
    spec_path = root / "spec.json"; spec_path.write_text(json.dumps(spec))

    class Store:
        dtype = np.dtype("float32"); identity = "test-store"
        def read_rows(self, rows, dtype=None): return np.zeros((len(rows), 3), dtype=np.float32)
        def release(self): pass
    opened = []
    monkeypatch.setattr(runner, "open_verified_store", lambda source: (opened.append(True) or Store()))
    monkeypatch.setattr(runner, "exact_geometry_diagnostics", lambda *a, **k: {"query_count": 4096})
    def bind(value, *args, **kwargs):
        value = dict(value); value["registration_binding"] = {"role_inputs": []}; return value
    monkeypatch.setattr(runner, "bind_registered_diagnostics", bind)
    monkeypatch.setattr(runner, "coordinate_collapse_diagnostics", lambda xy, dig, ids:
                        {"coordinate_rows": len(xy), "groups": []})
    result = runner.run(spec_path)
    assert result["status"] == "complete" and opened == [True]
    assert {x["panel"] for x in result["collapse"]} == {
        "ref-train-512k", "ref_heldout_1000000", "train_union_proj_3x"}
    assert all(len(x["result"]["registration_binding"]["role_inputs"]) == len(x["roles"])
               for x in result["collapse"])

    # A valid-looking but substituted reference array must fail against the
    # accepted fit receipt before opening the source store.
    bad = root / "substituted-reference.npy"
    np.save(bad, np.zeros((heldout_n, dim), dtype=np.float32), allow_pickle=False)
    bad_spec = json.loads(spec_path.read_text())
    bad_spec["coordinates"]["ref_heldout"]["path"] = str(bad)
    bad_spec["coordinates"]["ref_heldout"]["sha256"] = _sha(bad)
    bad_spec["output"] = str(root / "rejected.json")
    bad_spec["source_artifact_path"] = str(root / "should-not-read.npy")
    bad_path = root / "bad-spec.json"; bad_path.write_text(json.dumps(bad_spec))
    opened.clear()
    with pytest.raises(ValueError, match="disagrees with fit:ref_heldout"):
        runner.run(bad_path)
    assert opened == []

    # Exercise the real UMAP receipt shape: dimension under parameters,
    # fit-bound IDs recorded as the .npy file SHA, projection coordinates in a
    # separate receipt, and the UMAP-specific sealed-test review field.
    umap_fit = {
        "schema": "synthetic-umap-fit", "status": "complete",
        "training_size": n, "parameters": {"dimension": dim},
        "method": "U2-d", "role_manifest_id": manifest["manifest_id"],
        "role_manifest_sha256": _sha(manifest_path),
        "graph_receipt_path": str(root / "graph.json"),
        "graph_receipt_sha256": "graph-sha",
        "coordinates": {"train": fit["inference_roles"]["train"]["coordinates"]},
        "role_identity": {},
    }
    graph_path = root / "graph.json"; graph_path.write_text("{}")
    umap_fit["graph_receipt_sha256"] = _sha(graph_path)
    for role, fit_role in fit_roles.items():
        item = arrays[role]
        umap_fit["role_identity"][fit_role] = {
            "ids_path": str(item["ids_path"]),
            "ordered_ids_sha256": _sha(item["ids_path"]),
        }
    umap_fit_path = root / "umap-fit.json"
    umap_fit_path.write_text(json.dumps(umap_fit))
    umap_fit_sha = _sha(umap_fit_path)
    umap_projection_roles = {}
    for role, fit_role in fit_roles.items():
        if role == "train_512k":
            continue
        rec = coordinate_records[role]
        umap_projection_roles[fit_role] = {
            "path": rec["path"], "sha256": rec["sha256"],
            "dtype": "float32", "shape": list(arrays[role]["coords"].shape),
        }
    umap_projection = {
        "schema": "synthetic-umap-projection", "status": "complete",
        "projection_only": True, "method": "U2-d", "dimension": dim,
        "training_size": n, "role_manifest_id": manifest["manifest_id"],
        "role_manifest_sha256": _sha(manifest_path),
        "fit_receipt_path": str(umap_fit_path), "fit_receipt_sha256": umap_fit_sha,
        "graph_receipt_path": str(graph_path), "graph_receipt_sha256": _sha(graph_path),
        "insertion_batch_permutation_qualification": {"passed": True},
        "saved_train_coordinates": {**umap_fit["coordinates"]["train"],
                                     "unchanged_after_insertion": True},
        "projection_roles": umap_projection_roles,
    }
    umap_projection_path = root / "umap-projection.json"
    umap_projection_path.write_text(json.dumps(umap_projection))
    umap_projection_sha = _sha(umap_projection_path)
    umap_review = {
        "schema": "benchmark-manager-umap-fit-review-v1", "status": "passed",
        "failures": [], "sealed_test_values_read": False,
        "fit_receipt": {"path": str(umap_fit_path), "sha256": umap_fit_sha},
        "role_audit": {"path": str(audit_path), "sha256": _sha(audit_path)},
        "checked_files": [{"path": str(manifest_path), "sha256": _sha(manifest_path)}],
    }
    umap_review_path = root / "umap-review.json"
    umap_review_path.write_text(json.dumps(umap_review))
    umap_review_sha = _sha(umap_review_path)

    umap_panels = []
    for panel in panel_records:
        summary_path = Path(panel["summary"]["path"])
        summary = json.loads(summary_path.read_text())
        summary["identity"]["config"]["user"]["method"] = "U2-d"
        summary_path.write_text(json.dumps(summary))
        panel["summary"]["sha256"] = _sha(summary_path)
        panel["fit"] = {"path": str(umap_fit_path), "sha256": umap_fit_sha}
        panel["fit_review"] = {"path": str(umap_review_path), "sha256": umap_review_sha}
        panel["projection"] = {"path": str(umap_projection_path), "sha256": umap_projection_sha}
        umap_panels.append(panel)
    coordinate_review_path.write_text(json.dumps({
        "schema": "benchmark-manager-public-score-coordinate-review-v1",
        "status": "passed", "failures": [], "source_vectors_read": False,
        "spec": {"path": str(umap_review_path), "sha256": umap_review_sha},
        "panels": umap_panels,
    }))

    umap_records = {}
    for role, fit_role in fit_roles.items():
        kind = "fit" if role == "train_512k" else "projection"
        umap_records[role] = {**coordinate_records[role], "receipt": kind,
                              "receipt_role": fit_role}
    umap_spec = json.loads(spec_path.read_text())
    umap_spec.update({
        "method": "U2-d", "fit_receipt": {"path": str(umap_fit_path), "sha256": umap_fit_sha},
        "fit_review": {"path": str(umap_review_path), "sha256": umap_review_sha},
        "projection_receipt": {"path": str(umap_projection_path), "sha256": umap_projection_sha},
        "coordinates": umap_records,
        "implementation": {"path": str(Path(runner.__file__).resolve()),
                           "sha256": _sha(runner.__file__)},
        "coordinate_review": {"path": str(coordinate_review_path), "sha256": _sha(coordinate_review_path)},
        "output": str(root / "umap-result.json"),
        "source_artifact_path": str(root / "umap-source-dev.npy"),
    })
    umap_spec_path = root / "umap-spec.json"
    umap_spec_path.write_text(json.dumps(umap_spec))
    opened.clear()
    result = runner.run(umap_spec_path)
    assert result["status"] == "complete" and opened == [True]

    bad_umap = json.loads(umap_spec_path.read_text())
    bad_umap["coordinates"]["ref_heldout"]["path"] = str(bad)
    bad_umap["coordinates"]["ref_heldout"]["sha256"] = _sha(bad)
    bad_umap["output"] = str(root / "umap-rejected.json")
    bad_umap["source_artifact_path"] = str(root / "umap-should-not-read.npy")
    bad_umap_path = root / "bad-umap-spec.json"
    bad_umap_path.write_text(json.dumps(bad_umap))
    opened.clear()
    with pytest.raises(ValueError, match="disagrees with projection:ref_heldout"):
        runner.run(bad_umap_path)
    assert opened == []
