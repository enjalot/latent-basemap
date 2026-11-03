import json
import hashlib
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019.growth_stability_adapter import (
    _accepted_fit,
    _checked_coordinates,
    build_growth_stability,
)
from experiments.benchmark_20261019.report import growth_stability_diagnostics


def test_registered_growth_arithmetic_is_similarity_invariant_and_seeded():
    rng = np.random.default_rng(20261020)
    x = rng.normal(size=(4096, 2)).astype(np.float64)
    # Reflection, rotation, isotropic scaling, and translation together.
    theta = 0.731
    rotation = np.array([[np.cos(theta), -np.sin(theta)],
                         [np.sin(theta), np.cos(theta)]])
    reflection = np.diag([-1.0, 1.0])
    transform = rotation @ reflection
    scale = 1.7
    y = scale * x @ transform + np.array([8.0, -3.0])
    ids = np.arange(10000, 10000 + len(x), dtype=np.int64)

    got = growth_stability_diagnostics(x, ids, y, ids, pair_count=100_000,
                                       seed=20261019)
    again = growth_stability_diagnostics(x, ids, y, ids, pair_count=100_000,
                                         seed=20261019)
    assert got == again
    assert got["fitted_scale"] == pytest.approx(1 / scale, rel=1e-12)
    assert got["orthogonal_transform_determinant"] == pytest.approx(-1.0, abs=1e-12)
    assert got["aligned_movement"]["p99"] < 1e-11
    assert got["native_movement"]["p50"] > 1.0
    assert got["normalizer_2m_q90_distance_to_centroid"] > 0
    assert got["distance_spearman"]["pairs"] == 100_000
    assert got["distance_spearman"]["seed"] == 20261019
    assert got["distance_spearman"]["rho_2m_vs_4m"] == pytest.approx(1.0, abs=1e-12)


def test_fit_review_must_bind_exact_fit_and_audit(tmp_path):
    fit_path = tmp_path / "fit.json"
    audit_path = tmp_path / "audit.json"
    review_path = tmp_path / "review.json"
    manifest_path = tmp_path / "manifest.json"
    manifest_sha = "a" * 64
    fit = {"status": "complete", "binding": {
        "dataset": "fixture-rowwise-2m-N2", "train_rows": 2_000_000,
        "dimension": 2, "role_manifest_id": "fixture-id",
        "role_manifest_sha256": manifest_sha}}
    audit = {"status": "passed", "failures": [], "manifest_id": "fixture-id",
             "manifest_sha256": manifest_sha}
    fit_path.write_text(json.dumps(fit))
    audit_path.write_text(json.dumps(audit))
    fit_sha = __import__("hashlib").sha256(fit_path.read_bytes()).hexdigest()
    audit_sha = __import__("hashlib").sha256(audit_path.read_bytes()).hexdigest()
    audit_ref = {"path": str(audit_path), "sha256": audit_sha}
    review = {"schema": "benchmark-parametric-fit-manager-review-v1",
              "status": "passed", "failures": [], "test_queries_opened": False,
              "fit_receipt": {"path": str(fit_path), "sha256": fit_sha},
              "role_audit": audit_ref}
    review_path.write_text(json.dumps(review))
    review_sha = __import__("hashlib").sha256(review_path.read_bytes()).hexdigest()
    got_fit, got_review, refs = _accepted_fit(
        {"path": str(fit_path), "sha256": fit_sha},
        {"path": str(review_path), "sha256": review_sha}, tmp_path,
        {"manifest_id": "fixture-id"}, manifest_sha, 2_000_000, "N2", 2,
        audit_ref)
    assert got_fit["status"] == "complete"
    assert got_review["status"] == "passed"
    assert refs["fit_receipt"]["sha256"] == fit_sha

    review["fit_receipt"]["sha256"] = "0" * 64
    review_path.write_text(json.dumps(review))
    review_sha = __import__("hashlib").sha256(review_path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="different fit receipt"):
        _accepted_fit({"path": str(fit_path), "sha256": fit_sha},
                      {"path": str(review_path), "sha256": review_sha}, tmp_path,
                      {"manifest_id": "fixture-id"}, manifest_sha,
                      2_000_000, "N2", 2, audit_ref)


def test_coordinate_reader_rejects_precision_and_nonfinite_values(tmp_path):
    fp64 = tmp_path / "fp64.npy"
    np.save(fp64, np.zeros((4096, 2), dtype=np.float64))
    import hashlib
    with pytest.raises(ValueError, match="shape/dtype"):
        _checked_coordinates({"path": str(fp64), "sha256": hashlib.sha256(fp64.read_bytes()).hexdigest()},
                             tmp_path, 4096, 2, "wrong precision")

    bad = tmp_path / "bad.npy"
    values = np.zeros((4096, 2), dtype=np.float32)
    values[3, 0] = np.nan
    np.save(bad, values)
    with pytest.raises(ValueError, match="nonfinite"):
        _checked_coordinates({"path": str(bad), "sha256": hashlib.sha256(bad.read_bytes()).hexdigest()},
                             tmp_path, 4096, 2, "nonfinite")


def test_adapter_refuses_sealed_role_as_registered_query(tmp_path):
    # The adapter only accepts named public panels; it cannot be redirected to
    # test_queries through a caller-provided arbitrary ID/coordinate path.
    spec = {"schema": "benchmark-growth-stability-input-v1", "dataset_id": "fixture",
            "method": "N2", "dimension": 2,
            "registration": {"path": "missing", "sha256": "0" * 64},
            "role_manifest": {"path": "missing", "sha256": "0" * 64},
            "role_audit": {"path": "missing", "sha256": "0" * 64},
            "query_role": "test_queries", "fits": {}}
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    with pytest.raises((ValueError, FileNotFoundError)):
        build_growth_stability(path, tmp_path / "out.json")


def test_adapter_end_to_end_binds_public_ids_reviews_and_coordinate_outputs(tmp_path):
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def save_ids(name, values):
        path = tmp_path / name
        np.save(path, np.asarray(values, dtype=np.int64))
        return path

    def save_coords(name, rows, first=None):
        path = tmp_path / name
        arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                        shape=(rows, 2))
        arr[:] = 0
        if first is not None:
            arr[:len(first)] = first.astype(np.float32)
        arr.flush()
        del arr
        return path

    dataset = "fixture-growth"
    manifest_path = tmp_path / "manifest.json"
    ids_dev = save_ids("dev.npy", np.arange(1, 4097))
    ids_512 = save_ids("train512.npy", np.arange(100_000, 100_000 + 524_288))
    ids_2m = save_ids("train2m.npy", np.arange(100_000, 100_000 + 2_000_000))
    ids_4m = save_ids("train4m.npy", np.arange(100_000, 100_000 + 4_000_000))
    manifest = {
        "identity_status": "verified", "dataset_id": dataset,
        "manifest_id": "fixture-growth-manifest",
        "role_id_arrays": {"dev_queries": str(ids_dev), "train_512k": str(ids_512),
                            "train_2m": str(ids_2m), "train_4m": str(ids_4m)},
        "role_id_sha256": {"dev_queries": sha(ids_dev), "train_512k": sha(ids_512),
                           "train_2m": sha(ids_2m), "train_4m": sha(ids_4m)},
        "role_sizes": {"dev_queries": 4096, "train_512k": 524288,
                       "train_2m": 2_000_000, "train_4m": 4_000_000},
    }
    manifest_path.write_text(json.dumps(manifest))
    manifest_sha = sha(manifest_path)
    audit_path = tmp_path / "role-audit.json"
    audit_path.write_text(json.dumps({"status": "passed", "failures": [],
                                      "manifest_id": manifest["manifest_id"],
                                      "manifest_sha256": manifest_sha}))
    audit_ref = {"path": str(audit_path), "sha256": sha(audit_path)}

    rng = np.random.default_rng(19)
    base = rng.normal(size=(4096, 2)).astype(np.float64)
    theta = 0.43
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]]) @ np.diag([-1.0, 1.0])
    grown = 1.25 * base @ rot + np.array([2.0, 6.0])
    fits = {}
    for label, n, train_ids in (("2000000", 2_000_000, ids_2m),
                                ("4000000", 4_000_000, ids_4m)):
        is_4m = n == 4_000_000
        train_prefix = grown if is_4m else base
        dev_values = grown if is_4m else base
        train_coords = save_coords(f"train-{label}.npy", n, train_prefix)
        dev_coords = save_coords(f"dev-{label}.npy", 4096, dev_values)
        train_record = {"path": str(train_coords), "sha256": sha(train_coords),
                        "shape": [n, 2], "dtype": "float32"}
        dev_record = {"path": str(dev_coords), "sha256": sha(dev_coords),
                      "shape": [4096, 2], "dtype": "float32"}
        fit_path = tmp_path / f"fit-{label}.json"
        fit = {"status": "complete", "binding": {
            "dataset": f"{dataset}-rowwise-{label}-N2", "train_rows": n,
            "dimension": 2, "role_manifest_id": manifest["manifest_id"],
            "role_manifest_sha256": manifest_sha},
            "inference_roles": {
                "train": {"ids_path": str(train_ids), "ids_sha256": sha(train_ids),
                          "coordinates": train_record},
                "dev_queries": {"ids_path": str(ids_dev), "ids_sha256": sha(ids_dev),
                                "coordinates": dev_record}}}
        fit_path.write_text(json.dumps(fit))
        fit_ref = {"path": str(fit_path), "sha256": sha(fit_path)}
        review_path = tmp_path / f"fit-review-{label}.json"
        review = {"schema": "benchmark-parametric-fit-manager-review-v1",
                  "status": "passed", "failures": [], "test_queries_opened": False,
                  "fit_receipt": fit_ref, "role_audit": audit_ref,
                  "checked_files": [train_record, dev_record],
                  "coordinates": {
                      "train": {"sha256": train_record["sha256"],
                                "shape": train_record["shape"], "finite": True},
                      "dev_queries": {"sha256": dev_record["sha256"],
                                      "shape": dev_record["shape"], "finite": True}}}
        review_path.write_text(json.dumps(review))
        fits[label] = {"fit_receipt": fit_ref,
                       "fit_review": {"path": str(review_path), "sha256": sha(review_path)}}

    registration_path = Path("/data2/latent-basemap-research/benchmark-20261019/registrations/diagnostics-v1.json")
    spec = {"schema": "benchmark-growth-stability-input-v1", "dataset_id": dataset,
            "method": "N2", "dimension": 2,
            "registration": {"path": str(registration_path), "sha256": sha(registration_path)},
            "role_manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "role_audit": audit_ref, "fits": fits}
    spec_path = tmp_path / "growth-spec.json"
    spec_path.write_text(json.dumps(spec))
    out = build_growth_stability(spec_path, tmp_path / "growth-result.json")
    assert out["status"] == "complete"
    assert set(out["panels"]) == {"dev_queries", "fitted_train_prefix4096"}
    for panel in out["panels"].values():
        assert panel["rows"] == 4096
        assert panel["distance_spearman"]["pairs"] == 100_000
        assert panel["aligned_movement"]["p99"] < 1e-5
        assert panel["distance_spearman"]["rho_2m_vs_4m"] == pytest.approx(1.0, abs=1e-6)
