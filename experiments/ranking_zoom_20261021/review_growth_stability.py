"""Independently check registered OpenAlex growth for native or common fit receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

from experiments.benchmark_20261019.publish_first_test_gate import binding, read, sha, write


PINS = {
    "experiments/benchmark_20261019/growth_stability_adapter_v2.py": "0c15e3ae980b302eafc7a2782576011211630aeb4a1e7dff255365e8c25e8c9a",
    "experiments/benchmark_20261019/report.py": "9f9497f96359a96812460a26cbd9664c6e4384e5d816fc93f5fbadcbbc1c5354",
}


def close(actual, expected):
    assert np.isclose(actual, expected, rtol=2e-10, atol=2e-10), (actual, expected)


def review(spec_path, job_path, output_path, result_path):
    spec, job, output = [read(p) for p in (spec_path, job_path, output_path)]
    assert output["status"] == "complete"
    assert output["schema"] == "benchmark-growth-stability-adapter-result-v2"
    assert output["dataset_id"] == spec["dataset_id"] == "openalex-denseon"
    assert output["method"] == spec["method"] == "N2"
    assert output["dimension"] == spec["dimension"] == 2
    assert output["training_sizes"] == [2000000, 4000000]
    assert output["sealed_test_values_read"] is False
    unsigned = {k: v for k, v in output.items() if k != "result_sha256"}
    assert hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest() == output["result_sha256"]
    assert job["status"] == "complete" and job["returncode"] == 0
    job_spec = read(Path(job_path).parent / "spec.json")
    assert job["id"] == job_spec["id"]
    assert hashlib.sha256(json.dumps(job_spec, sort_keys=True).encode()).hexdigest() == job["spec_sha256"]
    assert str(spec_path.resolve()) in job_spec["argv"]
    assert str(output_path.resolve()) in job_spec["expected_outputs"] == job["expected_outputs"]
    repo = Path(__file__).resolve().parents[2]
    for snapshot_key in ("source_snapshot_before", "source_snapshot_after"):
        snap_meta = job[snapshot_key]
        snap = read(snap_meta["path"])
        identity = hashlib.sha256(json.dumps(snap["files"], sort_keys=True).encode()).hexdigest()
        assert identity == snap["identity_sha256"] == snap_meta["identity_sha256"]
        for name, digest in PINS.items():
            assert snap["files"][name] == sha(repo / name) == digest
    assert not set(job["source_files_changed_during_job"]) & set(PINS)
    for key in ("registration", "matrix_freeze", "role_manifest", "role_audit"):
        assert binding(spec[key]["path"]) == spec[key] == output["input_bindings"][key]
    manifest_path = Path(spec["role_manifest"]["path"])
    manifest = read(manifest_path)
    fits = {}
    for size in ("2000000", "4000000"):
        declared = spec["fits"][size]
        assert declared == output["input_bindings"]["fits"][size]
        for item in declared.values():
            assert binding(item["path"]) == item
        fit = read(declared["fit_receipt"]["path"])
        accepted = read(declared["fit_review"]["path"])
        assert accepted["status"] == "passed" and not accepted.get("failures")
        assert accepted["fit_receipt"] == declared["fit_receipt"]
        assert accepted["role_audit"] == spec["role_audit"]
        fit_size = fit.get("rows", fit.get("binding", {}).get("train_rows"))
        fit_dimension = fit.get("dimension", fit.get("binding", {}).get("dimension"))
        assert fit_size == int(size) and fit_dimension == 2
        fits[size] = fit
    assert set(output["panels"]) == {"dev_queries", "fitted_train_prefix4096"}
    checked = []
    for panel, observed in output["panels"].items():
        source_role = "dev_queries" if panel == "dev_queries" else "train_512k"
        ids_path = (manifest_path.parent / manifest["role_id_arrays"][source_role]).resolve()
        assert sha(ids_path) == manifest["role_id_sha256"][source_role]
        ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)[:4096]
        assert len(ids) == 4096 and len(np.unique(ids)) == 4096
        assert observed["schema"] == "benchmark-growth-stability-v1"
        assert observed["rows"] == 4096 and observed["dimensions"] == 2
        assert observed["panel"] == panel
        assert observed["ordered_ids_sha256"] == hashlib.sha256(np.ascontiguousarray(ids).view(np.uint8)).hexdigest()
        assert observed["query_ids_artifact"]["path"] == str(ids_path)
        assert observed["query_ids_artifact"]["sha256"] == sha(ids_path)
        if panel != "dev_queries":
            assert observed["query_ids_artifact"]["prefix_rows"] == 4096
        arrays = []
        role = "dev_queries" if panel == "dev_queries" else "train"
        for size in ("2000000", "4000000"):
            record = fits[size]["inference_roles"][role]
            coords = record["coordinates"]
            assert binding(coords["path"])["sha256"] == coords["sha256"]
            saved = np.load(coords["path"], mmap_mode="r", allow_pickle=False)
            assert saved.dtype == np.float32 and saved.shape == (4096 if role == "dev_queries" else int(size), 2)
            bound = observed["coordinate_artifacts"][size]
            assert bound == {"path": coords["path"], "sha256": coords["sha256"], "shape": list(saved.shape), "dtype": "float32"}
            fit_ids_path = Path(record["ids_path"])
            assert sha(fit_ids_path) == (record.get("ids_sha256") or record["ordered_ids_sha256"])
            assert np.array_equal(np.load(fit_ids_path, mmap_mode="r", allow_pickle=False)[:4096], ids)
            arrays.append(np.asarray(saved[:4096], dtype=np.float64))
        x, y = arrays
        xc, yc = x - x.mean(0), y - y.mean(0)
        rotation, _ = orthogonal_procrustes(yc, xc)
        transformed = yc @ rotation
        scale = np.sum(transformed * xc) / np.sum(yc ** 2)
        aligned = transformed * scale + x.mean(0)
        normalizer = np.quantile(np.sqrt(np.sum(xc ** 2, axis=1)), .9)
        close(observed["fitted_scale"], scale)
        close(observed["orthogonal_transform_determinant"], np.linalg.det(rotation))
        close(observed["normalizer_2m_q90_distance_to_centroid"], normalizer)
        for label, differences in (("native", y - x), ("aligned", aligned - x)):
            distances = np.sqrt(np.sum(differences ** 2, axis=1))
            for percentile in (50, 95, 99):
                expected = np.quantile(distances, percentile / 100)
                close(observed[label + "_movement"][f"p{percentile}"], expected)
                close(observed[label + "_movement_normalized"][f"p{percentile}"], expected / normalizer)
        rng = np.random.default_rng(20261019)
        i = rng.integers(4096, size=100000)
        j = rng.integers(4095, size=100000)
        j = j + (j >= i)
        dx = np.sqrt(np.sum((x[i] - x[j]) ** 2, axis=1))
        dy = np.sqrt(np.sum((y[i] - y[j]) ** 2, axis=1))
        rho = spearmanr(dx, dy).statistic
        pair = observed["distance_spearman"]
        assert pair["pairs"] == 100000 and pair["seed"] == 20261019
        close(pair["rho_2m_vs_4m"], rho)
        assert observed["registration_binding"]["registration_sha256"] == spec["registration"]["sha256"]
        checked.append({"panel": panel, "rows": 4096, "independent_distance_spearman": float(rho),
                        "independent_fitted_scale": float(scale), "movement_quantiles_checked": 12})
    result = {"schema": "benchmark-independent-growth-stability-review-v1", "status": "passed", "failures": [],
              "input_spec": binding(spec_path), "scheduler_receipt": binding(job_path), "output": binding(output_path),
              "reviewer": binding(__file__), "frozen_dependencies": PINS, "panels": checked,
              "independent_arithmetic": "SciPy orthogonal_procrustes, direct least-squares scale, SciPy Spearman ranks",
              "test_values_read": False}
    assert not result_path.exists()
    write(result_path, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("spec", "job", "output", "result"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    review(args.spec, args.job, args.output, args.result)
