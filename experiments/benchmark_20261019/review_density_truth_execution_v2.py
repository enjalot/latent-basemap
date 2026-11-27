"""Review admitted public density truth execution and all three saved populations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .metrics import _validate_truth
from .publish_first_test_gate import binding, read, sha, write


def array_digest(values):
    arr = np.ascontiguousarray(values)
    h = hashlib.sha256(arr.dtype.str.encode("ascii"))
    h.update(json.dumps(list(arr.shape), separators=(",", ":")).encode("ascii"))
    h.update(memoryview(arr).cast("B"))
    return h.hexdigest()


def review(root, output):
    admission_path = root / "reports/manager-openalex2m-density-truth-admission-v1.json"
    assert sha(admission_path) == "e28b6c2c84e7b1b927eb93a1d6d814cc6671434a6b48867d9fa8857beba74343"
    admission = read(admission_path)
    assert admission["status"] == "admitted" and not admission["failures"]
    spec_path = Path(admission["job"]["path"])
    assert binding(spec_path) == admission["job"]
    spec = read(spec_path)
    job_path = root / "jobs" / spec["id"] / "receipt.json"
    job = read(job_path)
    assert job["status"] == "complete" and job["returncode"] == 0
    assert read(job_path.parent / "spec.json") == spec
    assert hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() == job["spec_sha256"]
    assert job["expected_outputs"] == spec["expected_outputs"]
    repo = Path(__file__).resolve().parents[2]
    pins = admission["unchanged_qualified_code"]
    for key in ("source_snapshot_before", "source_snapshot_after"):
        snap_meta = job[key]
        snap = read(snap_meta["path"])
        ident = hashlib.sha256(json.dumps(snap["files"], sort_keys=True).encode()).hexdigest()
        assert ident == snap["identity_sha256"] == snap_meta["identity_sha256"]
        for name, digest in pins.items():
            assert snap["files"][name] == sha(repo / name) == digest
    assert not set(job["source_files_changed_during_job"]) & set(pins)
    receipt_path = Path(spec["expected_outputs"][0])
    receipt = read(receipt_path)
    unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    assert hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest() == receipt["receipt_sha256"]
    assert receipt["status"] == "complete" and receipt["dataset_id"] == "openalex-denseon"
    assert receipt["query_role"] == "dev_queries" and receipt["reference_role"] == "proj_4m"
    assert receipt["fixed_model_training_rows"] == 2000000
    assert receipt["reference_prefix_counts"] == [1000000, 2000000, 4000000]
    assert receipt["method_independent_truth"] is True and receipt["test_vectors_opened"] is False
    assert not receipt["test_gate_receipts"]
    manifest_path = Path(receipt["manifest_path"])
    manifest = read(manifest_path)
    assert sha(manifest_path) == receipt["manifest_sha256"]
    assert manifest["manifest_id"] == receipt["manifest_id"]
    audit_path = Path(receipt["role_audit"]["path"])
    assert sha(audit_path) == receipt["role_audit"]["sha256"]
    audit = read(audit_path)
    assert audit["status"] == "passed" and not audit["failures"]
    assert audit["manifest_sha256"] == receipt["manifest_sha256"]
    for name, digest in receipt["code_sha256"].items():
        assert sha(name) == digest == pins[str(Path(name).relative_to(repo))]
    assert receipt["config"] == {
        "arithmetic": "truth_gpu registered FP32; TF32 disabled", "audit_query_count": 4,
        "global_audit_query_count": 4, "k": 15, "max_resident_reference_bytes": 4 * 1024**3,
        "max_staged_reference_bytes": 12 * 1024**3, "query_batch": 128,
        "reference_chunk_rows": 262144, "staging_chunk_rows": 8192,
        "tie_policy": "retain every exact FP32 cutoff tie with fractional boundary mass"}
    arrays = {}
    for role in ("dev_queries", "proj_4m"):
        record = admission["role_bindings"][role]
        for name in ("selectors", "ids"):
            assert binding(record[name]["path"]) == record[name]
            arrays[(role, name)] = np.load(record[name]["path"], mmap_mode="r", allow_pickle=False)
        assert len(arrays[(role, "ids")]) == record["rows"]
    qi = np.asarray(arrays[("dev_queries", "ids")], dtype=np.int64)
    assert len(receipt["panels"]) == 3
    panels = []
    for count, panel in zip((1000000, 2000000, 4000000), receipt["panels"]):
        name = f"proj_4m_prefix_{count}"
        assert panel["panel"] == name and panel["reference_count"] == count
        td = Path(panel["truth_dir"])
        tp = td / "truth.json"
        assert sha(tp) == panel["truth_metadata_sha256"]
        truth = read(tp)
        assert truth == panel["saved_truth"]
        assert truth["schema"] == "benchmark-density-curve-truth-v1"
        assert truth["manifest_file_sha256"] == receipt["manifest_sha256"]
        assert truth["reference_role"] == "proj_4m" and truth["reference_panel"] == name
        assert truth["reference_count"] == truth["reference_prefix_rows"] == count
        assert truth["query_role"] == "dev_queries" and truth["fixed_model_training_rows"] == 2000000
        assert truth["metric"] == "cosine" and truth["k"] == 15
        assert truth["query_order_sha256"] == array_digest(qi)
        assert truth["query_role_ids_sha256"] == manifest["role_id_sha256"]["dev_queries"]
        assert truth["query_role_rows_sha256"] == manifest["role_array_sha256"]["dev_queries"]
        original_ids = arrays[("proj_4m", "ids")][:count]
        original_rows = arrays[("proj_4m", "selectors")][:count]
        prefix = truth["reference_prefix_selection"]
        assert prefix["stable_ids_sha256"] == array_digest(original_ids)
        assert prefix["selector_sha256"] == array_digest(original_rows)
        assert prefix["parent_stable_ids_file_sha256"] == manifest["role_id_sha256"]["proj_4m"]
        assert prefix["parent_selector_file_sha256"] == manifest["role_array_sha256"]["proj_4m"]
        physical = np.argsort(original_rows, kind="stable")
        traversal = truth["reference_physical_traversal"]
        assert traversal["selector_sha256"] == array_digest(np.asarray(original_rows[physical], dtype=np.int64))
        assert traversal["stable_ids_sha256"] == array_digest(np.asarray(original_ids[physical], dtype=np.int64))
        assert truth["test_embeddings_opened"] is False and truth["test_query_vectors_opened"] is False
        assert truth["test_gate"] is None and panel["test_gate"] is None
        cuda = truth["cuda_receipt"]
        assert cuda["tf32"] is False and cuda["deterministic_algorithms"] is True
        assert cuda["query_batch"] == 128 and cuda["reference_chunk_rows"] == 262144
        assert cuda["scalar_audit"]["passed"] == 4
        witness = cuda["global_scalar_witnesses"]
        assert witness == panel["global_scalar_witnesses"]
        assert witness["passed"] is True and witness["exact_id_witnesses"] == 4
        assert witness["max_fractional_weight_l1"] == 0
        assert len(witness["queries"]) == 4
        assert all(q["production_scalar_ids_exact"] and q["fractional_weight_l1"] == 0 for q in witness["queries"])
        for filename, digest in truth["files_sha256"].items():
            assert sha(td / filename) == digest
        loaded = dict(truth)
        for key, filename in (("offsets", "offsets.i64.npy"), ("ids", "ids.i64.npy"), ("weights", "weights.f64.npy")):
            loaded[key] = np.load(td / filename, allow_pickle=False)
        ri = np.asarray(original_ids, dtype=np.int64)
        offsets, ids, weights = _validate_truth(loaded, qi, ri)
        assert np.isin(ids, ri).all() and len(ids) == panel["truth_ids"]
        for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
            assert len(np.unique(ids[lo:hi])) == hi - lo and qi[i] not in ids[lo:hi]
        cutoff = np.load(td / "source-cutoff.f32.npy", allow_pickle=False)
        assert cutoff.shape == (4096,) and np.isfinite(cutoff).all()
        eligible = np.load(td / "eligible-counts.i64.npy", allow_pickle=False)
        assert eligible.shape == (4096,)
        assert np.array_equal(eligible, count - np.isin(qi, ri).astype(np.int64))
        panels.append({"truth_metadata": binding(tp), "panel": name, "references": count,
                       "queries": 4096, "truth_members": len(ids), "global_scalar_witnesses_passed": True,
                       "ordered_prefix_and_physical_traversal_verified": True,
                       "files_sha256": truth["files_sha256"]})
    result = {"schema": "benchmark-density-truth-manager-execution-review-v1", "status": "passed", "failures": [],
              "admission": binding(admission_path), "job_receipt": binding(job_path), "truth_receipt": binding(receipt_path),
              "panels": panels, "unchanged_executed_code": pins, "reviewer": binding(__file__),
              "source_vectors_or_test_values_read": False}
    assert not output.exists()
    write(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    review(args.root, args.output)
