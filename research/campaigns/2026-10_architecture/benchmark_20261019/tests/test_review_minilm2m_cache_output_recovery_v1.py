from __future__ import annotations

import numpy as np
import pytest

from experiments.benchmark_20261019.review_minilm2m_cache_output_recovery_v1 import (
    _finite_or_index,
    _validate_output_location,
    _validate_producer_identity,
    _validate_scheduler_binding,
)


def save(tmp_path, name, values):
    path = tmp_path / name
    np.save(path, values, allow_pickle=False)
    return path


def test_finite_values_accept_and_nonfinite_reject(tmp_path):
    path = save(tmp_path, "scores.npy", np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype="<f4"))
    assert _finite_or_index(path, shape=(2, 2), dtype="<f4")["dtype"] == "<f4"
    bad = save(tmp_path, "bad_scores.npy", np.asarray([[0.1, np.inf]], dtype="<f4"))
    with pytest.raises(ValueError, match="non-finite"):
        _finite_or_index(bad, shape=(1, 2), dtype="<f4")


def test_indices_enforce_header_and_reference_bounds(tmp_path):
    path = save(tmp_path, "idx.npy", np.asarray([[0, 2], [3, 1]], dtype="<i4"))
    _finite_or_index(path, shape=(2, 2), dtype="<i4", upper=4)
    bad = save(tmp_path, "idx_bad.npy", np.asarray([[0, 4]], dtype="<i4"))
    with pytest.raises(ValueError, match="outside"):
        _finite_or_index(bad, shape=(1, 2), dtype="<i4", upper=4)
    wrong_dtype = save(tmp_path, "idx_dtype.npy", np.asarray([[0]], dtype="<i8"))
    with pytest.raises(ValueError, match="header"):
        _finite_or_index(wrong_dtype, shape=(1, 1), dtype="<i4", upper=4)


def test_read_order_must_be_full_permutation(tmp_path):
    good = save(tmp_path, "order.npy", np.asarray([2, 0, 3, 1], dtype="<i8"))
    _finite_or_index(good, shape=(4,), dtype="<i8", upper=4, permutation=True)
    dup = save(tmp_path, "dup.npy", np.asarray([0, 1, 1, 3], dtype="<i8"))
    with pytest.raises(ValueError, match="permutation"):
        _finite_or_index(dup, shape=(4,), dtype="<i8", upper=4, permutation=True)
    short = save(tmp_path, "short.npy", np.asarray([0, 1, 3], dtype="<i8"))
    with pytest.raises(ValueError, match="header"):
        _finite_or_index(short, shape=(4,), dtype="<i8", upper=4, permutation=True)


def test_real_scheduler_admission_alias_and_canonical_spec_binding(tmp_path):
    # The v4 cache admission binds the staged spec path, while the execution
    # receipt binds the canonical jobs/<id>/spec.json copy.
    staged = tmp_path / "specs" / "job.json"
    canonical = tmp_path / "jobs" / "job" / "spec.json"
    staged.parent.mkdir(); canonical.parent.mkdir(parents=True)
    text = '{"id":"job","expected_outputs":["a","b"]}\n'
    staged.write_text(text); canonical.write_text(text)
    import hashlib
    binding = {"path": str(staged), "sha256": hashlib.sha256(staged.read_bytes()).hexdigest()}
    _validate_scheduler_binding(binding, canonical, {"id": "job", "expected_outputs": ["a", "b"]})
    canonical.write_text('{"id":"job","expected_outputs":["a","changed"]}\n')
    with pytest.raises(ValueError, match="not byte-identical"):
        _validate_scheduler_binding(binding, canonical, {"id": "job", "expected_outputs": ["a", "changed"]})


def test_only_configured_parent_wrapper_receipt_is_accepted(tmp_path):
    producer = tmp_path / "producer"
    producer.mkdir()
    search = producer / "search_receipt.json"
    search.write_text("{}")
    actual_wrapper = tmp_path / "wrapper_receipt.json"
    actual_wrapper.write_text("{}")
    misplaced = producer / "wrapper_receipt.json"
    reason = f"exit_code=0, missing_outputs={[str(misplaced)]!r}"
    missing = _validate_output_location([str(search), str(misplaced)], reason,
                                        producer, actual_wrapper, search)
    assert missing == {"path": str(misplaced.resolve()), "sha256": None}
    misplaced.write_text("{}"); actual_wrapper.unlink()
    with pytest.raises(ValueError, match="missing outputs beyond"):
        _validate_output_location([str(search), str(misplaced)], reason,
                                  producer, actual_wrapper, search)


def test_wrapper_receipt_producer_may_add_exact_execution_fields(tmp_path):
    spec_path = tmp_path / "producer.json"
    search_path = tmp_path / "search_receipt.json"
    expected = {"module": "frozen.producer", "path": "/repo/producer.py", "sha256": "a" * 64}
    actual = {**expected, "spec_path": str(spec_path), "spec_sha256": "b" * 64,
              "search_receipt_path": str(search_path), "search_receipt_sha256": "c" * 64}
    _validate_producer_identity(actual, expected, spec_path, "b" * 64, search_path, "c" * 64)
    actual["sha256"] = "d" * 64
    with pytest.raises(ValueError, match="producer sha256"):
        _validate_producer_identity(actual, expected, spec_path, "b" * 64, search_path, "c" * 64)
