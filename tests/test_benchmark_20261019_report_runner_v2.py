import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019.run_method_comparison_report_v2 import (
    _array_hashes_for_summary, canonicalize_report_cohort_labels,
    query_ids_content_sha256,
)
from experiments.benchmark_20261019.truth import array_sha256


def test_metadata_binding_checks_header_without_claiming_array_rehash(tmp_path):
    path = tmp_path / "scores.npy"
    np.save(path, np.asarray([1.0, 2.0], dtype=np.float32))
    summary_path = tmp_path / "summary.json"
    summary = {"arrays": {"recall": path.name}}
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    panel = {"score_array_files": {"recall": {"path": str(path), "sha256": sha}}}
    # The actual file hash is verified in report execution, after preflight.
    path.write_bytes(path.read_bytes()[:-1] + b"\x00")
    records = _array_hashes_for_summary(summary_path, summary, panel, None, verify_bytes=False)
    assert records["recall"]["sha256"] == sha
    with pytest.raises(ValueError, match="SHA changed"):
        _array_hashes_for_summary(summary_path, summary, panel, None, verify_bytes=True)


def test_bundle_array_path_mismatch_rejected(tmp_path):
    actual = tmp_path / "actual.npy"
    np.save(actual, np.asarray([1], dtype=np.int64))
    wrong = tmp_path / "wrong.npy"
    np.save(wrong, np.asarray([1], dtype=np.int64))
    summary = {"arrays": {"recall": actual.name}}
    panel = {"score_array_files": {"recall": {"path": str(wrong),
                                                "sha256": hashlib.sha256(actual.read_bytes()).hexdigest()}}}
    with pytest.raises(ValueError, match="array path differs"):
        _array_hashes_for_summary(tmp_path / "summary.json", summary, panel, None,
                                  verify_bytes=False)


def test_registered_missing_label_maps_to_frozen_unknown_token():
    values = np.asarray(["source-a", "__missing__"], dtype="<U32")
    labels = canonicalize_report_cohort_labels(values)
    assert labels.tolist() == ["source-a", "__unknown__"]
    assert values.tolist() == ["source-a", "__missing__"]


def test_uint32_manifest_ids_use_frozen_int64_metrics_hash():
    ids = np.asarray([11, 2**31 + 7, 42], dtype=np.uint32)
    assert query_ids_content_sha256(ids) == array_sha256(ids.astype(np.int64))
    assert query_ids_content_sha256(ids) != array_sha256(ids)
