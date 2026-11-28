import json

import numpy as np

from experiments.benchmark_20261019.freeze_source_cohorts import _labels_for_rows


def test_block_cohorts_follow_registered_ranges(tmp_path):
    receipt = {
        "blocks": [
            {"block": "en-fineweb", "global_start": 0, "global_stop": 3},
            {"block": "en-pile", "global_start": 3, "global_stop": 7},
        ]
    }
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(json.dumps(receipt))
    spec = {"source": {"kind": "blocks", "receipt_path": str(receipt_path),
                       "total_rows": 7}}
    labels, binding = _labels_for_rows(spec, np.asarray([6, 0, 3, 2]), tmp_path)
    assert labels.tolist() == ["en-pile", "en-fineweb", "en-pile", "en-fineweb"]
    assert binding["ordered_blocks"][1]["rows"] == 4


def test_source_label_adapter_preserves_raw_corpus_values(tmp_path):
    path = tmp_path / "labels.npy"
    np.save(path, np.asarray([0, 1, 2, 0], dtype=np.uint8))
    import hashlib
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = {"source": {"kind": "label_array", "path": str(path),
                       "sha256": digest,
                       "label_values": {"0": "fineweb", "1": "redpajama", "2": "pile"},
                       "evidence_paths": []}}
    labels, _ = _labels_for_rows(spec, np.asarray([2, 0, 1]), tmp_path)
    assert labels.tolist() == ["pile", "fineweb", "redpajama"]


def test_constant_cohort_is_explicitly_single_source(tmp_path):
    evidence = tmp_path / "source.json"
    evidence.write_text("{}")
    labels, binding = _labels_for_rows(
        {"source": {"kind": "constant", "label": "wikipedia-en",
                    "evidence_paths": [str(evidence)]}},
        np.asarray([4, 8]), tmp_path)
    assert labels.tolist() == ["wikipedia-en", "wikipedia-en"]
    assert binding["kind"] == "constant"
