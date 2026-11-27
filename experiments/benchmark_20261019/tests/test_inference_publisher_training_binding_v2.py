import numpy as np
import pytest

from experiments.benchmark_20261019.publish_first_test_gate import sha
from experiments.benchmark_20261019.publish_inference_gate_v2 import validate_public_training_coordinates
from experiments.benchmark_20261019.run import _array_digest


def make_spec(tmp_path):
    train = np.arange(24, dtype=np.float32).reshape(12, 2)
    path = tmp_path / "train.npy"
    np.save(path, train)
    return {"train_coordinates_path": str(path), "train_coordinates_sha256": sha(path),
            "train_coordinate_content_sha256": _array_digest(train), "dimension": 2}


def test_exact_saved_training_binding_passes_without_test_inputs(tmp_path):
    validate_public_training_coordinates(make_spec(tmp_path), {"training_size": 12})


@pytest.mark.parametrize("bad", [None, "0" * 64])
def test_missing_or_wrong_content_digest_rejected(tmp_path, bad):
    spec = make_spec(tmp_path)
    if bad is None:
        del spec["train_coordinate_content_sha256"]
    else:
        spec["train_coordinate_content_sha256"] = bad
    with pytest.raises(AssertionError, match="content digest mismatch"):
        validate_public_training_coordinates(spec, {"training_size": 12})


def test_wrong_registered_dimension_rejected(tmp_path):
    spec = make_spec(tmp_path)
    spec["dimension"] = 3
    with pytest.raises(AssertionError):
        validate_public_training_coordinates(spec, {"training_size": 12})
