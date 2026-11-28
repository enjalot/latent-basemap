import importlib.util
from pathlib import Path

import numpy as np
import pytest


REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "gather_role", REPO / "experiments/benchmark_20261019/gather_role.py")
gather = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gather)


def test_shared_gather_preserves_fp32_source_precision():
    original = np.array([[0.25, -0.5], [1.125, 2.25]], dtype="<f4")
    output_dtype = gather.resolve_output_dtype(original.dtype, None)
    gathered = original.astype(output_dtype)
    assert output_dtype == np.dtype("<f4")
    assert original.dtype == np.dtype("<f4")
    assert np.array_equal(original, gathered)
    assert gathered.dtype == np.dtype("<f4")


def test_gather_dtype_only_allows_registered_downcast():
    assert gather.resolve_output_dtype(np.dtype("<f2"), None) == np.dtype("<f2")
    assert gather.resolve_output_dtype(np.dtype("<f4"), None) == np.dtype("<f4")
    with pytest.raises(ValueError, match="preserve source dtype"):
        gather.resolve_output_dtype(np.dtype("<f4"), "<f2")
    with pytest.raises(ValueError, match="preserve source dtype"):
        gather.resolve_output_dtype(np.dtype("<f2"), "<f4")

