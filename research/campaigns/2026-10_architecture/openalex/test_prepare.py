import importlib.util
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

spec = importlib.util.spec_from_file_location("openalex_prepare", Path(__file__).with_name("prepare.py"))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def test_partition_accepts_file_order_different_from_source_rows():
    p.check_partition([(10, 19), (0, 9), (20, 21)], 22)


@pytest.mark.parametrize("intervals,n", [([(0, 3), (3, 5)], 6), ([(0, 2), (4, 5)], 6), ([(0, 3)], 5)])
def test_partition_rejects_missing_or_duplicate_rows(intervals, n):
    with pytest.raises(ValueError):
        p.check_partition(intervals, n)


def table(rows=(4, 5), x=(0.2, 0.7), ids=("W12345678900", "W56789")):
    return pa.table({"row": rows, "atlas_x": pa.array(x, type=pa.float32()),
                     "atlas_y": pa.array([0.3, 0.6], type=pa.float32()), "openalex_id": ids})


def test_identity_preserves_float_bits_and_large_work_ids():
    t = table()
    rows, xy, ids = p.validate_rows(t, {"rows": 2, "row_min": 4, "row_max": 5})
    assert rows.tolist() == [4, 5]
    assert xy[:, 0].tobytes() == t["atlas_x"].to_numpy().tobytes()
    assert ids.tolist() == [12345678900, 56789]


@pytest.mark.parametrize("t", [table(rows=(5, 4)), table(rows=(4, 4)), table(x=(np.nan, .2)), table(ids=("W123", "bad"))])
def test_invalid_identity_or_coordinates_refused(t):
    with pytest.raises(ValueError):
        p.validate_rows(t, {"rows": 2, "row_min": 4, "row_max": 5})


class Response:
    status_code = 200
    headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, _):
        raise AssertionError("Must refuse whole-file fallback BEFORE reading body")


def test_range_server_cannot_silently_download_embeddings():
    class Session:
        def get(self, *args, **kwargs):
            return Response()
    with pytest.raises(RuntimeError, match="exact byte range"):
        p.get_range(Session(), "https://example.invalid/shard", 10, 20, 200)


def test_disk_floor(monkeypatch, tmp_path):
    class Usage:
        free = 155 * p.GIB
    monkeypatch.setattr(p.shutil, "disk_usage", lambda _: Usage())
    assert p.disk_guard(tmp_path, additional=4 * p.GIB) == Usage.free
    with pytest.raises(RuntimeError, match="Disk floor"):
        p.disk_guard(tmp_path, additional=6 * p.GIB)


def test_selection_is_nested_disjoint_and_excludes_retractions():
    flags = np.ones(1000, dtype="u1")
    flags[::5] = 0  # not in the deduplicated publication index
    flags[1::7] = 3  # in the index but known retracted
    flags[2::11] = 5  # in the index; retraction status unknown, retained
    small = p.choose_rows(flags, 100, 40, 20, seed=42)
    big = p.choose_rows(flags, 200, 40, 20, seed=42)
    assert np.array_equal(small["train"], big["train"][:100])
    assert np.array_equal(small["reference"], big["reference"])
    assert np.array_equal(small["query"], big["query"])
    selected = np.concatenate(list(big.values()))
    assert len(np.unique(selected)) == len(selected)
    assert np.all((flags[selected] & 3) == 1)
    assert np.any(flags[selected] == 5)


def test_selection_insufficient_population_refuses():
    with pytest.raises(ValueError, match="Not enough"):
        p.choose_rows(np.ones(10, dtype="u1"), 8, 2, 1)
