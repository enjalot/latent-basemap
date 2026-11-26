"""Round 5 checks: the write guard refuses every earlier round and read-only root; the K1 list
combination alternates and caps at three; the K1 scorer's six-room reading is V1's."""
import sys

import numpy as np
import pytest

sys.path.insert(0, "/home/enjalot/code/latent-basemap")


def test_r5_guard_refuses_earlier_rounds():
    from experiments.plato_20261126 import r5_common as R
    for p in ("/data2/latent-basemap-research/plato-20261126/x.json", "/data2/latent-basemap-research/plato-20261126-r4/x.json",
              "/data2/latent-basemap-research/plato-20261126-r3/u3/x.json", "/data/embeddings/x.npy", "/data2/monet/x", "/tmp/x", "/dev/shm/x"):
        with pytest.raises(RuntimeError):
            R.assert_writable(p)
    assert str(R.assert_writable(R.R5_ROOT / "r1" / "x.json")).startswith(str(R.R5_ROOT))


def test_alternate_caps_and_dedupes():
    from experiments.plato_20261126.r5_k1 import alternate
    a = np.array([[1, 2, 3], [5, 6, 7]]); b = np.array([[1, 4, 9], [8, 5, -1]])
    out = alternate(a, b)
    assert out.tolist() == [[1, 2, 4], [5, 8, 6]]


def test_score_rank_six_is_v1_reading():
    from experiments.plato_20261126.r5_k1 import score_rank
    six = np.array([[0, 1, 2, 3, 4, 5], [1, 0, 2, 3, 4, 5], [2, 0, 1, 3, 4, 5], [3, 0, 1, 2, 4, 5], [4, 0, 1, 2, 3, 5], [5, 0, 1, 2, 3, 4], [6, 7, 8, 9, 10, 11]])
    rank = np.array([[1, 6, 6], [6, 0, 0]])
    r = score_rank(rank, np.array([0, 0]), six)
    assert r["six"].tolist() == [1.0, 0.0] and r["top3"].tolist() == [0.0, 1.0] and r["top1"].tolist() == [0.0, 0.0]
