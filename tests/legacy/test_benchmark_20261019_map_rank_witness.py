import json

import numpy as np
import pytest

from experiments.benchmark_20261019.exact_map_rank_witness import scalar_witness


def test_scalar_witness_rejects_independently_malformed_csr_arrays(tmp_path):
    qmap, rmap = tmp_path / "q.npy", tmp_path / "r.npy"
    qids, rids = tmp_path / "qi.npy", tmp_path / "ri.npy"
    np.save(qmap, np.zeros((2, 2), dtype=np.float32))
    np.save(rmap, np.zeros((3, 2), dtype=np.float32))
    np.save(qids, np.array([10, 11], dtype=np.int64))
    np.save(rids, np.array([20, 21, 22], dtype=np.int64))
    score_dir = tmp_path / "score"
    truth_dir = tmp_path / "truth"
    score_dir.mkdir()
    truth_dir.mkdir()
    np.save(score_dir / "strict.npy", np.array([0], dtype=np.int64))
    np.save(score_dir / "ties.npy", np.array([1], dtype=np.int64))
    np.save(truth_dir / "offsets.i64.npy", np.array([0, 1], dtype=np.int64))  # wrong CSR length
    np.save(truth_dir / "ids.i64.npy", np.array([20], dtype=np.int64))
    summary = score_dir / "summary.json"
    summary.write_text(json.dumps({"arrays": {"rank_strictly_closer": "strict.npy",
                                               "rank_tie_count": "ties.npy"},
                                  "budgets": [], "comparison_identity": {}}))
    with pytest.raises(ValueError, match="malformed truth CSR"):
        scalar_witness(summary, qmap, rmap, qids, rids, truth_dir, tmp_path / "out.json")
