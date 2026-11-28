import json
import sys
from pathlib import Path

import numpy as np

from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.score_job_specs import (
    fitted_score_spec,
    prepare_reference_panel,
    set_source_selectors,
    validate_source_selectors,
)


def test_fitted_spec_builder_emits_one_canonical_prefix_and_reference_role_list():
    base = {"id": "base", "argv": ["python", "-m", "metrics",
            "--query-source-role", "dev_queries", "--reference-source-role", "ref_heldout",
            "--source-metric", "cosine"]}
    spec = fitted_score_spec(base, panel="3x-train-512k", job_id="fitted-union",
                             output_path="/tmp/out/summary.json")
    argv = spec["argv"]
    validate_source_selectors(argv, panel="3x-train-512k",
                              query_role="fitted_train_prefix4096", query_prefix_rows=4096)
    assert argv.count("--query-source-role") == 1
    assert argv[argv.index("--query-source-role") + 1] == "train_512k"
    assert argv.count("--query-source-prefix-rows") == 1
    assert argv.count("--reference-source-role") == 2
    assert argv[argv.index("--reference-source-role") + 1::2][:2] == ["train_512k", "proj_1m"]
    assert spec["expected_outputs"] == ["/tmp/out/summary.json"]


def test_selector_validator_rejects_duplicate_or_misordered_panel_roles():
    argv = ["python", "-m", "metrics", "--query-source-role", "train_512k",
            "--query-source-prefix-rows", "4096", "--reference-source-role", "proj_1m",
            "--reference-source-role", "train_512k", "--source-metric", "cosine"]
    try:
        validate_source_selectors(argv, panel="3x-train-512k",
                                  query_role="fitted_train_prefix4096", query_prefix_rows=4096)
    except ValueError as exc:
        assert "reference source roles/order" in str(exc)
    else:
        raise AssertionError("reordered union roles must be rejected")


def test_reference_panel_builder_binds_exact_registered_union_order(tmp_path):
    roles = {}
    ids = {}
    coords = {}
    role_sizes = {}
    for role, base, count in (("train_512k", 10, 2), ("proj_1m", 20, 3)):
        role_sizes[role] = count
        roles[role] = tmp_path / f"{role}.rows.npy"
        ids[role] = tmp_path / f"{role}.ids.npy"
        coords[role] = tmp_path / f"{role}.coords.npy"
        np.save(roles[role], np.arange(base, base + count, dtype=np.int64))
        np.save(ids[role], np.arange(base, base + count, dtype=np.int64))
        np.save(coords[role], np.full((count, 2), base, dtype=np.float32))
    manifest = {"manifest_id": "mini", "role_sizes": role_sizes,
                "role_arrays": {k: str(v) for k, v in roles.items()},
                "role_id_arrays": {k: str(v) for k, v in ids.items()}}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    receipt = prepare_reference_panel(
        manifest_path, {"train_512k": coords["train_512k"], "proj_1m": coords["proj_1m"]},
        panel="3x-train-512k", output_dir=tmp_path / "panel")
    panel_coords = np.load(receipt["outputs"]["coordinates"]["path"])
    panel_ids = np.load(receipt["outputs"]["ids"]["path"])
    np.testing.assert_array_equal(panel_coords[:, 0], [10, 10, 20, 20, 20])
    np.testing.assert_array_equal(panel_ids, [10, 11, 20, 21, 22])


def test_fitted_builder_argv_runs_actual_cli_with_prefix_id_checks_and_thread_parity(
        tmp_path, monkeypatch):
    """A generated fitted spec reaches the real CLI and source-role ID checks."""
    from experiments.benchmark_20261019 import source_store, truth_roles
    from experiments.benchmark_20261019.truth import build_truth, save_truth
    from threadpoolctl import threadpool_limits

    store_data = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]], dtype=np.float32)
    role_rows_path, role_ids_path = tmp_path / "train.rows.npy", tmp_path / "train.ids.npy"
    qids_path, rids_path = tmp_path / "qids.npy", tmp_path / "rids.npy"
    qmap_path, rmap_path = tmp_path / "qmap.npy", tmp_path / "rmap.npy"
    np.save(role_rows_path, np.arange(4, dtype=np.int64))
    np.save(role_ids_path, np.array([10, 11, 12, 13], dtype=np.int64))
    np.save(qids_path, np.array([10, 11], dtype=np.int64))
    np.save(rids_path, np.array([10, 11, 12, 13], dtype=np.int64))
    np.save(qmap_path, np.array([[0., 0.], [1., 0.]], dtype=np.float32))
    np.save(rmap_path, np.array([[0., 0.], [1., 0.], [0., 1.], [2., 0.]], dtype=np.float32))

    def sha(path):
        import hashlib
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            for block in iter(lambda: f.read(1 << 16), b""):
                h.update(block)
        return h.hexdigest()

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "dataset_id": "synthetic", "manifest_id": "synthetic-prefix-v1",
        "source": {"shape": [4, 2], "dtype": "float32", "metric": "cosine"},
        "role_arrays": {"train_512k": str(role_rows_path)},
        "role_array_sha256": {"train_512k": sha(role_rows_path)},
        "role_id_arrays": {"train_512k": str(role_ids_path)},
        "role_id_sha256": {"train_512k": sha(role_ids_path)},
    }))
    role = (np.arange(4, dtype=np.int64), np.array([10, 11, 12, 13], dtype=np.int64),
            role_rows_path, role_ids_path)
    monkeypatch.setattr(truth_roles, "validate_manifest", lambda *a, **k: None)
    monkeypatch.setattr(truth_roles, "_role_arrays", lambda *a, **k: role)

    class Store:
        shape = store_data.shape
        dtype = store_data.dtype
        identity = {"backend": "synthetic-prefix-fixture"}

        def read_rows(self, rows, dtype=None):
            values = store_data[np.asarray(rows, dtype=np.int64)]
            return values.astype(dtype or self.dtype, copy=True)

        def release(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(source_store, "open_verified_store", lambda _source: Store())
    truth_dir = tmp_path / "truth"
    truth = build_truth(store_data[:2], store_data, np.array([10, 11]),
                        np.array([10, 11, 12, 13]), "cosine", k=3)
    save_truth(truth, truth_dir)

    base_argv = [
        sys.executable, "-m", "experiments.benchmark_20261019.metrics",
        "--query-map", str(qmap_path), "--reference-map", str(rmap_path),
        "--query-ids", str(qids_path), "--reference-ids", str(rids_path),
        "--truth-dir", str(truth_dir), "--out", str(tmp_path / "score1"),
        "--query-identity", "synthetic-prefix-query", "--reference-identity", "synthetic-train",
        "--code-id", "synthetic-builder", "--role-manifest", str(manifest_path),
        "--map-device", "tree", "--source-metric", "cosine",
        "--config", json.dumps({"dataset_id": "synthetic", "identity_status": "verified",
                                "query_role": "fitted_train_prefix4096", "training_rows": 512000,
                                "reference_panel": "ref-train-512k", "method": "N2",
                                "role_manifest_id": "synthetic-prefix-v1"}),
    ]
    built = set_source_selectors(base_argv, panel="ref-train-512k",
                                 query_role="fitted_train_prefix4096", query_prefix_rows=4096)
    # This tiny role is shorter than production's 512K, so the actual scorer's
    # fixed 4096 selector correctly rejects it. Exercise the same CLI validation
    # with a realistic role length while keeping source values synthetic.
    # Expand repeated rows/IDs to 4096 so the registered prefix is exact.
    rows4096 = np.arange(4096, dtype=np.int64)
    ids4096 = np.arange(10000, 14096, dtype=np.int64)
    np.save(role_rows_path, rows4096)
    np.save(role_ids_path, ids4096)
    np.save(qids_path, ids4096[:4096])
    np.save(rids_path, ids4096)
    # Use 4096 repeated map/source records; exact map and source checks remain
    # real, and the saved truth uses these exact ordered IDs.
    tiled = np.resize(store_data, (4096, 2))
    truth = build_truth(tiled, tiled, ids4096, ids4096, "cosine", k=15)
    save_truth(truth, truth_dir)
    np.save(qmap_path, np.resize(np.array([[0., 0.], [1., 0.]], dtype=np.float32), (4096, 2)))
    np.save(rmap_path, np.resize(np.array([[0., 0.], [1., 0.], [0., 1.], [2., 0.]], dtype=np.float32), (4096, 2)))
    class LargeStore(Store):
        shape = (4096, 2)
        def read_rows(self, rows, dtype=None):
            values = np.resize(store_data, (4096, 2))[np.asarray(rows, dtype=np.int64)]
            return values.astype(dtype or self.dtype, copy=True)
    monkeypatch.setattr(source_store, "open_verified_store", lambda _source: LargeStore())
    # The synthetic manifest's registered rows are 4096, and source storage is
    # exposed by the bounded array-like stub above.
    manifest = json.loads(manifest_path.read_text())
    manifest["source"]["shape"] = [4096, 2]
    manifest_path.write_text(json.dumps(manifest))
    role = (rows4096, ids4096, role_rows_path, role_ids_path)

    outputs = []
    for nthreads, outname in ((1, "score1"), (4, "score4")):
        args = list(built)
        args[args.index("--out") + 1] = str(tmp_path / outname)
        args[args.index("--query-ids") + 1] = str(qids_path)
        args[args.index("--reference-ids") + 1] = str(rids_path)
        # Scheduler executes the first three argv elements as ``python -m``;
        # the in-process CLI receives only its script name and option tail.
        monkeypatch.setattr(sys, "argv", ["metrics"] + args[3:])
        with threadpool_limits(limits=nthreads):
            metrics._cli()
        outputs.append(tmp_path / outname)
    for name in ("rank_min_one_based.npy", "rank_max_one_based.npy",
                 "rank_tie_count.npy", "map_top15_reference_ids.npy",
                 "conditional_recall.npy", "coverage.npy"):
        np.testing.assert_array_equal(np.load(outputs[0] / name), np.load(outputs[1] / name))
