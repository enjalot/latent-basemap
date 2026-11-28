import hashlib

import numpy as np
import pytest

from experiments.benchmark_20261019.data import _ComponentAllocator, build_role_indices
from experiments.benchmark_20261019.schema import ROLE_COUNTS, SCHEMA, validate_manifest


SMALL_COUNTS = {
    "train_512k": 2, "train_2m": 4, "train_4m": 6,
    "dev_queries": 2, "test_queries": 2, "ref_heldout": 2,
    "proj_1m": 2, "proj_4m": 4, "proj_8m": 6,
}


def _write_sidecar(path, array):
    np.save(path, array, allow_pickle=False)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def fixture_inputs(tmp_path):
    # Thirty rows arranged into fifteen two-row components, enough for every
    # disjoint role while leaving three components unused.
    row_ids = np.arange(30, dtype=np.uint64) + 50_000
    families = np.repeat(np.arange(15, dtype=np.uint64), 2)
    vectors = np.repeat(np.arange(15, dtype=np.uint64), 2).astype("<u8")
    rows = np.arange(30, dtype=np.int64)
    bindings = []
    for name, array in (("row_ids", row_ids), ("family", families), ("vectors", vectors)):
        bindings.append(_write_sidecar(tmp_path / f"{name}.npy", array))
    return dict(
        dataset_id="synthetic-smoke", output_dir=tmp_path / "roles",
        candidate_rows=rows, row_ids=row_ids,
        family_keys={"family": families}, vector_digests=vectors,
        protected_rows=np.array([18], dtype=np.int64),
        source={
            "embedding_path": "/not/read/embeddings.npy", "shape": [30, 3],
            "dtype": "float32", "metric": "cosine", "preprocessing": "synthetic unit vectors",
            "row_id_path": "/not/read/row_ids.npy", "row_id_dtype": "uint64",
        },
        identity_audit={
            "status": "verified_smoke",
            "family_ids": {"path": "synthetic families"},
            "exact_vector_digests": {"path": "synthetic digests"},
            "protected_exclusions": {"path": "synthetic protected IDs"},
            "receipt_sha256": "d" * 64, "sidecars": bindings,
        },
        seed=7, role_counts=SMALL_COUNTS,
    )


def test_builder_writes_exact_nested_and_component_disjoint_roles(tmp_path):
    args = fixture_inputs(tmp_path)
    manifest = build_role_indices(**args)

    assert manifest["identity_status"] == "verified_smoke"
    assert manifest["role_sizes"] == SMALL_COUNTS
    arrays = {name: np.load(args["output_dir"] / path, allow_pickle=False)
              for name, path in manifest["role_arrays"].items()}
    assert arrays["train_512k"].tolist() == arrays["train_2m"][:2].tolist()
    assert arrays["train_2m"].tolist() == arrays["train_4m"][:4].tolist()
    assert arrays["proj_1m"].tolist() == arrays["proj_4m"][:2].tolist()
    assert arrays["proj_4m"].tolist() == arrays["proj_8m"][:4].tolist()
    assert all(arr.dtype == np.int64 for arr in arrays.values())
    assert set(manifest["role_identity_component_arrays"]) == {"dev_queries", "test_queries"}
    for name, path in manifest["role_identity_component_arrays"].items():
        components = np.load(args["output_dir"] / path, allow_pickle=False)
        assert components.shape == arrays[name].shape

    row_to_component = np.repeat(np.arange(15), 2)
    used = ["train_4m", "dev_queries", "test_queries", "ref_heldout", "proj_8m"]
    component_sets = [set(row_to_component[arr]) for arr in (arrays[name] for name in used)]
    for i, left in enumerate(component_sets):
        assert all(not left.intersection(right) for right in component_sets[i + 1:])


def test_builder_requires_real_sidecar_bindings(tmp_path):
    args = fixture_inputs(tmp_path)
    args["identity_audit"] = {**args["identity_audit"], "status": "pending"}
    with pytest.raises(ValueError, match="independent verified identity audit"):
        build_role_indices(**args)


def test_builder_rechecks_protected_family_overlap(tmp_path):
    args = fixture_inputs(tmp_path)
    args["protected_rows"] = np.array([6], dtype=np.int64)
    manifest = build_role_indices(**args)
    assert manifest["selection_receipt"]["protected_rows_excluded_by_component_closure"] == 2


def test_protected_exclusion_follows_transitive_family_vector_chain(tmp_path):
    args = fixture_inputs(tmp_path)
    families = np.arange(30, dtype=np.uint64)
    vectors = np.arange(30, dtype=np.uint64)
    families[:4] = [100, 100, 101, 101]
    vectors[:4] = 999  # two family pairs connect through one shared vector
    args["family_keys"] = {"family": families}
    args["vector_digests"] = vectors
    args["protected_rows"] = np.array([0], dtype=np.int64)
    args["identity_audit"]["sidecars"] = [
        _write_sidecar(tmp_path / "family-chain.npy", families),
        _write_sidecar(tmp_path / "vector-chain.npy", vectors),
    ]
    manifest = build_role_indices(**args)
    assert manifest["selection_receipt"]["protected_rows_excluded_by_component_closure"] == 4
    chosen = np.concatenate([
        np.load(args["output_dir"] / path, allow_pickle=False)
        for path in manifest["role_arrays"].values()
    ])
    assert not np.isin(chosen, [0, 1, 2, 3]).any()


def test_protected_closure_includes_non_candidate_bridge(tmp_path):
    args = fixture_inputs(tmp_path)
    families = np.repeat(np.arange(15, dtype=np.uint64), 2)
    vectors = np.repeat(np.arange(15, dtype=np.uint64), 2)
    # Candidate row 0 joins protected row 2 only through non-candidate row 1:
    # row0 --family-- row1 --exact-vector-- row2.
    families[0] = families[1] = 999
    vectors[1] = vectors[2] = 888
    rows = np.delete(np.arange(30, dtype=np.int64), 1)
    args["candidate_rows"] = rows
    args["family_keys"] = {"family": families}
    args["vector_digests"] = vectors
    args["protected_rows"] = np.array([2], dtype=np.int64)
    args["identity_audit"]["sidecars"] = [
        _write_sidecar(tmp_path / "family-bridge.npy", families),
        _write_sidecar(tmp_path / "vector-bridge.npy", vectors),
    ]
    manifest = build_role_indices(**args)
    assert manifest["selection_receipt"]["protected_rows_excluded_by_component_closure"] >= 3
    selected = np.concatenate([
        np.load(args["output_dir"] / path, allow_pickle=False)
        for path in manifest["role_arrays"].values()
    ])
    assert not np.isin(selected, [0, 2, 3]).any()


def test_external_protected_family_key_closes_through_current_vector_edges(tmp_path):
    args = fixture_inputs(tmp_path)
    families = np.arange(30, dtype=np.uint64)
    vectors = np.arange(30, dtype=np.uint64)
    # The external heldout family key touches row 0. Its component then
    # reaches row 1 by family identity and row 2 by an exact-vector edge.
    families[:2] = [100, 100]
    vectors[1] = vectors[2] = 999
    external = np.array([100], dtype=np.uint64)
    args["family_keys"] = {"family": families}
    args["vector_digests"] = vectors
    args["protected_rows"] = np.empty(0, dtype=np.int64)
    args["protected_family_keys"] = {"family": external}
    args["identity_audit"]["sidecars"] = [
        _write_sidecar(tmp_path / "external-family-current.npy", families),
        _write_sidecar(tmp_path / "external-family-key.npy", external),
        _write_sidecar(tmp_path / "external-family-vector.npy", vectors),
    ]
    manifest = build_role_indices(**args)
    assert manifest["selection_receipt"]["external_protected_identity_matches"]["family:family"] == 2
    selected = np.concatenate([
        np.load(args["output_dir"] / path, allow_pickle=False)
        for path in manifest["role_arrays"].values()
    ])
    assert not np.isin(selected, [0, 1, 2]).any()


def test_external_protected_key_seeds_components_outside_candidate_rows(tmp_path):
    args = fixture_inputs(tmp_path)
    families = np.arange(30, dtype=np.uint64)
    vectors = np.arange(30, dtype=np.uint64)
    # The external key touches only non-candidate row 0. Its component reaches
    # candidate row 2 through row 1, which is also outside the candidate draw.
    families[0] = families[1] = 700
    vectors[1] = vectors[2] = 701
    args["candidate_rows"] = np.delete(np.arange(30, dtype=np.int64), [0, 1])
    args["family_keys"] = {"family": families}
    args["vector_digests"] = vectors
    args["protected_rows"] = np.empty(0, dtype=np.int64)
    external = np.array([700], dtype=np.uint64)
    args["protected_family_keys"] = {"family": external}
    args["identity_audit"]["sidecars"] = [
        _write_sidecar(tmp_path / "external-bridge-family.npy", families),
        _write_sidecar(tmp_path / "external-bridge-vector.npy", vectors),
        _write_sidecar(tmp_path / "external-bridge-key.npy", external),
    ]
    manifest = build_role_indices(**args)
    assert manifest["selection_receipt"]["external_protected_identity_matches"][
        "family:family"] == 0
    assert manifest["selection_receipt"]["external_protected_identity_matches"][
        "family:family:source_rows"] == 2
    assert manifest["selection_receipt"]["external_protected_component_count"] == 1
    selected = np.concatenate([
        np.load(args["output_dir"] / path, allow_pickle=False)
        for path in manifest["role_arrays"].values()
    ])
    assert not np.isin(selected, [0, 1, 2]).any()


def test_source_balanced_allocator_hits_exact_quota_at_every_boundary(tmp_path):
    args = fixture_inputs(tmp_path)
    # Thirty singleton components, split evenly across three source registers.
    families = np.arange(30, dtype=np.uint64)
    vectors = np.arange(30, dtype=np.uint64)
    args["family_keys"] = {"family": families}
    args["vector_digests"] = vectors
    args["protected_rows"] = np.empty(0, dtype=np.int64)
    args["source_labels"] = np.repeat(np.arange(3, dtype=np.uint8), 10)
    args["source_label_names"] = {0: "fineweb", 1: "redpajama", 2: "pile"}
    label_binding = _write_sidecar(tmp_path / "balanced-source-labels.npy", args["source_labels"])
    args["source_label_identity"] = label_binding
    args["identity_audit"]["sidecars"] = [
        _write_sidecar(tmp_path / "balanced-family.npy", families),
        _write_sidecar(tmp_path / "balanced-vector.npy", vectors),
        label_binding,
    ]
    manifest = build_role_indices(**args)
    sampling = manifest["selection_receipt"]["source_balanced_sampling"]
    for role, source_counts in sampling["role_rows_by_source"].items():
        expected = sampling["boundary_quotas"][role]
        assert source_counts == expected
        assert max(expected.values()) - min(expected.values()) <= 1
    assert manifest["selection_receipt"]["source_balanced_sampling"][
        "role_rows_by_source"]["train_4m"] == {"fineweb": 2, "redpajama": 2, "pile": 2}
    assert "not iid" in sampling["policy"]


def test_equal_source_quotas_survive_cross_source_unequal_components(tmp_path):
    args = fixture_inputs(tmp_path)
    families = np.arange(30, dtype=np.uint64)
    vectors = np.arange(30, dtype=np.uint64)
    # Components cross source strata and have different cardinalities.
    families[[0, 1, 10]] = 900
    vectors[[0, 1, 10]] = 900
    families[[20, 21]] = 901
    vectors[[20, 21]] = 901
    args["family_keys"] = {"family": families}
    args["vector_digests"] = vectors
    args["protected_rows"] = np.empty(0, dtype=np.int64)
    args["source_labels"] = np.repeat(np.arange(3, dtype=np.uint8), 10)
    args["source_label_names"] = {0: "fineweb", 1: "redpajama", 2: "pile"}
    label_binding = _write_sidecar(tmp_path / "cross-source-labels.npy", args["source_labels"])
    args["source_label_identity"] = label_binding
    args["identity_audit"]["sidecars"] = [
        _write_sidecar(tmp_path / "cross-family.npy", families),
        _write_sidecar(tmp_path / "cross-vector.npy", vectors), label_binding,
    ]
    manifest = build_role_indices(**args)
    sampling = manifest["selection_receipt"]["source_balanced_sampling"]
    for role, counts in sampling["role_rows_by_source"].items():
        assert counts == sampling["boundary_quotas"][role]
    roles = {name: np.load(args["output_dir"] / path, allow_pickle=False)
             for name, path in manifest["role_arrays"].items()}
    owner_roles = ["train_4m", "dev_queries", "test_queries", "ref_heldout", "proj_8m"]
    component_sets = [set(np.unique(families[roles[name]])) for name in owner_roles]
    for i, left in enumerate(component_sets):
        assert all(not left.intersection(right) for right in component_sets[i + 1:])


def test_stratified_allocator_weaves_early_prefix_and_never_repeats_rows():
    rows = np.arange(90, dtype=np.int64)
    source_labels = np.repeat(np.arange(3, dtype=np.uint8), 30)
    components = rows.copy()  # singleton components
    allocator = _ComponentAllocator(
        rows, components, seed=31, source_labels=source_labels,
        role_counts={"dev_queries": 12, "test_queries": 12},
    )
    dev = allocator.take(12, "dev_queries")
    test = allocator.take(12, "test_queries")
    assert source_labels[dev[:9]].tolist() == [0, 1, 2] * 3
    assert source_labels[dev].tolist().count(0) == 4
    assert source_labels[dev].tolist().count(1) == 4
    assert source_labels[dev].tolist().count(2) == 4
    assert source_labels[test[:9]].tolist() == [0, 1, 2] * 3
    assert not set(dev).intersection(test)
    assert len(np.unique(np.concatenate((dev, test)))) == 24


def test_identity_closure_joins_transitive_family_and_vector_duplicates():
    from experiments.benchmark_20261019.data import identity_components

    ids = np.arange(4, dtype=np.uint64)
    family = np.array([10, 11, 11, 13], dtype=np.uint64)
    vectors = np.array([20, 21, 22, 22], dtype=np.uint64)
    components = identity_components(ids, {"family": family}, vectors)
    assert components[1] == components[2]
    assert components[2] == components[3]
    assert components[0] != components[1]


def test_schema_accepts_verified_sharded_source_binding():
    vector_identity = {
        "vector_manifest_path": "/data/vector-sources.json",
        "vector_manifest_sha256": "a" * 64,
        "vector_receipt_path": "/data/vector-receipt.json",
        "vector_receipt_sha256": "b" * 64,
    }
    manifest = {
        "schema": SCHEMA,
        "dataset_id": "sharded-text",
        "manifest_id": "c" * 64,
        "identity_status": "verified",
        "source": {
            "shape": [50_000_000, 384], "dtype": "<f2", "metric": "cosine",
            "preprocessing": "test", "row_id_path": "/data/rows.npy",
            "row_id_dtype": "uint64", **vector_identity,
        },
        "source_vector_identity": vector_identity,
        "identity_audit": {
            "status": "verified", "family_ids": "family.npy",
            "exact_vector_digests": "vectors.npy", "protected_exclusions": "protected.npy",
            "receipt_sha256": "d" * 64,
        },
        "role_sizes": ROLE_COUNTS,
        "role_arrays": {name: f"{name}.npy" for name in ROLE_COUNTS},
        "role_id_arrays": {name: f"{name}.ids.npy" for name in ROLE_COUNTS},
    }
    validate_manifest(manifest, require_verified=True)


def test_schema_accepts_only_the_exact_registered_partial_wiki_roles():
    vector_identity = {
        "vector_manifest_path": "/data/vector-sources.json",
        "vector_manifest_sha256": "a" * 64,
        "vector_receipt_path": "/data/vector-receipt.json",
        "vector_receipt_sha256": "b" * 64,
    }
    present = set(ROLE_COUNTS) - {"proj_8m"}
    manifest = {
        "schema": "latent-basemap-benchmark-partial-roles-v1",
        "dataset_id": "minilm-wikipedia-en",
        "manifest_id": "c" * 64,
        "identity_status": "verified",
        "partial_status": "verified_partial_exact_roles",
        "missing_roles": ["proj_8m"],
        "available_benchmark_training_sizes": [524_288, 2_000_000],
        "unavailable_training_sizes": [4_000_000],
        "available_training_role_sizes": [524_288, 2_000_000, 4_000_000],
        "source": {
            "shape": [50_000_000, 384], "dtype": "<f2", "metric": "cosine",
            "preprocessing": "test", "row_id_path": "/data/rows.npy",
            "row_id_dtype": "uint64", **vector_identity,
        },
        "source_vector_identity": vector_identity,
        "identity_audit": {
            "status": "verified", "family_ids": "family.npy",
            "exact_vector_digests": "vectors.npy", "protected_exclusions": "protected.npy",
            "receipt_sha256": "d" * 64,
        },
        "role_sizes": {name: ROLE_COUNTS[name] for name in present},
        "role_arrays": {name: f"{name}.npy" for name in present},
        "role_id_arrays": {name: f"{name}.ids.npy" for name in present},
    }
    validate_manifest(manifest, require_verified=True)

    bad = {**manifest, "role_sizes": {**manifest["role_sizes"], "proj_1m": 1_000_000}}
    with pytest.raises(ValueError, match="exact registered counts"):
        validate_manifest(bad, require_verified=True)
    bad = {**manifest, "missing_roles": ["proj_4m"]}
    with pytest.raises(ValueError, match="registered exact Wiki partial contract"):
        validate_manifest(bad, require_verified=True)
    bad = {**manifest, "dataset_id": "other-dataset"}
    with pytest.raises(ValueError, match="registered exact Wiki partial contract"):
        validate_manifest(bad, require_verified=True)


def test_sharded_source_manifest_identity_must_match_source_fields():
    vector_identity = {
        "vector_manifest_path": "/data/vector-sources.json",
        "vector_manifest_sha256": "a" * 64,
        "vector_receipt_path": "/data/vector-receipt.json",
        "vector_receipt_sha256": "b" * 64,
    }
    manifest = {
        "schema": SCHEMA,
        "dataset_id": "sharded-text",
        "manifest_id": "c" * 64,
        "identity_status": "verified",
        "source": {
            "shape": [50_000_000, 384], "dtype": "<f2", "metric": "cosine",
            "preprocessing": "test", "row_id_path": "/data/rows.npy",
            "row_id_dtype": "uint64", **vector_identity,
        },
        "source_vector_identity": {**vector_identity, "vector_manifest_sha256": "e" * 64},
        "identity_audit": {
            "status": "verified", "family_ids": "family.npy",
            "exact_vector_digests": "vectors.npy", "protected_exclusions": "protected.npy",
            "receipt_sha256": "d" * 64,
        },
        "role_sizes": ROLE_COUNTS,
        "role_arrays": {name: f"{name}.npy" for name in ROLE_COUNTS},
        "role_id_arrays": {name: f"{name}.ids.npy" for name in ROLE_COUNTS},
    }
    with pytest.raises(ValueError, match="source/source_vector_identity mismatch"):
        validate_manifest(manifest, require_verified=True)
