import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.benchmark_20261019.extract_text_families import extract as extract_families
from experiments.benchmark_20261019.extract_jina_multilingual_families import (
    emitted_chunk_counts,
    infer_chunk_document_groups,
)
from experiments.benchmark_20261019.extract_jina_text_hashes import hash_text_values
from experiments.benchmark_20261019.extract_minilm_mix_families import extract as extract_minilm_families
from experiments.benchmark_20261019.hash_dino_pca import run as hash_dino_pca
from experiments.benchmark_20261019.hash_vector_store import extract_many
from experiments.benchmark_20261019.validate_vector_store import validate


def test_value_validity_records_exact_global_bad_rows(tmp_path):
    source = tmp_path / "vectors.npy"
    x = np.ones((7, 3), np.float32)
    x[2] = 0
    x[5, 1] = np.nan
    np.save(source, x)
    manifest = tmp_path / "vector-sources.json"
    manifest.write_text(json.dumps({"dataset_id": "fixture", "sources": [str(source)],
                                    "expected_rows": 7, "dimension": 3, "dtype": "<f4"}))
    extract_many([{"path": str(source), "format": "npy"}], tmp_path / "vectors.v16.npy",
                 expected_dtype="<f4", expected_dim=3, source_manifest=manifest)
    receipt = validate(manifest, tmp_path / "vector-digest-receipt.json",
                       tmp_path / "invalid.u64.bin", tmp_path / "validity.json")
    assert receipt["valid_rows"] == 5
    assert np.fromfile(tmp_path / "invalid.u64.bin", dtype="<u8").tolist() == [2, 5]


def test_family_extractor_binds_row_aligned_parquet_shards(tmp_path):
    vectors_dir, parquet_dir = tmp_path / "vectors", tmp_path / "parquet"
    vectors_dir.mkdir(); parquet_dir.mkdir()
    shards = []
    for name, ids in [("part-0", ["a", "b"]), ("part-1", ["a", "c", "d"])]:
        vector_path = vectors_dir / f"{name}.npy"
        np.save(vector_path, np.ones((len(ids), 4), dtype=np.float16))
        pq.write_table(pa.table({"id": ids}), parquet_dir / f"{name}.parquet")
        shards.append({"path": str(vector_path), "format": "npy"})
    manifest = tmp_path / "vector-sources.json"
    manifest.write_text(json.dumps({"dataset_id": "fixture", "sources": [s["path"] for s in shards],
                                    "expected_rows": 5, "dimension": 4, "dtype": "<f2"}))
    extract_many(shards, tmp_path / "vectors.v16.npy", expected_dtype="<f2", expected_dim=4,
                 source_manifest=manifest)
    receipt = extract_families(manifest, tmp_path / "vector-digest-receipt.json", parquet_dir,
                               "id", tmp_path / "family.v16.npy", tmp_path / "family.json")
    families = np.load(tmp_path / "family.v16.npy")
    assert receipt["family_rows"] == 5
    assert families[0] == families[2]
    assert families[0] == np.void(hashlib.blake2b(b"a", digest_size=16).digest())
    assert families[1] != families[3]


def test_minilm_family_extractor_uses_source_specific_document_identities(tmp_path):
    roots = {}
    for corpus in ("fineweb", "redpajama", "pile"):
        roots[corpus] = tmp_path / corpus / "train"
        roots[corpus].mkdir(parents=True)
    vector_sources, source_receipts = [], []
    examples = {
        "fineweb": ("url", ["u1", "u1", "u2"]),
        "redpajama": ("doc_id", ["d1", "d2", "d1"]),
        "pile": ("chunk_index", [0, 1, 0, 1]),
    }
    for corpus, (field, values) in examples.items():
        name = {"fineweb": "data-00000-of-00099", "redpajama": "data-00000-of-00150",
                "pile": "data-00000-of-01987"}[corpus]
        vector_path = tmp_path / f"{name}.raw"
        np.ones((len(values), 3), np.float32).tofile(vector_path)
        pq.write_table(pa.table({field: values}), roots[corpus] / f"{name}.parquet")
        vector_sources.append({"path": str(vector_path), "format": "raw", "dtype": "<f4",
                              "shape": [len(values), 3], "corpus": corpus})
        st = vector_path.stat()
        source_receipts.append({"path": str(vector_path), "shape": [len(values), 3],
                                "bytes": st.st_size, "mtime_ns": st.st_mtime_ns,
                                "sha256": hashlib.sha256(vector_path.read_bytes()).hexdigest()})
    manifest = tmp_path / "vector-sources.json"
    manifest.write_text(json.dumps({"dataset_id": "minilm-mix", "source_records": vector_sources,
                                    "expected_rows": sum(len(v) for _, v in examples.values())}))
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    source_receipt = tmp_path / "vector-digest-receipt.json"
    source_receipt.write_text(json.dumps({"status": "complete", "source_manifest":
        {"path": str(manifest), "sha256": manifest_sha}, "sources": source_receipts}))
    output = tmp_path / "family.v16.npy"
    receipt = extract_minilm_families(manifest, source_receipt, output, tmp_path / "families.json",
        batch_rows=2, parquet_dirs={k: v for k, v in roots.items()})
    families = np.load(output)
    # Historical BLAKE2b(str(value)) identities are preserved for prior-role joins.
    assert families[0] == families[1] and families[0] != families[2]
    assert families[3] == families[5] and families[3] != families[4]
    assert families[6] == families[7] and families[8] == families[9]
    assert families[6] != families[8]
    assert receipt["family_rows"] == 10
    assert receipt["social_corpora_included"] == []


def test_frozen_dino_pca_identity_scan_binds_fp16_transform_and_invalid_rows(tmp_path):
    source = tmp_path / "dino.npy"
    vectors = np.ones((6, 1536), np.float16)
    vectors[1] = 0
    vectors[4, 3] = np.nan
    np.save(source, vectors)
    manifest = tmp_path / "source.json"
    manifest.write_text(json.dumps({"dataset_id": "monet-dino-full", "source_records": [
        {"path": str(source), "format": "npy", "shape": [6, 1536], "dtype": "<f2"}],
        "expected_rows": 6, "dimension": 1536, "dtype": "<f2"}))
    extract_many([{"path": str(source), "format": "npy"}], tmp_path / "source-digests.v16.npy",
        expected_dtype="<f2", expected_dim=1536, source_manifest=manifest)
    model = tmp_path / "pca.npz"
    mean = np.zeros(1536, np.float32)
    components = np.zeros((1536, 768), np.float32)
    components[:768, :] = np.eye(768, dtype=np.float32)
    np.savez(model, mean=mean, components=components)
    pca_manifest = tmp_path / "pca.json"
    pca_manifest.write_text(json.dumps({"dim_in": 1536, "dim_out": 768, "fit_on": "the 6M draw only"}))
    invalid_source, invalid_pca, invalid_union = [tmp_path / f"{n}.u64" for n in ("src", "pca", "union")]
    receipt = hash_dino_pca(manifest, tmp_path / "vector-digest-receipt.json", model, pca_manifest,
        tmp_path / "pca-digests.v16.npy", tmp_path / "pca-receipt.json",
        invalid_source, invalid_pca, invalid_union, block_rows=2, expected_source_rows=6)
    assert np.fromfile(invalid_source, dtype="<u8").tolist() == [1, 4]
    assert np.fromfile(invalid_union, dtype="<u8").tolist() == [1, 4]
    assert receipt["invalid_rows"]["union_for_exclusion"]["count"] == 2
    assert receipt["checks"]["all_rows_valid"] is False
def test_multilingual_chunkrun_closure_never_splits_known_documents():
    token_lengths = [499, 500, 501, 900, 949, 950, 999, 1000, 1400, 1850]
    counts = []
    document_rows = []
    for token_length in token_lengths:
        emitted = emitted_chunk_counts(token_length)
        start = len(counts)
        counts.extend(emitted)
        document_rows.append(range(start, len(counts)))

    groups = infer_chunk_document_groups(counts)
    for rows in document_rows:
        assert len({int(groups[row]) for row in rows}) == 1
    # Ambiguous exact-500 boundaries are allowed to merge documents, never split.
    assert len(set(groups.tolist())) <= len(document_rows)
    assert all(1 <= count <= 500 for count in counts)


def test_exact_text_hash_is_global_and_utf8_exact():
    values = ["same text", "same text", "é", "e\u0301"]
    keys, stream = hash_text_values(values)
    assert keys.dtype == np.dtype("V16")
    assert keys[0] == keys[1]
    assert keys[2] != keys[3]  # No Unicode normalization is applied.
    expected = b"".join(len(x.encode()).to_bytes(8, "little") + x.encode() for x in values)
    assert stream == expected
    assert hashlib.blake2b(b"same text", digest_size=16).digest() == bytes(keys[0])
    with pytest.raises(ValueError, match="null"):
        hash_text_values([None])
