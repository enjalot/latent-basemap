import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.benchmark_20261019.recover_jina_pile_bridge_targets import (
    find_complete_candidates,
    hash_candidate_runs,
    index_jina_pile_sources,
    metadata_sha,
)


def test_lossless_metadata_prefilter_then_candidate_only_token_read(tmp_path):
    # One complete 246-token document split into 120/120/30 with overlap 12,
    # followed by an incomplete full-size tail that must not be a candidate.
    first = list(range(120))
    second = first[-12:] + list(range(120, 228))
    third = second[-12:] + list(range(228, 246))
    tail = list(range(1000, 1120))
    table = pa.table({
        "chunk_index": pa.array([0, 1, 2, 0], type=pa.int32()),
        "chunk_token_count": pa.array([120, 120, 30, 120], type=pa.int32()),
        "chunk_tokens": pa.array([first, second, third, tail], type=pa.list_(pa.int64())),
    })
    path = tmp_path / "data-00000-of-001.parquet"
    pq.write_table(table, path, row_group_size=2)
    st = path.stat()
    pf = pq.ParquetFile(path)
    source = {
        "parquet_path": str(path), "parquet_bytes": st.st_size,
        "parquet_mtime_ns": st.st_mtime_ns, "parquet_inode": st.st_ino,
        "parquet_metadata_sha256": metadata_sha(pf), "parquet_rows": 4,
        "global_start": 100,
    }
    candidates, scan = find_complete_candidates(path, source, {246}, batch_rows=1)
    assert scan["rows"] == 4
    assert len(candidates) == 1
    c = candidates[0]
    assert (c["local_start"], c["local_stop"], c["novel_tokens"]) == (0, 3, 246)
    c["_source_records"] = [source]
    [result] = hash_candidate_runs([c])
    expected = hashlib.sha256(np.asarray(range(246), dtype="<i8").tobytes()).hexdigest()
    assert result["token_stream_valid"]
    assert result["stream_sha256"] == expected
    assert result["actual_novel_tokens"] == 246
    assert result["global_start"] == 100


def test_multiple_files_full_chunk_reset_and_cross_rowgroup_runs(tmp_path):
    source_records = []
    for file_no, streams in enumerate(([[0, 1, 2], [1000, 1001]],
                                       [[2000, 2001], [3000], [3500, 3501], [4000]])):
        indices, counts, chunks = [], [], []
        for doc_no, doc in enumerate(streams):
            if file_no == 1 and doc_no == 3:
                # A full-size tail at EOF has no following reset proof.
                doc_tokens = list(range(9000, 9120))
            elif len(doc) == 1:
                doc_tokens = list(range(120))
            else:
                doc_tokens = list(range(138))
            starts = [0]
            while starts[-1] + 120 < len(doc_tokens):
                starts.append(starts[-1] + 108)
            for idx, start in enumerate(starts):
                left = start
                part = doc_tokens[left:min(start + 120, len(doc_tokens))]
                indices.append(idx)
                counts.append(len(part))
                chunks.append(part)
        path = tmp_path / f"data-{file_no:05d}-of-00002.parquet"
        pq.write_table(pa.table({
            "chunk_index": pa.array(indices, type=pa.int32()),
            "chunk_token_count": pa.array(counts, type=pa.int32()),
            "chunk_tokens": pa.array(chunks, type=pa.list_(pa.int64())),
        }), path, row_group_size=1)
        st = path.stat()
        pf = pq.ParquetFile(path)
        source_records.append({
            "parquet_path": str(path), "parquet_bytes": st.st_size,
            "parquet_mtime_ns": st.st_mtime_ns, "parquet_inode": st.st_ino,
            "parquet_metadata_sha256": metadata_sha(pf),
            "parquet_rows": len(indices), "global_start": file_no * 100,
        })
    candidates = []
    for source in source_records:
        found, _ = find_complete_candidates(Path(source["parquet_path"]), source,
                                            {120, 138}, batch_rows=2)
        for candidate in found:
            candidate["_source_records"] = source_records
        candidates.extend(found)
    assert len(candidates) == 5  # two in file 0; three in file 1 except EOF tail
    result = hash_candidate_runs(candidates)
    assert len(result) == 5
    assert all(row["token_stream_valid"] for row in result)
    assert sum(row["path"].endswith("00000-of-00002.parquet") for row in result) == 2
    assert sum(row["path"].endswith("00001-of-00002.parquet") for row in result) == 3


def test_jina_shard_local_rows_map_through_independent_global_offsets():
    block = {
        "global_start": 1000,
        "global_stop": 1100,
        "parquet_sources": [
            {"path": "/x/data-00003-of-00002.parquet", "rows_used": 40},
            {"path": "/x/data-00007-of-00002.parquet", "rows_used": 60},
        ],
    }
    sources = index_jina_pile_sources(block)
    assert (sources["00003"]["global_start"], sources["00003"]["global_stop"]) == (1000, 1040)
    assert (sources["00007"]["global_start"], sources["00007"]["global_stop"]) == (1040, 1100)
    # Shard-local row 17 in the second file is global row 1057, not 1017.
    assert sources["00007"]["global_start"] + 17 == 1057


def test_candidate_payload_reader_crosses_multiple_1024_row_batches(tmp_path):
    n = 2050
    tokens = list(range(12))
    path = tmp_path / "data-00000-of-00001.parquet"
    pq.write_table(pa.table({
        "chunk_index": pa.array(range(n), type=pa.int32()),
        "chunk_token_count": pa.array([12] * n, type=pa.int32()),
        "chunk_tokens": pa.array([tokens] * n, type=pa.list_(pa.int64())),
    }), path, row_group_size=2050)
    st = path.stat()
    pf = pq.ParquetFile(path)
    source = {"parquet_path": str(path), "parquet_bytes": st.st_size,
              "parquet_mtime_ns": st.st_mtime_ns, "parquet_inode": st.st_ino,
              "parquet_metadata_sha256": metadata_sha(pf), "parquet_rows": n,
              "global_start": 500}
    candidate = {"path": str(path), "local_start": 0, "local_stop": n,
                 "row_count": n, "novel_tokens": 12, "global_start": 500,
                 "shard": "00000", "_source_records": [source]}
    [result] = hash_candidate_runs([candidate])
    assert result["token_stream_valid"]
    assert result["actual_rows"] == n
    assert result["actual_novel_tokens"] == 12

