"""Bind Jina30M block-order rows to source document families without reading embeddings."""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pyarrow.parquet as pq


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hash_key(namespace: str, value: object) -> np.void:
    raw = (namespace + ":" + str(value)).encode("utf-8")
    return np.void(hashlib.blake2b(raw, digest_size=16).digest())


def emitted_chunk_counts(token_count: int) -> list[int]:
    """Mirror chunk_row's stored lengths for synthetic producer qualification."""
    if token_count <= 0:
        return []
    if token_count <= 500:
        return [token_count]
    counts, start = [], 0
    while start < token_count:
        length = min(start + 500, token_count) - start
        if length < 50 and start > 0:
            break
        counts.append(length)
        start += 450
    return counts


def infer_chunk_document_groups(counts: list[int]) -> np.ndarray:
    """Group rows, closing only after a short terminal chunk.

    Source documents stay contiguous in each completed batch. Long documents
    always emit a final chunk shorter than 500; short documents emit one chunk.
    Exact-500-only boundaries may merge adjacent documents, which is safe for
    exclusions. This synthetic helper qualifies the streaming implementation.
    """
    groups = np.empty(len(counts), dtype=np.int64)
    group = 0
    for i, count in enumerate(counts):
        if count <= 0 or count > 500:
            raise ValueError(f"invalid stored chunk token count: {count}")
        groups[i] = group
        if count < 500:
            group += 1
    return groups


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def extract(*, vector_manifest_path: Path, vector_receipt_path: Path,
            producer_manifest_path: Path, chunk_root: Path,
            output_path: Path, receipt_path: Path, batch_rows: int = 65_536) -> dict:
    started = time.monotonic()
    vm_path, vr_path = vector_manifest_path.resolve(), vector_receipt_path.resolve()
    pm_path, chunk_root = producer_manifest_path.resolve(), chunk_root.resolve()
    vm, vr, pm = (json.loads(p.read_text()) for p in (vm_path, vr_path, pm_path))
    vm_sha, vr_sha, pm_sha = sha(vm_path), sha(vr_path), sha(pm_path)
    binding = vr.get("source_manifest", {})
    if vr.get("status") != "complete" or Path(binding.get("path", "")).resolve() != vm_path or binding.get("sha256") != vm_sha:
        raise ValueError("exact-vector receipt does not bind the ordered 30M vector manifest")
    if int(vm["expected_rows"]) != 30_000_000 or int(vr["rows"]) != 30_000_000:
        raise ValueError("Jina multilingual store must contain exactly 30,000,000 rows")
    if pm.get("rows") != 30_000_000 or pm.get("dim") != 768 or pm.get("dtype") != "float16":
        raise ValueError("producer manifest has unexpected vector contract")

    records = vm.get("source_records")
    if records is None:
        records = [{"path": p, "format": "npy", "shape": rec["shape"],
                    "dtype": rec["dtype"]}
                   for p, rec in zip(vm["sources"], vr["sources"])]
    if len(records) != len(vr["sources"]):
        raise ValueError("vector receipt and manifest shard counts differ")
    for spec, rec in zip(records, vr["sources"]):
        if Path(spec["path"]).resolve() != Path(rec["path"]).resolve():
            raise ValueError("vector source order differs from exact-digest receipt")

    blocks = pm.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != 23:
        raise ValueError("producer manifest must declare the 23 ordered Jina corpus blocks")
    source_by_block: dict[str, list[dict]] = {}
    for block in blocks:
        prefix = block["name"] + "-"
        matches = [r for r in records if Path(r["path"]).name.startswith(prefix)]
        if not matches or sum(int(r.get("shape", [0])[0]) for r in matches) != int(block["rows"]):
            raise ValueError(f"vector manifest block rows disagree with producer contract: {block['name']}")
        source_by_block[block["name"]] = matches
    if sum(sum(int(r["shape"][0]) for r in v) for v in source_by_block.values()) != 30_000_000:
        raise ValueError("ordered vector records do not cover the full 30M corpus")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype="V16", shape=(30_000_000,))
    source_receipts, global_row, doc_runs = [], 0, {}
    chunker_path = Path("/home/enjalot/code/latent-data-modal/chunk_multilingual.py")
    try:
        for block in blocks:
            name, chunks_dir, block_rows = block["name"], block["chunks_dir"], int(block["rows"])
            source_dir = chunk_root / chunks_dir / "train"
            parquet_paths = sorted(source_dir.glob("*.parquet"))
            if not parquet_paths:
                raise FileNotFoundError(f"no source parquet files for block {name}: {source_dir}")
            if name.startswith("en-fineweb-edu"):
                field, mode = "url", "value"
            elif name.startswith("en-redpajama"):
                field, mode = "doc_id", "value"
            elif name == "en-pile":
                field, mode = "chunk_index", "pile_document_run"
            else:
                # FineWeb2 language chunk_index is a global output counter, not
                # a per-document counter. Use terminal chunk lengths instead.
                field, mode = "chunk_token_count", "multilingual_document_run"

            remaining, local_rows, run = block_rows, 0, 0
            full_chunk_rows, terminal_chunk_rows = 0, 0
            current_run_key = None
            block_value_hash = hashlib.sha256()
            parquet_records = []
            for parquet_path in parquet_paths:
                if remaining <= 0:
                    break
                before = parquet_path.stat()
                pf = pq.ParquetFile(parquet_path)
                if field not in pf.schema_arrow.names:
                    raise ValueError(f"missing identity field {field} in {parquet_path}")
                take_from_file = min(remaining, int(pf.metadata.num_rows))
                used, field_hash = 0, hashlib.sha256()
                for batch in pf.iter_batches(columns=[field], batch_size=batch_rows):
                    if used >= take_from_file:
                        break
                    take = min(len(batch), take_from_file - used)
                    column = batch.column(0).slice(0, take)
                    if mode == "value":
                        values = column.to_pylist()
                        keys = np.empty(take, dtype="V16")
                        for j, value in enumerate(values):
                            if value is None or not str(value):
                                raise ValueError(f"null/empty {field} at {parquet_path} row {used+j}")
                            raw = str(value).encode("utf-8")
                            framed = len(raw).to_bytes(8, "little") + raw
                            field_hash.update(framed); block_value_hash.update(framed)
                            keys[j] = hash_key(name, value)
                    elif mode == "multilingual_document_run":
                        counts = np.asarray(column.to_numpy(zero_copy_only=False))
                        if (counts.ndim != 1 or np.any(~np.isfinite(counts)) or
                                np.any(counts <= 0) or np.any(counts > 500)):
                            raise ValueError(f"invalid chunk_token_count values in {parquet_path}")
                        counts = counts.astype(np.int64, copy=False)
                        full_chunk_rows += int(np.count_nonzero(counts == 500))
                        terminal_chunk_rows += int(np.count_nonzero(counts < 500))
                        keys = np.empty(take, dtype="V16")
                        for j, count in enumerate(counts):
                            if current_run_key is None:
                                run_start = local_rows + used + j
                                current_run_key = hash_key(
                                    name, f"document-instance-start:{run_start}")
                                run += 1
                            keys[j] = current_run_key
                            raw_count = int(count).to_bytes(2, "little")
                            field_hash.update(raw_count); block_value_hash.update(raw_count)
                            if int(count) < 500:
                                current_run_key = None
                    else:
                        chunks = np.asarray(column.to_numpy(zero_copy_only=False))
                        if chunks.ndim != 1 or np.any(~np.isfinite(chunks)) or np.any(chunks < 0):
                            raise ValueError(f"invalid chunk_index values in {parquet_path}")
                        chunks = chunks.astype(np.int64, copy=False)
                        zero = np.flatnonzero(chunks == 0)
                        if used == 0 and local_rows == 0 and (not len(zero) or int(zero[0]) != 0):
                            raise ValueError(f"first selected {name} row does not start a document")
                        boundaries = np.r_[zero, take]
                        keys = np.empty(take, dtype="V16")
                        for left, right in zip(boundaries[:-1], boundaries[1:]):
                            run += 1
                            value = f"{name}:document-run:{run}"
                            key = np.void(hashlib.blake2b(value.encode(), digest_size=16).digest())
                            keys[left:right] = key
                            raw = value.encode("utf-8")
                            field_hash.update(len(raw).to_bytes(8, "little")); field_hash.update(raw)
                            block_value_hash.update(len(raw).to_bytes(8, "little")); block_value_hash.update(raw)
                    output[global_row+local_rows+used:global_row+local_rows+used+take] = keys
                    used += take
                if used != take_from_file:
                    raise ValueError(f"parquet yielded {used}, expected {take_from_file}: {parquet_path}")
                st = parquet_path.stat()
                if (st.st_size, st.st_ino, st.st_mtime_ns) != (before.st_size, before.st_ino, before.st_mtime_ns):
                    raise ValueError(f"metadata parquet changed during extraction: {parquet_path}")
                metadata_sha = hashlib.sha256(json.dumps(pf.metadata.to_dict(), sort_keys=True,
                    separators=(",", ":"), default=str).encode()).hexdigest()
                parquet_records.append({"path":str(parquet_path),"rows":int(pf.metadata.num_rows),
                    "rows_used":take_from_file,"bytes":st.st_size,"mtime_ns":st.st_mtime_ns,
                    "inode":st.st_ino,"metadata_sha256":metadata_sha,"field":field,
                    "value_stream_sha256":field_hash.hexdigest()})
                local_rows += used; remaining -= used
            if remaining:
                raise ValueError(f"source metadata covered {block_rows-remaining}/{block_rows} rows in {name}")
            vector_rows = sum(int(r["shape"][0]) for r in source_by_block[name])
            if vector_rows != local_rows:
                raise ValueError(f"source metadata/vector row count mismatch in {name}")
            doc_runs[name] = run if mode in ("pile_document_run", "multilingual_document_run") else None
            source_receipts.append({"block":name,"chunks_dir":chunks_dir,"family_field":field,
                "family_mode":mode,"source_rows_used":local_rows,"vector_rows":vector_rows,
                "global_start":global_row,"global_stop":global_row+local_rows,
                "document_runs":doc_runs[name],
                "family_guarantee": ("each source document's chunks remain within one contiguous group; groups close after the terminal chunk_token_count<500; exact-500-only boundaries conservatively merge adjacent documents" if mode == "multilingual_document_run" else None),
                "final_run_prefix_truncated": bool(mode == "multilingual_document_run" and current_run_key is not None),
                "full_500_token_chunks": full_chunk_rows if mode == "multilingual_document_run" else None,
                "short_terminal_chunks": terminal_chunk_rows if mode == "multilingual_document_run" else None,
                "parquet_sources":parquet_records,
                "family_value_stream_sha256":block_value_hash.hexdigest()})
            global_row += local_rows
            output.flush(); output._mmap.madvise(mmap.MADV_DONTNEED)
        if global_row != 30_000_000:
            raise ValueError(f"family sidecar covered {global_row}, expected 30M")
        output.flush()
    finally:
        output._mmap.close()

    receipt = {"schema":"jina-multilingual-family-sidecar-v1","status":"verified",
        "dataset_id":"jina-multilingual","family_rows":global_row,
        "family_sidecar":{"path":str(output_path.resolve()),"dtype":"V16","shape":[global_row],
                          "bytes":output_path.stat().st_size,"sha256":sha(output_path)},
        "source_vector_manifest":{"path":str(vm_path),"sha256":vm_sha},
        "source_vector_receipt":{"path":str(vr_path),"sha256":vr_sha},
        "embedding_producer_manifest":{"path":str(pm_path),"sha256":pm_sha,
                                        "producer_code_path":"/home/enjalot/code/latent-data-modal/embed_jina30m_cpu.py"},
        "source_chunker_code":{"path":str(chunker_path.resolve()),"sha256":sha(chunker_path),
                                "producer":"latent-data-modal/chunk_multilingual.py"},
        "row_order":"23 producer-declared blocks in exact vector-manifest order; each block is the prefix of sorted source parquet rows consumed by iter_unit_texts(start,count); per-block vector row totals verified",
        "multilingual_family_policy":"For each FineWeb2 language block, BLAKE2b-128(language, contiguous-run-start-row) groups chunk rows through the first chunk_token_count<500 row. chunk_multilingual.py preserves each source document's chunks contiguously within a completed batch and appends whole completed batches without interleaving. Every >500-token document emits a terminal chunk shorter than 500; <=500-token documents emit one chunk. Ambiguous exact-500 boundaries may merge adjacent source documents conservatively. This is a document-instance family, not a canonical URL/article family; cross-instance duplicates are additionally connected when current exact-vector digests match.",
        "checks":{"source_vector_values_opened":False,"source_metadata_family_values_read":True,
                  "sealed_role_vectors_extracted_for_evaluation":False,"inference_or_scoring_performed":False,
                  "test_outcomes_read":False},"blocks":source_receipts,
        "seconds":time.monotonic()-started}
    _atomic_json(receipt_path, receipt)
    return receipt


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vector-manifest",type=Path,required=True)
    ap.add_argument("--vector-receipt",type=Path,required=True)
    ap.add_argument("--producer-manifest",type=Path,required=True)
    ap.add_argument("--chunk-root",type=Path,default=Path("/data/chunks"))
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--receipt",type=Path,required=True)
    a=ap.parse_args()
    print(json.dumps(extract(vector_manifest_path=a.vector_manifest,vector_receipt_path=a.vector_receipt,
        producer_manifest_path=a.producer_manifest,chunk_root=a.chunk_root,output_path=a.output,
        receipt_path=a.receipt),indent=2))


if __name__=="__main__":
    main()
