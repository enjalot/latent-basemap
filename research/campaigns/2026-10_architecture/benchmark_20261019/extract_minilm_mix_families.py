"""Extract complete document-family keys for the three pure-base MiniLM corpora.

This scans corpus metadata only. Family keys are BLAKE2b-128 values over the
source-specific canonical identity, preserving row order from vector-sources.json.
FineWeb uses URL, RedPajama uses doc_id, and Pile groups contiguous chunk_index
runs within each source shard. Social corpora are absent from this source order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq


CORPORA = {
    "fineweb": ("/data/chunks/fineweb-edu-sample-10BT-chunked-120/train", "url"),
    "redpajama": ("/data/chunks/RedPajama-Data-V2-sample-10B-chunked-120/train", "doc_id"),
    "pile": ("/data/chunks/pile-uncopyrighted-chunked-120/train", "chunk_index"),
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _key(value: str) -> np.void:
    return np.void(hashlib.blake2b(value.encode("utf-8"), digest_size=16).digest())


def extract(manifest_path: Path, source_receipt_path: Path, output_path: Path,
            receipt_path: Path, batch_rows: int = 65_536,
            parquet_dirs: dict[str, str | Path] | None = None,
            quarantine_fineweb_shard: int | None = None) -> dict:
    started = time.monotonic()
    manifest_path = manifest_path.resolve()
    source_receipt_path = source_receipt_path.resolve()
    manifest = json.loads(manifest_path.read_text())
    vector_receipt = json.loads(source_receipt_path.read_text())
    parquet_roots = {name: Path(path) for name, (path, _) in CORPORA.items()}
    if parquet_dirs:
        parquet_roots.update({name: Path(path) for name, path in parquet_dirs.items()})
    manifest_sha, vector_receipt_sha = sha(manifest_path), sha(source_receipt_path)
    binding = vector_receipt.get("source_manifest") or {}
    if (vector_receipt.get("status") != "complete" or
            Path(binding.get("path", "")).resolve() != manifest_path or
            binding.get("sha256") != manifest_sha):
        raise ValueError("exact-vector receipt does not bind the ordered MiniLM source manifest")
    records = manifest.get("source_records", [])
    if not records or len(records) != len(vector_receipt.get("sources", [])):
        raise ValueError("MiniLM vector manifest and digest receipt shard counts differ")
    if {r.get("corpus") for r in records} != set(CORPORA):
        raise ValueError("source manifest must contain exactly FineWeb, RedPajama, and Pile")
    if any(r.get("corpus") in {"reddit", "communityarchive", "bluesky", "twitter100m"} for r in records):
        raise ValueError("social corpora are outside the registered pure-base MiniLM mix")

    rows_expected = int(manifest["expected_rows"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(output_path, mode="w+", dtype="V16", shape=(rows_expected,))
    by_corpus = {name: hashlib.sha256() for name in CORPORA}
    shard_receipts = []
    corpus_shard_index = {name: 0 for name in CORPORA}
    quarantined_shards = []
    global_offset = 0
    try:
        for vector_spec, vector_meta in zip(records, vector_receipt["sources"]):
            corpus = vector_spec["corpus"]
            vector_path = Path(vector_meta["path"]).resolve()
            if Path(vector_spec["path"]).resolve() != vector_path:
                raise ValueError("digest receipt source order/path differs from vector manifest")
            vst = vector_path.stat()
            if (vst.st_size, vst.st_mtime_ns) != (vector_meta["bytes"], vector_meta["mtime_ns"]):
                raise ValueError(f"vector source changed after digest scan: {vector_path}")
            parquet_path = parquet_roots[corpus] / (vector_path.stem + ".parquet")
            before = parquet_path.stat()
            parquet = pq.ParquetFile(parquet_path)
            rows = int(vector_meta["shape"][0])
            if parquet.metadata.num_rows != rows:
                if not (corpus == "fineweb" and
                        corpus_shard_index[corpus] == quarantine_fineweb_shard):
                    raise ValueError(f"parquet/vector rows differ: {parquet_path}: {parquet.metadata.num_rows} != {rows}")
                # The complete metadata URL family set for this parquet is
                # registered separately as an external protected key array.
                # No row-level join is asserted here; every vector row in this
                # shard is also quarantined by its external exact digest.
                out[global_offset:global_offset + rows] = np.void(bytes(16))
                out.flush()
                after = parquet_path.stat()
                if (before.st_size, before.st_ino, before.st_mtime_ns) != (after.st_size, after.st_ino, after.st_mtime_ns):
                    raise ValueError(f"parquet changed during quarantine registration: {parquet_path}")
                shard_receipts.append({
                    "corpus": corpus, "vector_path": str(vector_path), "vector_rows": rows,
                    "global_start": global_offset, "vector_bytes": vst.st_size,
                    "vector_mtime_ns": vst.st_mtime_ns, "vector_sha256": vector_meta["sha256"],
                    "parquet_path": str(parquet_path), "parquet_bytes": after.st_size,
                    "parquet_inode": after.st_ino, "parquet_mtime_ns": after.st_mtime_ns,
                    "parquet_rows": parquet.metadata.num_rows, "family_field": CORPORA[corpus][1],
                    "family_values_extracted": False,
                    "quarantine_reason": "metadata/vector row-count mismatch; no prefix alignment asserted",
                    "external_family_identity_receipt": str(
                        output_path.parent / "shard37-quarantine-identity-receipt.json"),
                })
                quarantined_shards.append({
                    "corpus": corpus, "shard_ordinal": corpus_shard_index[corpus],
                    "global_start": global_offset, "global_stop": global_offset + rows,
                    "vector_rows": rows, "metadata_rows": parquet.metadata.num_rows,
                })
                global_offset += rows
                corpus_shard_index[corpus] += 1
                continue
            family_field = CORPORA[corpus][1]
            if family_field not in parquet.schema_arrow.names:
                raise ValueError(f"missing family field {family_field}: {parquet_path}")
            local = 0
            field_hash = hashlib.sha256()
            if corpus == "pile":
                # Chunk index 0 starts a new document; later chunks increment
                # monotonically within that run. Namespace the run by immutable
                # shard stem to avoid merging unrelated local run counters.
                run = -1
                previous = None
                for batch in parquet.iter_batches(columns=["chunk_index"], batch_size=batch_rows):
                    values = np.asarray(batch.column(0))
                    if values.dtype.kind not in "iu" or not len(values):
                        raise ValueError(f"invalid Pile chunk_index batch: {parquet_path} row {local}")
                    for offset, raw_value in enumerate(values):
                        value = int(raw_value)
                        if local + offset == 0 and value != 0:
                            raise ValueError(f"Pile chunk_index does not start at zero: {parquet_path}")
                        if value == 0:
                            run += 1
                        elif previous is None or value != previous + 1:
                            raise ValueError(f"Pile chunk_index run discontinuity: {parquet_path} row {local+offset}")
                        previous = value
                        encoded = value.to_bytes(8, "little", signed=False)
                        field_hash.update(encoded); by_corpus[corpus].update(encoded)
                        # Mirrors hierarchy_transfer.training_panels.text_families:
                        # shard index in corpus order plus local document-run ID.
                        out[global_offset + local + offset] = _key(f"{corpus_shard_index[corpus]}:{run}")
                    local += len(values)
                    out.flush(); out._mmap.madvise(mmap.MADV_DONTNEED)
            else:
                for batch in parquet.iter_batches(columns=[family_field], batch_size=batch_rows):
                    values = batch.column(0).to_pylist()
                    for offset, value in enumerate(values):
                        if value is None or not str(value):
                            raise ValueError(f"null/empty {family_field}: {parquet_path} row {local+offset}")
                        canonical = str(value)
                        raw = canonical.encode("utf-8")
                        length = len(raw).to_bytes(8, "little")
                        field_hash.update(length); field_hash.update(raw)
                        by_corpus[corpus].update(length); by_corpus[corpus].update(raw)
                        # Keep the exact historical BLAKE2b(str(field value))
                        # convention so prior FineWeb heldout family registries
                        # join without re-reading their text metadata.
                        out[global_offset + local + offset] = _key(canonical)
                    local += len(values)
                    out.flush(); out._mmap.madvise(mmap.MADV_DONTNEED)
            if local != rows:
                raise ValueError(f"family metadata rows {local} != vector rows {rows}: {parquet_path}")
            metadata_sha = hashlib.sha256(json.dumps(
                parquet.metadata.to_dict(), sort_keys=True, separators=(",", ":"), default=str
            ).encode()).hexdigest()
            after = parquet_path.stat()
            if (before.st_size, before.st_ino, before.st_mtime_ns) != (after.st_size, after.st_ino, after.st_mtime_ns):
                raise ValueError(f"parquet changed during family extraction: {parquet_path}")
            shard_receipts.append({
                "corpus": corpus, "vector_path": str(vector_path), "vector_rows": rows,
                "global_start": global_offset, "vector_bytes": vst.st_size,
                "vector_mtime_ns": vst.st_mtime_ns, "vector_sha256": vector_meta["sha256"],
                "parquet_path": str(parquet_path), "parquet_bytes": after.st_size,
                "parquet_inode": after.st_ino, "parquet_mtime_ns": after.st_mtime_ns,
                "parquet_rows": parquet.metadata.num_rows, "parquet_metadata_sha256": metadata_sha,
                "family_field": family_field, "family_value_stream_sha256": field_hash.hexdigest(),
            })
            global_offset += rows
            corpus_shard_index[corpus] += 1
        if global_offset != rows_expected:
            raise ValueError(f"family rows {global_offset} != source manifest rows {rows_expected}")
        out.flush()
    finally:
        out._mmap.close()

    result = {
        "schema": "benchmark-minilm-base-family-sidecar-v1",
        "status": "verified_with_registered_quarantine" if quarantined_shards else "verified",
        "dataset_id": manifest["dataset_id"], "source_vector_manifest": {"path": str(manifest_path), "sha256": manifest_sha},
        "source_vector_receipt": {"path": str(source_receipt_path), "sha256": vector_receipt_sha},
        "family_rows": global_offset, "family_sidecar": {"path": str(output_path), "dtype": "V16",
            "shape": [global_offset], "bytes": output_path.stat().st_size, "sha256": sha(output_path)},
        "family_key_encoding": {
            "fineweb": "BLAKE2b-128(exact UTF-8 str(url)); no URL canonicalization; matches hierarchy_transfer text_families",
            "redpajama": "BLAKE2b-128(exact UTF-8 str(doc_id))",
            "pile": "BLAKE2b-128(str(zero-based shard index within Pile source order) + ':' + zero-based contiguous chunk_index run); matches hierarchy_transfer text_families",
        },
        "family_metadata_stream_sha256_by_corpus": {k: v.hexdigest() for k, v in by_corpus.items()},
        "row_order": "exact concatenation order of vector-sources.json; matching parquet stem and exact per-shard row count",
        "quarantined_shards": quarantined_shards,
        "social_corpora_included": [], "sources": shard_receipts,
        "checks": {"source_vector_values_opened": False, "source_metadata_family_values_read": True,
            "invalid_or_missing_family_values": 0, "sealed_role_vectors_extracted_for_evaluation": False,
            "inference_or_scoring_performed": False, "test_outcomes_read": False},
        "extractor_code_sha256": sha(Path(__file__).resolve()),
        "seconds": time.monotonic() - started,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, receipt_path)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--source-receipt", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--fineweb-parquet-dir", type=Path, default=Path(CORPORA["fineweb"][0]))
    ap.add_argument("--redpajama-parquet-dir", type=Path, default=Path(CORPORA["redpajama"][0]))
    ap.add_argument("--pile-parquet-dir", type=Path, default=Path(CORPORA["pile"][0]))
    ap.add_argument("--quarantine-fineweb-shard", type=int, default=None,
                    help="leave this FineWeb vector shard's family values as all-zero missing sentinels; requires external full-parquet family keys and vector digests")
    args = ap.parse_args()
    roots = {"fineweb": args.fineweb_parquet_dir, "redpajama": args.redpajama_parquet_dir,
             "pile": args.pile_parquet_dir}
    print(json.dumps(extract(args.manifest, args.source_receipt, args.output, args.receipt,
                             parquet_dirs=roots,
                             quarantine_fineweb_shard=args.quarantine_fineweb_shard), indent=2))


if __name__ == "__main__":
    main()
