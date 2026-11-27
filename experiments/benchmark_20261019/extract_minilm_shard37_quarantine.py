"""Extract shard-37 MiniLM quarantine identities without asserting row alignment.

The vector shard has fewer rows than its same-named parquet shard.  This tool
therefore exports every metadata URL family key from the full parquet as an
external family-key set and every exact-vector digest from the complete vector
shard as a separate external set.  It never joins those two sets by row index.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def family_key(value: str) -> np.void:
    return np.void(hashlib.blake2b(value.encode("utf-8"), digest_size=16).digest())


def extract(*, manifest_path: Path, vector_receipt_path: Path,
            vector_digest_path: Path, parquet_path: Path,
            family_output_path: Path, digest_output_path: Path,
            receipt_path: Path, shard_ordinal: int = 37,
            batch_rows: int = 65_536) -> dict:
    started = time.monotonic()
    manifest_path = manifest_path.resolve()
    vector_receipt_path = vector_receipt_path.resolve()
    vector_digest_path = vector_digest_path.resolve()
    parquet_path = parquet_path.resolve()
    manifest = json.loads(manifest_path.read_text())
    vector_receipt = json.loads(vector_receipt_path.read_text())
    manifest_sha, receipt_sha = sha(manifest_path), sha(vector_receipt_path)
    digest_sha = sha(vector_digest_path)
    binding = vector_receipt.get("source_manifest") or {}
    if (vector_receipt.get("status") not in (None, "complete") or
            binding.get("path") != str(manifest_path) or
            binding.get("sha256") != manifest_sha):
        # The exact-vector receipt schema predates a status field; its manifest
        # binding and completed digest file are the required identity proof.
        if binding.get("path") != str(manifest_path) or binding.get("sha256") != manifest_sha:
            raise ValueError("vector digest receipt does not bind source manifest")
    records = manifest.get("source_records", [])
    vector_records = vector_receipt.get("sources", [])
    if shard_ordinal >= len(records) or shard_ordinal >= len(vector_records):
        raise ValueError("requested shard ordinal is absent from source manifest/receipt")
    source_record, vector_record = records[shard_ordinal], vector_records[shard_ordinal]
    vector_path = Path(vector_record["path"]).resolve()
    if Path(source_record["path"]).resolve() != vector_path:
        raise ValueError("source manifest and digest receipt ordering differs")
    if source_record.get("corpus") != "fineweb":
        raise ValueError("shard 37 is not the registered FineWeb source record")
    vst = vector_path.stat()
    if (vst.st_size, vst.st_mtime_ns) != (vector_record["bytes"], vector_record["mtime_ns"]):
        raise ValueError("vector shard changed since exact-digest scan")
    if vector_record.get("sha256") is None:
        raise ValueError("vector shard lacks content digest binding")
    source_rows = int(vector_record["shape"][0])
    digest_arr = np.load(vector_digest_path, mmap_mode="r", allow_pickle=False)
    if (digest_arr.dtype != np.dtype("V16") or
            tuple(digest_arr.shape) != tuple(vector_receipt["digests"]["shape"])):
        raise ValueError("exact-vector digest sidecar header differs from its receipt")
    global_start = sum(int(r["shape"][0]) for r in vector_records[:shard_ordinal])
    global_stop = global_start + source_rows
    if global_stop > len(digest_arr):
        raise ValueError("vector digest sidecar is shorter than the requested shard")
    selected_digests = np.asarray(digest_arr[global_start:global_stop]).copy()
    if len(selected_digests) != source_rows:
        raise ValueError("could not copy all shard-37 vector digests")

    before = parquet_path.stat()
    parquet = pq.ParquetFile(parquet_path)
    metadata_rows = int(parquet.metadata.num_rows)
    if metadata_rows <= source_rows:
        raise ValueError("expected metadata/vector row-count mismatch was not observed")
    if "url" not in parquet.schema_arrow.names:
        raise ValueError("FineWeb shard parquet is missing URL family identity")
    family_output_path.parent.mkdir(parents=True, exist_ok=True)
    family_out = np.lib.format.open_memmap(family_output_path, mode="w+", dtype="V16", shape=(metadata_rows,))
    stream = hashlib.sha256()
    local = 0
    try:
        for batch in parquet.iter_batches(columns=["url"], batch_size=batch_rows):
            for offset, value in enumerate(batch.column(0).to_pylist()):
                if value is None or not str(value):
                    raise ValueError(f"null/empty URL at metadata row {local + offset}")
                exact = str(value)
                raw = exact.encode("utf-8")
                stream.update(len(raw).to_bytes(8, "little")); stream.update(raw)
                family_out[local + offset] = family_key(exact)
            local += batch.num_rows
            family_out.flush()
        if local != metadata_rows:
            raise ValueError(f"metadata rows changed while streaming: {local} != {metadata_rows}")
        family_out.flush()
    finally:
        family_out._mmap.close()
    after = parquet_path.stat()
    if (before.st_size, before.st_ino, before.st_mtime_ns) != (after.st_size, after.st_ino, after.st_mtime_ns):
        raise ValueError("metadata parquet changed during extraction")

    digest_output_path.parent.mkdir(parents=True, exist_ok=True)
    with digest_output_path.open("wb") as f:
        np.save(f, selected_digests, allow_pickle=False)
    result = {
        "schema": "benchmark-minilm-shard37-quarantine-identities-v1",
        "status": "verified_external_identity_sets",
        "dataset_id": manifest["dataset_id"],
        "source_vector_manifest": {"path": str(manifest_path), "sha256": manifest_sha},
        "source_vector_receipt": {"path": str(vector_receipt_path), "sha256": receipt_sha},
        "source_vector_digest_sidecar": {"path": str(vector_digest_path), "sha256": digest_sha,
            "global_start": global_start, "global_stop": global_stop,
            "subrange_sha256": hashlib.sha256(selected_digests.tobytes()).hexdigest()},
        "vector_shard": {"path": str(vector_path), "ordinal": shard_ordinal,
            "rows": source_rows, "dtype": vector_record["dtype"], "bytes": vst.st_size,
            "mtime_ns": vst.st_mtime_ns, "sha256": vector_record["sha256"]},
        "metadata_parquet": {"path": str(parquet_path), "rows": metadata_rows,
            "bytes": after.st_size, "inode": after.st_ino, "mtime_ns": after.st_mtime_ns,
            "metadata_sha256": hashlib.sha256(json.dumps(parquet.metadata.to_dict(),
                sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest(),
            "url_value_stream_sha256": stream.hexdigest()},
        "protected_external_family_keys": {"path": str(family_output_path), "dtype": "V16",
            "shape": [metadata_rows], "bytes": family_output_path.stat().st_size,
            "sha256": sha(family_output_path),
            "encoding": "BLAKE2b-128(exact UTF-8 str(url)); no normalization"},
        "protected_external_vector_digests": {"path": str(digest_output_path), "dtype": "V16",
            "shape": [source_rows], "bytes": digest_output_path.stat().st_size,
            "sha256": sha(digest_output_path),
            "encoding": "exact stored-row BLAKE2b-128 copied from the complete current-source digest sidecar"},
        "row_join": "none between metadata parquet and vector shard; vector shard is quarantined in full",
        "checks": {"source_vector_values_opened": False, "vector_digest_values_read": True,
            "metadata_url_values_read": True, "metadata_vector_row_alignment_asserted": False,
            "sealed_role_vectors_extracted_for_evaluation": False, "inference_or_scoring_performed": False,
            "test_outcomes_read": False},
        "extractor_code_sha256": sha(Path(__file__).resolve()),
        "seconds": time.monotonic() - started,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    temp = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    temp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temp, receipt_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--vector-receipt", type=Path, required=True)
    parser.add_argument("--vector-digests", type=Path, required=True)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--family-output", type=Path, required=True)
    parser.add_argument("--digest-output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--shard-ordinal", type=int, default=37)
    args = parser.parse_args()
    print(json.dumps(extract(manifest_path=args.manifest, vector_receipt_path=args.vector_receipt,
        vector_digest_path=args.vector_digests, parquet_path=args.parquet,
        family_output_path=args.family_output, digest_output_path=args.digest_output,
        receipt_path=args.receipt, shard_ordinal=args.shard_ordinal), indent=2))


if __name__ == "__main__":
    main()
