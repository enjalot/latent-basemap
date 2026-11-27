"""Audit frozen identities and effective-vector duplicate families before fits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from prepare import ROOT, REVISION, GIB, disk_guard, sha256, write_json


def family_report(hashes, roles):
    values, inverse, counts = np.unique(hashes, return_inverse=True, return_counts=True)
    membership = np.zeros(len(values), dtype="u1")
    bits = {"reference": 1, "query": 2, "pool": 4}
    for name, bit in bits.items():
        role = roles[name]
        np.bitwise_or.at(membership, inverse[role["offset"]:role["offset"] + role["rows"]], bit)
    return {"unique_families": len(values), "duplicate_families": int(np.count_nonzero(counts > 1)),
            "rows_in_duplicate_families": int(counts[counts > 1].sum()),
            "largest_family": int(counts.max()),
            "reference_query_overlap_families": int(np.count_nonzero((membership & 3) == 3)),
            "evaluation_pool_overlap_families": int(np.count_nonzero(((membership & 3) != 0) & ((membership & 4) != 0)))}


def run(root):
    started = time.monotonic()
    out = root / "candidate-pool"
    complete = json.loads((out / "complete.json").read_text())
    selection = json.loads((out / "selection.json").read_text())
    if complete["status"] != "complete" or complete["revision"] != REVISION:
        raise ValueError("Source gather is not complete at pinned revision")
    binding = {"complete_sha256": sha256(out / "complete.json"),
               "selection_sha256": sha256(out / "selection.json")}
    if (out / "identity-audit.json").exists():
        saved = json.loads((out / "identity-audit.json").read_text())
        if any(saved[k] != v for k, v in binding.items()):
            raise ValueError("Changed audited pool")
        if sha256(out / "embedding_hash.v16.npy") != saved["embedding_hash_sha256"]:
            raise ValueError("Changed effective-identity hashes")
        return saved
    if complete["selection_sha256"] != binding["selection_sha256"]:
        raise ValueError("Changed gather selection")
    for name, info in {**complete["files"], **selection["files"]}.items():
        if sha256(out / name) != info["sha256"]:
            raise ValueError(f"Changed candidate artifact: {name}")
    ids = np.load(out / "source_rows.u32.npy", mmap_mode="r")
    ordered = np.sort(ids)
    if np.any(ordered[1:] == ordered[:-1]):
        raise ValueError("Candidate/evaluation IDs overlap")
    flags = np.load(root / "supplied-atlas/flags.u8.npy", mmap_mode="r")
    for start in range(0, len(ids), 1_000_000):
        if np.any((flags[ids[start:start + 1_000_000]] & 3) != 1):
            raise ValueError("Ineligible candidate/evaluation row")
    text = np.load(out / "text_hash.v16.npy", mmap_mode="r")
    text_report = family_report(text, selection["roles"])
    disk_guard(root, len(ids) * 16 + GIB)
    path = out / "embedding_hash.v16.npy"
    vectors = np.load(out / "embeddings.f16.npy", mmap_mode="r")
    encoded = np.lib.format.open_memmap(path, mode="w+", dtype="V16", shape=(len(ids),))
    for start in range(0, len(ids), 100_000):
        block = vectors[start:start + 100_000]
        payload = b"".join(hashlib.blake2b(memoryview(row), digest_size=16).digest() for row in block)
        encoded[start:start + len(block)] = np.frombuffer(payload, dtype="V16")
        if start % 2_000_000 == 0:
            disk_guard(root)
            print(f"Effective embedding identities {start:,}/{len(ids):,}", flush=True)
    encoded.flush()
    effective_report = family_report(encoded, selection["roles"])
    overlaps = any(r["evaluation_pool_overlap_families"] or r["reference_query_overlap_families"]
                   for r in [text_report, effective_report])
    result = {"schema": "openalex-candidate-identity-audit-v1", **binding,
              "status": "family_overlap_requires_selection_revision" if overlaps else "passed",
              "all_rows_unique_and_eligible": True, "rows": len(ids), "text_hash": text_report,
              "embedding_hash": effective_report, "embedding_hash_sha256": sha256(path),
              "embedding_identity": "BLAKE2b128 of original little-endian fp16 vector bytes; exact equality, not near-duplicate detection",
              "wall_seconds": time.monotonic() - started,
              "policy": "Any cross-role exact text/vector family overlap stops automatic discovery/fits until a new family-disjoint selection is frozen; original IDs remain unchanged"}
    write_json(out / "identity-audit.json", result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    result = run(parser.parse_args().root)
    raise SystemExit(0 if result["status"] == "passed" else 2)
