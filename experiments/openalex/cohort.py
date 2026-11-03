"""Compact the supplied atlas to the pinned deduplicated publication corpus.

Map row is a new dense ordinal; source_rows preserves the immutable source ID.
The original 203M-row acquisition remains an immutable source artifact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from prepare import ROOT, REVISION, GIB, disk_guard, sha256, write_json


def selected_blocks(flags, block_rows=1_000_000):
    """Search membership defines projection; retraction status remains metadata."""
    for start in range(0, len(flags), block_rows):
        local = np.flatnonzero(flags[start:start + block_rows] & 1)
        yield (local + start).astype("<u4")


def build(root):
    source = root / "supplied-atlas"
    receipt = json.loads((source / "complete.json").read_text())
    if receipt["revision"] != REVISION or receipt["status"] != "complete":
        raise ValueError("Source atlas is not complete at the pinned revision")
    out = root / "projection-cohort"
    out.mkdir(exist_ok=True)
    contract = {"schema": "openalex-projection-cohort-v1", "revision": REVISION,
                "source_atlas_receipt_sha256": sha256(source / "complete.json"),
                "source_rows": receipt["rows"], "rows": receipt["searchable"],
                "population": "in_search_index == true; known/unknown retractions retained as flags",
                "row_identity": "dense map row -> strictly ascending immutable source_rows.u32.npy",
                "training_population": "in_search_index and not known retracted",
                "provider_atlas_fit_overlap": "unknown"}
    if (out / "contract.json").exists():
        if json.loads((out / "contract.json").read_text()) != contract:
            raise ValueError("Changed cohort contract")
    else:
        write_json(out / "contract.json", contract)
    if (out / "complete.json").exists():
        saved = json.loads((out / "complete.json").read_text())
        for name, info in saved["files"].items():
            if sha256(out / name) != info["sha256"]:
                raise ValueError(f"Changed cohort output: {name}")
        print(f"Verified completed {contract['rows']:,}-work projection cohort", flush=True)
        return saved
    for name, info in receipt["files"].items():
        if sha256(source / name) != info["sha256"]:
            raise ValueError(f"Changed source artifact: {name}")
    n = contract["rows"]
    disk_guard(root, n * 21 + GIB)
    arrays = {name: np.load(source / name, mmap_mode="r") for name in receipt["files"]}
    spec = {"source_rows.u32.npy": ((n,), "<u4"), "coordinates.f32.npy": ((n, 2), "<f4"),
            "work_ids.u64.npy": ((n,), "<u8"), "flags.u8.npy": ((n,), "u1")}
    # Rebuild an interrupted compact copy; source and contract remain immutable.
    outputs = {name: np.lib.format.open_memmap(out / name, mode="w+", dtype=dtype, shape=shape)
               for name, (shape, dtype) in spec.items()}
    cursor = 0
    for rows in selected_blocks(arrays["flags.u8.npy"]):
        disk_guard(root)
        stop = cursor + len(rows)
        outputs["source_rows.u32.npy"][cursor:stop] = rows
        for name, a in arrays.items():
            outputs[name][cursor:stop] = a[rows]
        cursor = stop
    if cursor != n:
        raise ValueError("Projection membership differs from publisher count")
    for a in outputs.values():
        a.flush()
    result = {**contract, "status": "complete",
              "known_retracted": int(np.count_nonzero(outputs["flags.u8.npy"] & 2)),
              "retraction_unknown": int(np.count_nonzero(outputs["flags.u8.npy"] & 4)),
              "all_six_coordinate_gib": n * (2 + 3) * 4 * 3 / GIB,
              "files": {name: {"bytes": (out / name).stat().st_size, "sha256": sha256(out / name)}
                        for name in spec}}
    write_json(out / "complete.json", result)
    print(f"Compacted supplied atlas to {n:,} works; six future coordinate arrays {result['all_six_coordinate_gib']:.3f} GiB", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    build(parser.parse_args().root)
