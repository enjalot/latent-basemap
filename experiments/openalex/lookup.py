"""Build a shared, ranged OpenAlex W-ID -> source-row lookup; no vector index."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from prepare import ROOT, REVISION, GIB, disk_guard, sha256, write_json

RECORD = np.dtype([("work_id", "<u8"), ("row", "<u4")])
PAGE = np.dtype([("first_work_id", "<u8"), ("offset", "<u4"), ("count", "<u4")])
PAGE_ROWS = 4096


def build(root, cohort=False):
    atlas = root / ("projection-cohort" if cohort else "supplied-atlas")
    receipt = json.loads((atlas / "complete.json").read_text())
    if receipt["revision"] != REVISION:
        raise ValueError("Wrong atlas revision")
    source = atlas / "work_ids.u64.npy"
    if sha256(source) != receipt["files"][source.name]["sha256"]:
        raise ValueError("Changed work ID file")
    out = (atlas if cohort else root) / "work-lookup"
    if out.exists():
        raise ValueError("Lookup output already exists; keep immutable")
    ids = np.load(source, mmap_mode="r")
    if len(ids) > np.iinfo(np.uint32).max:
        raise ValueError("Row ID width overflow")
    disk_guard(root, len(ids) * 12 + GIB)
    print(f"Sorting {len(ids):,} work IDs; bounded host memory, no GPU", flush=True)
    order = np.argsort(ids, kind="stable")
    out.mkdir()
    packed = np.memmap(out / "work_to_row.bin", mode="w+", dtype=RECORD, shape=(len(ids),))
    previous = 0
    for start in range(0, len(ids), 1_000_000):
        rows = order[start:start + 1_000_000]
        keys = ids[rows]
        if int(keys[0]) <= previous or np.any(keys[1:] <= keys[:-1]):
            raise ValueError("Duplicate or invalid source work IDs")
        packed["work_id"][start:start + len(rows)] = keys
        packed["row"][start:start + len(rows)] = rows.astype("<u4")
        previous = int(keys[-1])
    packed.flush()
    directory = np.zeros((len(ids) + PAGE_ROWS - 1) // PAGE_ROWS, dtype=PAGE)
    offsets = np.arange(len(directory), dtype=np.uint32) * PAGE_ROWS
    directory["first_work_id"] = packed["work_id"][offsets]
    directory["offset"] = offsets
    directory["count"] = np.minimum(PAGE_ROWS, len(ids) - offsets)
    directory.tofile(out / "directory.bin")
    write_json(out / "lookup.json", {"schema": "openalex-work-lookup-v1", "revision": REVISION,
        "source_atlas_receipt_sha256": sha256(atlas / "complete.json"), "rows": len(ids),
        "record_bytes": RECORD.itemsize,
        "record": "little endian uint64 W-number then uint32 row; unpadded",
        "row_space": "projection-cohort map row" if cohort else "original source row",
        "directory_record_bytes": PAGE.itemsize,
        "directory_record": "little endian uint64 first W-number, uint32 record offset, uint32 count",
        "page_rows": PAGE_ROWS, "pages": len(directory),
        "browser": "load directory; each page <=48 KiB; use BigInt for uint64; never fetch whole work_to_row.bin",
        "files": {name: {"bytes": (out / name).stat().st_size, "sha256": sha256(out / name)}
                  for name in ["work_to_row.bin", "directory.bin"]}})
    print(f"Work-ID lookup complete: {len(directory):,} pages", flush=True)


def resolve(directory, packed, work_ids):
    result = []
    for work_id in work_ids:
        if not isinstance(work_id, str) or not work_id.startswith("W") or not work_id[1:].isdigit():
            raise ValueError("Invalid work ID")
        value = int(work_id[1:])
        if not 0 < value <= np.iinfo(np.uint64).max:
            raise ValueError("Invalid work ID range")
        key = np.uint64(value)
        page_id = int(np.searchsorted(directory["first_work_id"], key, side="right")) - 1
        if page_id < 0:
            result.append(None)
            continue
        page = directory[page_id]
        offset, count = int(page["offset"]), int(page["count"])
        block = packed[offset:offset + count]
        position = int(np.searchsorted(block["work_id"], key))
        result.append(int(block["row"][position]) if position < count and block["work_id"][position] == key else None)
    return result


def probe(root, cohort=False):
    atlas = root / ("projection-cohort" if cohort else "supplied-atlas")
    out = (atlas if cohort else root) / "work-lookup"
    descriptor = json.loads((out / "lookup.json").read_text())
    if descriptor["revision"] != REVISION:
        raise ValueError("Wrong lookup revision")
    directory = np.fromfile(out / "directory.bin", dtype=PAGE)
    packed = np.memmap(out / "work_to_row.bin", mode="r", dtype=RECORD)
    original = np.load(atlas / "work_ids.u64.npy", mmap_mode="r")
    xy = np.load(atlas / "coordinates.f32.npy", mmap_mode="r")
    rng = np.random.default_rng(42)
    ids = rng.integers(0, len(original), size=10000)
    found = resolve(directory, packed, [f"W{original[i]}" for i in ids])
    if not np.array_equal(found, ids):
        raise ValueError("Roundtrip row identity failure")
    reply = json.loads((root / "search-probe/search.json").read_text())
    rows = resolve(directory, packed, [p["id"] for p in reply["results"]])
    report = {"random_identity_roundtrips": len(ids), "row_space": descriptor.get("row_space", "original source row"),
        "search_results": [{"work_id": p["id"], "row": row, "title": p["title"],
                            "supplied_atlas_xy": xy[row].tolist() if row is not None else None}
                           for p, row in zip(reply["results"], rows)],
        "note": "Joining frozen supplied 2D atlas, not coordinates for any trained head; missing works stay outside-map hits"}
    write_json(out / "probe.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "probe"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cohort", action="store_true", help="Use deduplicated projection cohort and its dense map rows")
    args = parser.parse_args()
    (build if args.command == "build" else probe)(args.root, args.cohort)
