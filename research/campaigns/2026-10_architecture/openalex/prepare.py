"""Bounded, revision-pinned OpenAlex metadata and supplied-atlas acquisition.

Uses HTTP ranges directly: no HF/Datasets cache and no embedding downloads.
The supplied atlas is a comparison, never a training target for our heads.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import time
from urllib.parse import urljoin

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

REPO = "maximerivest/openalex-denseon-embeddings"
REVISION = "1f8903dca4664006d6c9ed633a4a017918ddf0c2"
ROOT = Path("/data/openalex-denseon/20261012T073823Z")
GIB = 2**30
BASELINE_COLUMNS = ["row", "openalex_id", "atlas_x", "atlas_y", "in_search_index", "is_retracted"]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def disk_guard(root, additional=0, reserve_gib=150):
    free = shutil.disk_usage(root).free
    if free < additional + reserve_gib * GIB:
        raise RuntimeError(f"Disk floor: {free / GIB:.2f} GiB free; "
                           f"need {additional / GIB:.2f} GiB plus {reserve_gib} GiB reserve")
    return free


def source_url(path):
    return f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path}"


def wait_for_retry(response, attempt):
    value = response.headers.get("Retry-After")
    delay = max(1, int(value)) if value and value.isdigit() else 2**attempt
    deadline = time.monotonic() + delay
    while time.monotonic() < deadline:
        time.sleep(min(30, deadline - time.monotonic()))


def resolve_cdn(session, url):
    # Resolve ONCE per shard, without Range, so the signed URL is reusable for
    # all column chunks. Sending every range through HF exhausts resolver quota.
    for attempt in range(4):
        r = session.head(url, allow_redirects=False, timeout=(15, 45))
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            wait_for_retry(r, attempt)
            continue
        r.raise_for_status()
        target = urljoin(url, r.headers.get("Location", url))
        if not target.startswith("https://"):
            raise ValueError("Unexpected non-HTTPS CDN redirect")
        return target
    raise RuntimeError("CDN resolution retries exhausted")


def get_range(session, url, start, end, size):
    """Read an inclusive range, refusing servers that silently send whole files."""
    if not 0 <= start <= end < size or end - start + 1 > 128 * 2**20:
        raise ValueError("Invalid or unbounded byte range")
    for attempt in range(4):
        try:
            with session.get(url, headers={"Range": f"bytes={start}-{end}",
                                          "Accept-Encoding": "identity"},
                             stream=True, timeout=(15, 45)) as r:
                if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    wait_for_retry(r, attempt)
                    continue
                r.raise_for_status()
                if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise RuntimeError("Server did not honor the exact byte range")
                expected = end - start + 1
                chunks, received = [], 0
                for chunk in r.iter_content(2**20):
                    received += len(chunk)
                    if received > expected:
                        raise RuntimeError("Oversized byte-range response")
                    chunks.append(chunk)
                if received != expected:
                    raise RuntimeError("Truncated byte-range response")
                return b"".join(chunks)
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Range retries exhausted")


class RangeFile(io.RawIOBase):
    def __init__(self, path, size, tail):
        super().__init__()
        self.url, self.size, self.tail = source_url(path), size, tail
        self.pos, self.transferred = 0, 0
        self.session = requests.Session()
        self.url = resolve_cdn(self.session, self.url)
        self.ranges = []

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset if whence == 2 else -1
        if pos < 0:
            raise ValueError("Invalid seek")
        self.pos = pos
        return pos

    def read(self, n=-1):
        n = max(0, self.size - self.pos) if n < 0 else min(n, max(0, self.size - self.pos))
        if n == 0:
            return b""
        start = self.pos
        cached = next((data[start - lo:start - lo + n] for lo, hi, data in self.ranges
                       if lo <= start and start + n <= hi), None)
        if cached is not None:
            data = cached
        elif start >= self.size - len(self.tail):
            data = self.tail[start - (self.size - len(self.tail)):start - (self.size - len(self.tail)) + n]
        else:
            data = get_range(self.session, self.url, start, start + n - 1, self.size)
            self.transferred += len(data)
        self.pos += len(data)
        return data

    def prefetch_columns(self, group, columns):
        spans = []
        for j in range(group.num_columns):
            col = group.column(j)
            if col.path_in_schema not in columns:
                continue
            start = min(v for v in (col.dictionary_page_offset, col.data_page_offset) if v is not None and v >= 0)
            end = start + col.total_compressed_size
            if spans and start - spans[-1][1] <= 65536:
                spans[-1][1] = end
            else:
                spans.append([start, end])
        self.ranges = []
        for start, end in spans:
            data = get_range(self.session, self.url, start, end - 1, self.size)
            self.transferred += len(data)
            self.ranges.append((start, end, data))

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

    def close(self):
        self.session.close()
        super().close()


def inspect_file(item, root):
    key = hashlib.sha256(item["path"].encode()).hexdigest()[:20]
    cached = root / "footers" / (key + ".json")
    tail_path = cached.with_suffix(".bin")
    if cached.exists():
        result = json.loads(cached.read_text())
        if result["revision"] != REVISION or result["size"] != item["size"]:
            raise ValueError("Stale footer cache")
        if sha256(tail_path) != result["tail_sha256"]:
            raise ValueError("Corrupt footer cache")
        return result
    size = item["size"]
    with requests.Session() as session:
        tail = get_range(session, source_url(item["path"]), max(0, size - 65536), size - 1, size)
        if tail[-4:] != b"PAR1":
            raise ValueError("Not Parquet")
        length = struct.unpack("<I", tail[-8:-4])[0]
        if length + 8 > len(tail):
            tail = get_range(session, source_url(item["path"]), size - length - 8, size - 1, size)
    metadata = pq.read_metadata(io.BytesIO(b"PAR1" + tail[-length - 8:]))
    schema = metadata.schema.to_arrow_schema()
    if not pa.types.is_fixed_size_list(schema.field("embedding").type) or schema.field("embedding").type.list_size != 768:
        raise ValueError("Unexpected embedding schema")
    columns, groups = Counter(), []
    for i in range(metadata.num_row_groups):
        group = metadata.row_group(i)
        for j in range(group.num_columns):
            col = group.column(j)
            columns[col.path_in_schema] += col.total_compressed_size
        stat = group.column(schema.get_field_index("row")).statistics
        if stat is None or stat.max - stat.min + 1 != group.num_rows:
            raise ValueError("Row IDs lack a contiguous range; use an explicit membership audit")
        groups.append({"rows": group.num_rows, "row_min": stat.min, "row_max": stat.max})
    tail_path.parent.mkdir(parents=True, exist_ok=True)
    tail_path.write_bytes(tail)
    result = {"path": item["path"], "size": size, "source_sha256": item.get("lfs", {}).get("oid"),
              "revision": REVISION, "rows": metadata.num_rows, "groups": groups,
              "columns_compressed_bytes": dict(columns), "tail": str(tail_path.relative_to(root)),
              "tail_sha256": sha256(tail_path),
              "metadata": {k.decode(): v.decode() for k, v in (schema.metadata or {}).items()}}
    write_json(cached, result)
    return result


def check_partition(intervals, rows):
    cursor = 0
    for lower, upper in sorted(intervals):
        if lower != cursor or upper < lower:
            raise ValueError(f"Row gap or overlap: expected {cursor}, got {lower}:{upper}")
        cursor = upper + 1
    if cursor != rows:
        raise ValueError(f"Row coverage {cursor} != {rows}")


def inventory(root, workers=4):
    root.mkdir(parents=True, exist_ok=True)
    disk_guard(root, GIB)
    with requests.Session() as session:
        r = session.get(source_url("export.json"), timeout=45)
        r.raise_for_status()
        export = r.json()
        write_json(root / "export.json", export)
        r = session.get(f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}",
                        params={"recursive": "true", "limit": 1000}, timeout=45)
        r.raise_for_status()
        if r.links.get("next"):
            raise ValueError("Inventory has another page; refusing incomplete scan")
        files = [f for f in r.json() if f["path"].endswith(".parquet")]
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(inspect_file, f, root) for f in files]
        for future in as_completed(futures):
            records.append(future.result())
            if len(records) % 25 == 0:
                print(f"Inspected {len(records)}/{len(files)} Parquet footers", flush=True)
    records.sort(key=lambda f: f["path"])
    n = sum(f["rows"] for f in records)
    check_partition([(g["row_min"], g["row_max"]) for f in records for g in f["groups"]], n)
    if n != export["rows"] or len(files) != export["files"] or sum(f["size"] for f in records) != export["bytes"]:
        raise ValueError("Export totals disagree with Parquet inventory")
    cols = Counter()
    for f in records:
        cols.update(f["columns_compressed_bytes"])
        if f["metadata"].get("embedding_model") != export["embedding"]["model"] or f["metadata"].get("model_revision") != export["embedding"]["revision"]:
            raise ValueError("Mixed embedding models")
        if f["metadata"].get("atlas") != export["atlas"]:
            raise ValueError("Mixed supplied atlas versions")
    manifest = {"schema": "openalex-inventory-v1", "repo": REPO, "revision": REVISION,
                "observed_utc": datetime.now(timezone.utc).isoformat(), "rows": n,
                "searchable": export["searchable"], "atlas": export["atlas"],
                "bytes": export["bytes"], "columns_compressed_bytes": dict(cols), "files": records}
    write_json(root / "inventory.json", manifest)
    print(json.dumps({"rows": n, "parquet_gib": export["bytes"] / GIB,
                      "columns_gib": {k: round(v / GIB, 4) for k, v in cols.items()},
                      "baseline_download_gib": sum(cols[k] for k in BASELINE_COLUMNS) / GIB,
                      "baseline_outputs_gib": n * 17 / GIB}, indent=2), flush=True)
    return manifest


def validate_rows(table, group):
    if any(table[name].null_count for name in table.column_names if name != "is_retracted"):
        raise ValueError("Null required baseline value")
    rows = table["row"].to_numpy()
    if len(rows) != group["rows"] or not np.array_equal(rows, np.arange(group["row_min"], group["row_max"] + 1)):
        raise ValueError("Source row identity differs from footer")
    xy = np.column_stack((table["atlas_x"].to_numpy(), table["atlas_y"].to_numpy())).astype("<f4")
    if not np.isfinite(xy).all() or (xy < 0).any() or (xy > 1).any():
        raise ValueError("Invalid supplied atlas coordinates")
    ids = table["openalex_id"]
    if not pc.all(pc.match_substring_regex(ids, r"^W[1-9][0-9]{0,18}$")).as_py():
        raise ValueError("Invalid OpenAlex work identifier")
    work_ids = pc.cast(pc.utf8_slice_codeunits(ids, 1), pa.uint64()).to_numpy()
    return rows, xy, work_ids


def baseline(root, workers=4):
    manifest = json.loads((root / "inventory.json").read_text())
    if manifest["revision"] != REVISION:
        raise ValueError("Revision mismatch")
    out = root / "supplied-atlas"
    out.mkdir(exist_ok=True)
    if (out / "complete.json").exists():
        print("Supplied atlas already complete; checking artifact hashes", flush=True)
        for name, info in json.loads((out / "complete.json").read_text())["files"].items():
            if sha256(out / name) != info["sha256"]:
                raise ValueError(f"Changed baseline file: {name}")
        return
    n = manifest["rows"]
    disk_guard(root, n * 17)
    spec = {"coordinates.f32.npy": ((n, 2), "<f4"), "work_ids.u64.npy": ((n,), "<u8"),
            "flags.u8.npy": ((n,), "u1")}
    contract = {"revision": REVISION, "inventory_sha256": sha256(root / "inventory.json"),
                "rows": n, "atlas": manifest["atlas"],
                "flags": "bit0=in_search_index; bit1=is_retracted; bit2=retraction_unknown"}
    contract_path = out / "contract.json"
    if contract_path.exists():
        if json.loads(contract_path.read_text()) != contract:
            raise ValueError("Cannot resume with changed source contract")
    else:
        if any((out / name).exists() for name in spec):
            raise ValueError("Unreceipted output files")
        write_json(contract_path, contract)
    arrays = {}
    for name, (shape, dtype) in spec.items():
        path = out / name
        a = np.lib.format.open_memmap(path, mode="r+" if path.exists() else "w+", dtype=dtype, shape=shape)
        if a.shape != shape or a.dtype != np.dtype(dtype):
            raise ValueError("Output array shape/dtype mismatch")
        arrays[name] = a
    receipts = out / "shards"
    receipts.mkdir(exist_ok=True)
    start = time.monotonic()
    def download(item):
        receipt = receipts / (hashlib.sha256(item["path"].encode()).hexdigest()[:20] + ".json")
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved["source_sha256"] != item["source_sha256"]:
                raise ValueError("Changed source shard")
            # Verify persisted values before accepting a resumed shard.
            for name, expected in saved["output_sha256"].items():
                h = hashlib.sha256()
                for group in item["groups"]:
                    h.update(arrays[name][group["row_min"]:group["row_max"] + 1].tobytes())
                if h.hexdigest() != expected:
                    raise ValueError(f"Changed resumed shard in {name}")
            return item["rows"]
        disk_guard(root)
        hashes = {name: hashlib.sha256() for name in spec}
        with RangeFile(item["path"], item["size"], (root / item["tail"]).read_bytes()) as remote:
            parquet = pq.ParquetFile(remote, pre_buffer=False)
            for g, group in enumerate(item["groups"]):
                remote.prefetch_columns(parquet.metadata.row_group(g), BASELINE_COLUMNS)
                table = parquet.read_row_group(g, columns=BASELINE_COLUMNS, use_threads=False)
                rows, xy, work_ids = validate_rows(table, group)
                flags = (table["in_search_index"].to_numpy().astype("u1")
                         | (pc.fill_null(table["is_retracted"], False).to_numpy().astype("u1") << 1)
                         | (pc.is_null(table["is_retracted"]).to_numpy().astype("u1") << 2))
                data = {"coordinates.f32.npy": xy, "work_ids.u64.npy": work_ids, "flags.u8.npy": flags}
                for name, values in data.items():
                    arrays[name][rows] = values
                    hashes[name].update(values.tobytes())
            for a in arrays.values():
                a.flush()
            write_json(receipt, {"path": item["path"], "source_sha256": item["source_sha256"],
                                 "rows": item["rows"], "http_bytes": remote.transferred,
                                 "output_sha256": {name: h.hexdigest() for name, h in hashes.items()}})
        return item["rows"]

    # Source intervals were verified disjoint before these concurrent mmap writes.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download, item) for item in manifest["files"]]
        try:
            done_rows = 0
            for i, future in enumerate(as_completed(futures)):
                done_rows += future.result()
                if (i + 1) % 10 == 0 or i + 1 == len(futures):
                    print(f"Atlas {i + 1}/{len(futures)} shards, {done_rows:,} rows; {time.monotonic() - start:.1f}s; "
                          f"disk free {shutil.disk_usage(root).free / GIB:.1f} GiB", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    check_partition([(g["row_min"], g["row_max"]) for f in manifest["files"] for g in f["groups"]], n)
    searchable = eligible = retracted = unknown = 0
    flags = arrays["flags.u8.npy"]
    for offset in range(0, n, 1_000_000):
        block = flags[offset:offset + 1_000_000]
        searchable += int(np.count_nonzero(block & 1))
        eligible += int(np.count_nonzero((block & 3) == 1))
        retracted += int(np.count_nonzero(block & 2))
        unknown += int(np.count_nonzero(block & 4))
    if searchable != manifest["searchable"]:
        raise ValueError("Search-index membership count differs from export")
    write_json(out / "complete.json", {**contract, "status": "complete", "searchable": searchable,
               "eligible_not_known_retracted": eligible, "retracted": retracted, "retraction_unknown": unknown,
               "completed_utc": datetime.now(timezone.utc).isoformat(),
               "coordinates": "Original atlas_x, atlas_y float32 bits; array index is source row, NOT Parquet iteration order",
               "training_overlap": "Provider reference membership unavailable; do not claim the supplied atlas held out our queries",
               "files": {name: {"bytes": (out / name).stat().st_size, "sha256": sha256(out / name)} for name in spec}})
    print(f"Supplied 2D atlas complete: {n:,} rows, {eligible:,} eligible publications not known retracted", flush=True)


def priorities(rows, seed):
    """SplitMix64 permutation: deterministic priorities independent of shard order."""
    x = np.asarray(rows, dtype=np.uint64) + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def choose_rows(flags, train_rows=12_000_000, reference_rows=250_000, query_rows=10_000, seed=20261014):
    total = train_rows + reference_rows + query_rows
    if total < 1 or min(train_rows, reference_rows, query_rows) < 0:
        raise ValueError("Invalid role sizes")
    eligible = sum(int(np.count_nonzero((flags[i:i + 1_000_000] & 3) == 1))
                   for i in range(0, len(flags), 1_000_000))
    if total > eligible:
        raise ValueError("Not enough eligible rows")
    # Oversample cheaply, then take EXACTLY the lowest priorities. If the initial
    # threshold underfills, deterministically expand it rather than change seed.
    fraction = min(1.0, total * 1.2 / eligible)
    while True:
        candidate_rows, candidate_keys = [], []
        for start in range(0, len(flags), 1_000_000):
            rows = np.arange(start, min(start + 1_000_000, len(flags)), dtype=np.uint32)
            keys = priorities(rows, seed)
            keep = (flags[start:start + len(rows)] & 3) == 1
            if fraction < 1:
                keep &= keys < np.uint64(int(fraction * 2**64))
            candidate_rows.append(rows[keep])
            candidate_keys.append(keys[keep])
        ids, keys = np.concatenate(candidate_rows), np.concatenate(candidate_keys)
        if len(ids) >= total:
            order = np.argsort(keys, kind="stable")[:total]
            selected = ids[order]
            return {"reference": selected[:reference_rows],
                    "query": selected[reference_rows:reference_rows + query_rows],
                    "train": selected[reference_rows + query_rows:]}
        fraction = min(1.0, fraction * 1.5)


def select(root):
    atlas = root / "supplied-atlas"
    receipt = json.loads((atlas / "complete.json").read_text())
    flags_path = atlas / "flags.u8.npy"
    if sha256(flags_path) != receipt["files"]["flags.u8.npy"]["sha256"]:
        raise ValueError("Changed selection flags")
    out = root / "selection"
    if out.exists():
        raise ValueError("Selection already exists; keep the frozen role IDs")
    disk_guard(root, GIB)
    flags = np.load(flags_path, mmap_mode="r")
    roles = choose_rows(flags)
    out.mkdir()
    for role, rows in roles.items():
        np.save(out / f"{role}_rows.u32.npy", rows)
    write_json(out / "selection.json", {"schema": "openalex-nested-selection-v1", "revision": REVISION,
        "seed": 20261014, "population": "in_search_index and not known retracted; unknown retraction retained and flagged",
        "sampling": "uniform deterministic SplitMix64 priority over source row IDs; no year-sorted prefix",
        "duplicate_policy": "provider in_search_index keeps one publication per identical title+abstract",
        "atlas_receipt_sha256": sha256(atlas / "complete.json"),
        "roles": {role: {"rows": len(rows), "path": f"{role}_rows.u32.npy",
                          "sha256": sha256(out / f"{role}_rows.u32.npy")} for role, rows in roles.items()},
        "training_rungs": {str(n): {"path": "train_rows.u32.npy", "offset_rows": 0, "rows": n}
                           for n in [2_000_000, 4_000_000, 12_000_000]},
        "source_vectors": "not acquired by this command",
        "provider_atlas_fit_overlap": "unknown; our reference/query IDs excluded from all our training rungs"})
    print("Frozen 12M training IDs (nested 2M/4M prefixes), disjoint 250K references and 10K queries", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["inventory", "baseline", "select"])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = p.parse_args()
    if args.command == "inventory":
        inventory(args.root, args.workers)
    elif args.command == "baseline":
        baseline(args.root, args.workers)
    else:
        select(args.root)


if __name__ == "__main__":
    main()
