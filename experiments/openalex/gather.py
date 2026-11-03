"""Gather a shared, resumable candidate pool with bounded Parquet range reads.

24M uniform candidates support matched uniform/cluster-aware training subsets.
The existing 12M control and all evaluation IDs are preserved exactly. Only
selected fp16 vectors, titles, cohort metadata and text hashes are retained.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import shutil
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from prepare import (ROOT, REVISION, GIB, RangeFile, choose_rows, disk_guard,
                     sha256, write_json)

META_COLUMNS = ["title", "doi", "year", "type", "field", "subfield", "topic"]
READ_COLUMNS = ["row", "embedding", "text_hash", *META_COLUMNS]
DIMENSIONS = 768


def verify_files(directory, files):
    for name, info in files.items():
        if sha256(directory / name) != info["sha256"]:
            raise ValueError(f"Changed artifact: {directory / name}")


def project_bytes(root):
    # Logical size includes allocated-but-not-yet-written mmap rows.
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def pool(root, pool_rows=24_000_000):
    out = root / "candidate-pool"
    contract_path = out / "selection.json"
    if contract_path.exists():
        saved = json.loads(contract_path.read_text())
        if saved["revision"] != REVISION or saved["roles"]["pool"]["rows"] != pool_rows:
            raise ValueError("Changed candidate-pool size or source revision")
        if saved["control_selection_sha256"] != sha256(root / "selection/selection.json"):
            raise ValueError("Changed uniform-control selection")
        verify_files(out, saved["files"])
        return saved
    if out.exists():
        raise ValueError("Unreceipted candidate selection; inspect before replacing")
    control = json.loads((root / "selection/selection.json").read_text())
    if pool_rows < control["roles"]["train"]["rows"]:
        raise ValueError("Candidate pool must contain the full frozen uniform control")
    atlas = root / "supplied-atlas"
    atlas_receipt = json.loads((atlas / "complete.json").read_text())
    if atlas_receipt["revision"] != REVISION or control["revision"] != REVISION:
        raise ValueError("Revision mismatch")
    verify_files(atlas, {"flags.u8.npy": atlas_receipt["files"]["flags.u8.npy"]})
    for role, info in control["roles"].items():
        if sha256(root / "selection" / info["path"]) != info["sha256"]:
            raise ValueError(f"Changed control role: {role}")
    flags = np.load(atlas / "flags.u8.npy", mmap_mode="r")
    roles = choose_rows(flags, train_rows=pool_rows,
                        reference_rows=control["roles"]["reference"]["rows"],
                        query_rows=control["roles"]["query"]["rows"], seed=control["seed"])
    for role, info in control["roles"].items():
        original = np.load(root / "selection" / info["path"])
        if not np.array_equal(roles[role][:len(original)], original):
            raise ValueError(f"Pool extension changed frozen {role} IDs")
    n = sum(len(a) for a in roles.values())
    disk_guard(root, n * (DIMENSIONS * 2 + 20) + 3 * GIB)
    if project_bytes(root) + n * (DIMENSIONS * 2 + 20) + 3 * GIB > 80 * GIB:
        raise RuntimeError("Candidate pool exceeds initial 80 GiB project envelope")
    out.mkdir()
    ids = np.concatenate([roles["reference"], roles["query"], roles["train"]])
    np.save(out / "source_rows.u32.npy", ids)
    offset, role_spec = 0, {}
    for name, role in [("reference", "reference"), ("query", "query"), ("pool", "train")]:
        role_spec[name] = {"offset": offset, "rows": len(roles[role])}
        offset += len(roles[role])
    descriptor = {"schema": "openalex-candidate-pool-v1", "revision": REVISION,
                  "seed": control["seed"], "rows": n, "dimensions": DIMENSIONS,
                  "roles": role_spec, "population": control["population"],
                  "control_selection_sha256": sha256(root / "selection/selection.json"),
                  "atlas_receipt_sha256": sha256(atlas / "complete.json"),
                  "sampling": "uniform priority candidate pool; existing 12M control is its prefix; cluster-aware selections pending",
                  "evaluation_split": {"validation_query_offset": role_spec["query"]["offset"],
                                       "validation_rows": 5000,
                                       "test_query_offset": role_spec["query"]["offset"] + 5000,
                                       "test_rows": role_spec["query"]["rows"] - 5000},
                  "files": {"source_rows.u32.npy": {"sha256": sha256(out / "source_rows.u32.npy"),
                                                       "bytes": (out / "source_rows.u32.npy").stat().st_size}}}
    write_json(contract_path, descriptor)
    print(f"Frozen {pool_rows:,} candidate IDs; preserved 12M control and 260K evaluation IDs", flush=True)
    return descriptor


def group_selection(sorted_ids, order, group):
    left = np.searchsorted(sorted_ids, group["row_min"], side="left")
    right = np.searchsorted(sorted_ids, group["row_max"], side="right")
    return sorted_ids[left:right] - group["row_min"], order[left:right]


def decoded_vectors(table, local, group):
    rows = table["row"].to_numpy()
    if not np.array_equal(rows, np.arange(group["row_min"], group["row_max"] + 1)):
        raise ValueError("Actual source rows differ from pinned footer")
    column = table["embedding"].combine_chunks()
    if column.null_count or column.values.null_count or column.type.list_size != DIMENSIONS:
        raise ValueError("Missing or invalid embedding values")
    values = column.values.to_numpy(zero_copy_only=False).reshape(-1, DIMENSIONS)[local]
    if values.dtype != np.dtype("float16") or not np.isfinite(values).all():
        raise ValueError("Expected finite original float16 embeddings")
    norms = np.linalg.norm(values.astype(np.float32), axis=1)
    if np.any(norms == 0):
        raise ValueError("Zero source vectors")
    return values, norms


def gather(root, workers=4, pilot=False):
    start = time.monotonic()
    descriptor = pool(root)
    out = root / "candidate-pool"
    inventory = json.loads((root / "inventory.json").read_text())
    if inventory["revision"] != REVISION:
        raise ValueError("Inventory revision changed")
    contract = {"schema": "openalex-vector-gather-v1", "revision": REVISION,
                "selection_sha256": sha256(out / "selection.json"),
                "inventory_sha256": sha256(root / "inventory.json"),
                "dtype": "<f2", "dimensions": DIMENSIONS, "rows": descriptor["rows"],
                "metadata_columns": META_COLUMNS, "free_disk_floor_gib": 150,
                "project_budget_gib": 80}
    cp = out / "gather-contract.json"
    if cp.exists() and json.loads(cp.read_text()) != contract:
        raise ValueError("Cannot resume a changed gather contract")
    if (out / "complete.json").exists():
        saved = json.loads((out / "complete.json").read_text())
        verify_files(out, saved["files"])
        print("Candidate vectors already complete; hashes verified", flush=True)
        return saved
    if not cp.exists():
        if (out / "embeddings.f16.npy").exists() or (out / "text_hash.v16.npy").exists():
            raise ValueError("Unreceipted vector store")
        write_json(cp, contract)
    n = descriptor["rows"]
    spec = {"embeddings.f16.npy": ((n, DIMENSIONS), "<f2"), "text_hash.v16.npy": ((n,), "V16")}
    additional = sum(int(np.prod(shape)) * np.dtype(dtype).itemsize
                     for name, (shape, dtype) in spec.items() if not (out / name).exists())
    disk_guard(root, additional + 3 * GIB)
    if project_bytes(root) + additional + 3 * GIB > 80 * GIB:
        raise RuntimeError("Gather exceeds initial project storage envelope")
    arrays = {}
    for name, (shape, dtype) in spec.items():
        path = out / name
        a = (np.load(path, mmap_mode="r+") if path.exists()
             else np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape))
        if a.shape != shape or a.dtype != np.dtype(dtype):
            raise ValueError("Gather output shape/dtype mismatch")
        arrays[name] = a
    ids = np.load(out / "source_rows.u32.npy", mmap_mode="r")
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    if np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError("Duplicate candidate/evaluation IDs")
    receipts = out / "shards"
    metadata = out / "metadata"
    receipts.mkdir(exist_ok=True)
    metadata.mkdir(exist_ok=True)

    def process(item):
        key = hashlib.sha256(item["path"].encode()).hexdigest()[:20]
        rp, mp = receipts / (key + ".json"), metadata / (key + ".parquet")
        selections = [group_selection(sorted_ids, order, g) for g in item["groups"]]
        if rp.exists():
            saved = json.loads(rp.read_text())
            if saved["source_sha256"] != item["source_sha256"]:
                raise ValueError("Changed gathered source shard")
            for name, expected in saved["output_sha256"].items():
                digest = hashlib.sha256()
                for _, destinations in selections:
                    digest.update(arrays[name][destinations].tobytes())
                if digest.hexdigest() != expected:
                    raise ValueError(f"Changed resumed values: {name} in {item['path']}")
            if sha256(mp) != saved["metadata_sha256"]:
                raise ValueError("Changed resumed metadata")
            return {**saved, "resumed": True}
        disk_guard(root)
        tail = root / item["tail"]
        if sha256(tail) != item["tail_sha256"]:
            raise ValueError("Changed footer cache")
        digests = {name: hashlib.sha256() for name in arrays}
        tables, count, low, high = [], 0, float("inf"), 0.0
        shard_start = time.monotonic()
        with RangeFile(item["path"], item["size"], tail.read_bytes()) as remote:
            parquet = pq.ParquetFile(remote, pre_buffer=False)
            for g, (group, (local, destinations)) in enumerate(zip(item["groups"], selections)):
                if not len(destinations):
                    continue
                remote.prefetch_columns(parquet.metadata.row_group(g),
                                        ["embedding.list.element" if c == "embedding" else c for c in READ_COLUMNS])
                table = parquet.read_row_group(g, columns=READ_COLUMNS, use_threads=False)
                vectors, norms = decoded_vectors(table, local, group)
                selected = table.select(["row", "text_hash", *META_COLUMNS]).take(pa.array(local))
                if selected["text_hash"].null_count:
                    raise ValueError("Missing exact-text identity")
                hashes = np.frombuffer(b"".join(selected["text_hash"].to_pylist()), dtype="V16")
                for name, values in [("embeddings.f16.npy", vectors), ("text_hash.v16.npy", hashes)]:
                    arrays[name][destinations] = values
                    digests[name].update(values.tobytes())
                preview = selected.drop(["text_hash"]).append_column("store_row", pa.array(destinations.astype("<u4")))
                tables.append(preview)
                count += len(destinations)
                low, high = min(low, float(norms.min())), max(high, float(norms.max()))
            if not tables:
                raise ValueError("Unexpected empty shard in dense candidate pool")
            pq.write_table(pa.concat_tables(tables), mp.with_suffix(".tmp"), compression="zstd")
            mp.with_suffix(".tmp").replace(mp)
            for a in arrays.values():
                a.flush()
            saved = {"path": item["path"], "source_sha256": item["source_sha256"],
                     "rows": count, "http_bytes": remote.transferred,
                     "norm_min": low, "norm_max": high,
                     "wall_seconds": time.monotonic() - shard_start,
                     "metadata_file": str(mp.relative_to(out)), "metadata_sha256": sha256(mp),
                     "output_sha256": {name: h.hexdigest() for name, h in digests.items()}}
            write_json(rp, saved)
            return {**saved, "resumed": False}

    files = inventory["files"]
    if pilot:
        files = [files[i] for i in np.linspace(0, len(files) - 1, 3, dtype=int)]
    completed, new_bytes = [], 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(process, item) for item in files]
        try:
            for future in as_completed(futures):
                saved = future.result()
                completed.append(saved)
                if not saved["resumed"]:
                    new_bytes += saved["http_bytes"]
                progress = {"status": "running", "completed_shards": len(completed), "requested_shards": len(files),
                            "selected_rows": sum(x["rows"] for x in completed),
                            "new_http_bytes": new_bytes, "wall_seconds": time.monotonic() - start,
                            "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB,
                            "free_disk_gib": shutil.disk_usage(root).free / GIB,
                            "updated_utc": datetime.now(timezone.utc).isoformat()}
                write_json(out / "progress.json", progress)
                if pilot or len(completed) % 10 == 0 or len(completed) == len(files):
                    if project_bytes(root) > 80 * GIB:
                        raise RuntimeError("Project storage envelope exceeded")
                    print(json.dumps(progress), flush=True)
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    if pilot:
        result = {**progress, "status": "pilot_complete", "shards": completed,
                  "scope": "three source-file positions; transfer/RAM check, not a quality evaluation"}
        write_json(out / "pilot.json", result)
        return result
    if sum(x["rows"] for x in completed) != n:
        raise ValueError("Gathered population count differs from selection")
    result = {**contract, "status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(),
              "completed_shard_http_bytes": sum(x["http_bytes"] for x in completed),
              "last_invocation_wall_seconds": time.monotonic() - start,
              "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB,
              "norm_min": min(x["norm_min"] for x in completed), "norm_max": max(x["norm_max"] for x in completed),
              "files": {name: {"bytes": (out / name).stat().st_size, "sha256": sha256(out / name)} for name in spec},
              "metadata": "per-shard Parquet files bound by metadata_sha256 in shard receipts; titles, no abstracts",
              "training": "not fitted; cluster-aware selections pending"}
    write_json(out / "complete.json", result)
    write_json(out / "progress.json", {**progress, "status": "complete"})
    print(f"Complete: {n:,} vectors; selected source data retained, full source blocks discarded", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["select", "pilot", "run"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if args.command == "select":
        pool(args.root)
    else:
        gather(args.root, args.workers, pilot=args.command == "pilot")
