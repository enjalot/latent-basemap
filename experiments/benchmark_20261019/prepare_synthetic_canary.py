"""Create the immutable 4096x768 synthetic source substrate for GPU canaries."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} OUTPUT_DIR", file=sys.stderr)
        return 2
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261019)
    source = rng.standard_normal((4096, 768)).astype(np.float16)
    source_path = out / "source.fp16.npy"
    ids_path = out / "source_ids.int64.npy"
    np.save(source_path, source, allow_pickle=False)
    ids = np.arange(len(source), dtype=np.int64)
    np.save(ids_path, ids, allow_pickle=False)
    manifest = {
        "schema": "synthetic-basemap-canary-source-v1",
        "synthetic_only": True,
        "seed": 20261019,
        "rows": len(source),
        "dimensions": source.shape[1],
        "dtype": str(source.dtype),
        "source_vectors": {"path": str(source_path), "sha256": sha(source_path),
                           "bytes": source_path.stat().st_size},
        "source_ids": {"path": str(ids_path), "sha256": sha(ids_path),
                       "bytes": ids_path.stat().st_size,
                       "ordered": True, "identity": "synthetic-row-index"},
    }
    manifest_path = out / "source_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "complete", "manifest": str(manifest_path),
                      "source_sha256": manifest["source_vectors"]["sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
