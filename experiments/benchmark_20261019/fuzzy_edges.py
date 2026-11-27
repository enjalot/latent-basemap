"""Convert a qualified k=15 cosine graph to the established UMAP fuzzy edge list."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from methods import umap_source_identity  # noqa: E402


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, value: object) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def run(spec_path: str) -> dict:
    started = time.monotonic()
    spec_file = Path(spec_path).resolve()
    spec = json.loads(spec_file.read_text())
    out = Path(spec["output_dir"]).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / "fuzzy_receipt.json"
    try:
        graph_dir = Path(spec["graph_dir"]).resolve()
        graph_receipt_path = graph_dir / "graph_receipt.json"
        graph_receipt = json.loads(graph_receipt_path.read_text())
        if graph_receipt.get("status") != "complete":
            raise ValueError("passing source graph receipt required")
        indices_path = graph_dir / "knn_indices.npy"
        distances_path = graph_dir / "knn_cosine_distances.npy"
        if sha(indices_path) != graph_receipt["artifacts"]["knn_indices.npy"]["sha256"]:
            raise ValueError("source graph IDs changed after qualification")
        if sha(distances_path) != graph_receipt["artifacts"]["knn_cosine_distances.npy"]["sha256"]:
            raise ValueError("source graph distances changed after qualification")
        indices = np.load(indices_path, mmap_mode="r", allow_pickle=False)
        distances = np.load(distances_path, mmap_mode="r", allow_pickle=False)
        n = len(indices)
        if indices.shape != (n, 15) or distances.shape != (n, 15):
            raise ValueError("source graph must contain exactly 15 non-self neighbors")
        if np.any(indices == np.arange(n)[:, None]) or np.any(~np.isfinite(distances)):
            raise ValueError("invalid self or nonfinite source graph entries")
        if np.any(np.diff(distances, axis=1) < -2e-6):
            raise ValueError("source graph distances must be sorted")

        from umap.umap_ import fuzzy_simplicial_set
        import umap
        ids = np.arange(n, dtype=np.int64)
        knn_indices = np.empty((n, 16), dtype=np.int64)
        knn_distances = np.empty((n, 16), dtype=np.float32)
        knn_indices[:, 0] = ids
        knn_indices[:, 1:] = indices
        knn_distances[:, 0] = 0
        knn_distances[:, 1:] = distances
        fuzzy_started = time.monotonic()
        graph, _, _ = fuzzy_simplicial_set(
            X=np.empty((n, 1), dtype=np.float32), n_neighbors=16,
            random_state=int(spec.get("seed", 42)), metric="euclidean",
            knn_indices=knn_indices, knn_dists=knn_distances)
        graph = graph.tocoo()
        if graph.nnz == 0 or not np.isfinite(graph.data).all():
            raise ValueError("fuzzy graph is empty or nonfinite")
        edges_path = out / "fuzzy_edges.npz"
        np.savez(edges_path, sources=graph.row.astype(np.int32),
                 targets=graph.col.astype(np.int32), weights=graph.data.astype(np.float32),
                 n_nodes=np.int64(n))
        binding = {"schema": "benchmark-umap-fuzzy-k15-v1", "dataset": graph_receipt["dataset"],
                   "rows": n, "n_neighbors": 16, "source_nonself_k": 15,
                   "seed": int(spec.get("seed", 42)), "metric": "euclidean over precomputed cosine distances",
                   "graph_receipt_sha256": sha(graph_receipt_path),
                   "knn_indices_sha256": sha(indices_path),
                   "knn_cosine_distances_sha256": sha(distances_path),
                   "role_identity": graph_receipt.get("role_identity"),
                   "source_manifest_id": graph_receipt.get("source_manifest_id"),
                   "umap_source_identity": umap_source_identity(),
                   "umap_version": umap.__version__}
        write(out / "fuzzy_binding.json", binding)
        result = {"status": "complete", **binding,
                  "edge_count": int(graph.nnz), "edges_per_row": float(graph.nnz / n),
                  "fuzzy_seconds": time.monotonic() - fuzzy_started,
                  "elapsed_seconds": time.monotonic() - started,
                  "edges": {"path": str(edges_path), "sha256": sha(edges_path),
                            "bytes": edges_path.stat().st_size,
                            "format": "uncompressed NumPy NPZ source/target/weight arrays"},
                  "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)}
        write(receipt_path, result)
        return result
    except BaseException as exc:
        result = {"status": "failed", "error": repr(exc), "traceback": traceback.format_exc(),
                  "elapsed_seconds": time.monotonic() - started}
        write(receipt_path, result)
        return result


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.executable} {Path(__file__).name} SPEC.json", file=sys.stderr)
        return 2
    result = run(sys.argv[1])
    print(json.dumps({k: result.get(k) for k in
                      ("status", "dataset", "rows", "edge_count", "elapsed_seconds", "error")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
