"""Source-space discovery and coupled nested training-selection candidates.

These coarse spherical clusters are sampling strata, not semantic labels or
the final browsing hierarchy. Uniform remains the control until map validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from gpu import GpuLease
from prepare import ROOT, REVISION, GIB, disk_guard, sha256, write_json
from qualify_selection import load_qualified


def density_weights(counts):
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 1 or np.any(counts < 0) or counts.sum() == 0:
        raise ValueError("Invalid cluster populations")
    weight = np.zeros_like(counts)
    active = counts > 0
    mass = counts[active] / counts.sum()
    target = .5 * mass + .5 * np.sqrt(mass) / np.sqrt(mass).sum()
    weight[active] = np.clip(target / mass, .5, 4)
    return weight


def coupled_order(labels, weights):
    """Uniform-rank quantiles couple controls; constant weights reproduce prefix.

    We use exponential-race priorities without replacement. Capped weights do
    not imply identical caps on marginal inclusion probability at every rung.
    """
    if labels.ndim != 1 or np.any(labels < 0) or np.any(labels >= len(weights)):
        raise ValueError("Invalid cluster labels")
    row_weight = weights[labels]
    if np.any(row_weight <= 0) or not np.isfinite(row_weight).all():
        raise ValueError("Invalid sampling weights")
    quantile = (np.arange(len(labels), dtype=np.float64) + .5) / len(labels)
    keys = -np.log1p(-quantile) / row_weight
    return np.argsort(keys, kind="stable").astype("<u4")


def normalize(torch, values, device):
    x = torch.from_numpy(np.array(values, dtype=np.float32, copy=True)).to(device)
    return torch.nn.functional.normalize(x, dim=1)


def fit_centroids(torch, x, clusters, iterations, seed, lease):
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(x), clusters, replace=False)
    centroids = x[torch.from_numpy(chosen).to(x.device)].clone()
    history = []
    for iteration in range(iterations):
        counts = torch.zeros(clusters, dtype=torch.int64, device=x.device)
        sums = torch.zeros_like(centroids)
        distance = torch.empty(len(x), device=x.device)
        for start in range(0, len(x), 4096):
            block = x[start:start + 4096]
            score, label = (block @ centroids.T).max(dim=1)
            distance[start:start + len(block)] = 1 - score
            sums.index_add_(0, label, block)
            counts += torch.bincount(label, minlength=clusters)
            lease.check()
        empty = torch.where(counts == 0)[0]
        if len(empty):
            # Deterministic worst represented discovery rows replace empty cells.
            far = torch.argsort(distance, descending=True, stable=True)[:len(empty)]
            sums[empty] = x[far]
        centroids = torch.nn.functional.normalize(sums, dim=1)
        item = {"iteration": iteration + 1, "empty_cells": len(empty), "mean_cosine_distance": float(distance.mean())}
        history.append(item)
        if (iteration + 1) % 5 == 0:
            print(json.dumps(item), flush=True)
    return centroids, history


def run(root, discovery=100_000, clusters=1024, iterations=20):
    source = root / "candidate-pool"
    if not (source / "complete.json").exists():
        raise ValueError("Candidate gather must finish before representative discovery")
    complete = json.loads((source / "complete.json").read_text())
    selection = json.loads((source / "selection.json").read_text())
    if complete["revision"] != REVISION or complete["status"] != "complete":
        raise ValueError("Invalid completed candidate pool")
    if complete["selection_sha256"] != sha256(source / "selection.json"):
        raise ValueError("Changed candidate roles")
    qualified, store_rows = load_qualified(root, verify_vectors=True)
    out = root / f"cluster-sampling-{discovery}-{clusters}"
    if out.exists():
        raise ValueError("Discovery output exists; preserve its outcome")
    n = len(store_rows)
    if not 2 <= clusters <= discovery <= n:
        raise ValueError("Invalid discovery size")
    disk_guard(root, 2 * GIB)
    x = np.load(source / "embeddings.f16.npy", mmap_mode="r")
    rows = np.load(source / "source_rows.u32.npy", mmap_mode="r")[store_rows]
    out.mkdir()
    contract = {"schema": "openalex-cluster-sampling-v1", "revision": REVISION,
                "candidate_complete_sha256": sha256(source / "complete.json"),
                "candidate_selection_sha256": sha256(source / "selection.json"),
                "identity_audit_sha256": sha256(source / "identity-audit.json"),
                "qualified_selection_sha256": sha256(root / "qualified-selection/complete.json"),
                "candidate_pool_rows": n,
                "pool_index_namespace": "qualified-selection pool positions; cluster_aware_store_rows gives absolute shared vector-store indices",
                "discovery": discovery, "clusters": clusters, "iterations": iterations,
                "seed": 20261014, "representation": "float32 L2-renormalized original 768D fp16 vectors",
                "method": "spherical Lloyd; uniform discovery prefix; random distinct-row initialization; empty-cell farthest-row replacement",
                "purpose": "coarse sampling strata, not validated semantic labels",
                "query_roles": "excluded from all discovery and assignments used for sampling"}
    write_json(out / "contract.json", contract)
    labels = np.lib.format.open_memmap(out / "labels.u16.npy", mode="w+", dtype="<u2", shape=(n,))
    distances = np.lib.format.open_memmap(out / "centroid_distance.f32.npy", mode="w+", dtype="<f4", shape=(n,))
    started = time.monotonic()
    with GpuLease("openalex-source-cluster-discovery", root) as lease:
        import torch
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.75)
        with torch.inference_mode():
            sample = normalize(torch, x[store_rows[:discovery]], "cuda")
            centers, history = fit_centroids(torch, sample, clusters, iterations, 20261014, lease)
            np.save(out / "centroids.f32.npy", centers.cpu().numpy())
            del sample
            for start in range(0, n, 8192):
                block = normalize(torch, x[store_rows[start:min(start + 8192, n)]], "cuda")
                score, label = (block @ centers.T).max(dim=1)
                labels[start:start + len(block)] = label.cpu().numpy().astype("<u2")
                distances[start:start + len(block)] = (1 - score).cpu().numpy()
                lease.check()
                if start % (8192 * 128) == 0:
                    print(f"Cluster assignments {start:,}/{n:,}", flush=True)
            lease.check(force=True)
    labels.flush()
    distances.flush()
    counts = np.bincount(labels, minlength=clusters)
    weights = density_weights(counts)
    order = coupled_order(labels, weights)
    maximum = order[:12_000_000]
    np.save(out / "cluster_aware_pool_rows.u32.npy", maximum)
    np.save(out / "cluster_aware_store_rows.u32.npy", store_rows[maximum])
    np.save(out / "cluster_aware_source_rows.u32.npy", rows[maximum])
    diagnostics = {}
    for size in [500_000, 2_000_000, 4_000_000, 12_000_000]:
        candidate = order[:size]
        diagnostics[str(size)] = {"control_cluster_counts": np.bincount(labels[:size], minlength=clusters).tolist(),
                                  "candidate_cluster_counts": np.bincount(labels[candidate], minlength=clusters).tolist(),
                                  "overlap_with_uniform": int(np.count_nonzero(candidate < size)),
                                  "control_centroid_distance_mean": float(distances[:size].mean(dtype=np.float64)),
                                  "candidate_centroid_distance_mean": float(distances[candidate].mean(dtype=np.float64))}
    files = ["labels.u16.npy", "centroid_distance.f32.npy", "centroids.f32.npy",
             "cluster_aware_pool_rows.u32.npy", "cluster_aware_source_rows.u32.npy", "cluster_aware_store_rows.u32.npy"]
    result = {**contract, "status": "candidates_ready_not_quality_selected",
              "wall_seconds": time.monotonic() - started, "peak_device_bytes": lease.peak_bytes,
              "fit_history": history, "candidate_pool_counts": counts.tolist(), "sampling_weights": weights.tolist(),
              "sampling": "50% population + 50% square-root cluster mass, raw weights clipped [.5,4], weighted exponential priority using uniform pool-rank quantiles",
              "rungs": diagnostics, "training_policy": "uniform remains control; compare maps on fixed validation before promotion",
              "files": {name: {"sha256": sha256(out / name), "bytes": (out / name).stat().st_size} for name in files}}
    write_json(out / "complete.json", result)
    print(f"Cluster-aware nested candidates ready in {result['wall_seconds']:.1f}s; no quality promotion", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.root)
