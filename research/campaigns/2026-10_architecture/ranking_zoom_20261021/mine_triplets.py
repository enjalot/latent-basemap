"""Training-only map-near/source-far triplets from one frozen parent map."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
from .bootstrap import sha, write


def cosine(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    an, bn = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    assert np.isfinite(an).all() and np.isfinite(bn).all() and np.all(an > 0) and np.all(bn > 0)
    return 1. - np.einsum('bd,bkd->bk', a, b) / (an[:, None] * bn)


def run(spec_path):
    started = time.monotonic()
    spec = json.loads(Path(spec_path).read_text())
    out = Path(spec['output_dir'])
    assert not out.exists(), 'mined pools are write-once'
    assert sha(spec['parent_fit']) == spec['parent_fit_sha256']
    assert sha(spec['parent_review']) == spec['parent_review_sha256']
    parent = json.loads(Path(spec['parent_fit']).read_text())
    review = json.loads(Path(spec['parent_review']).read_text())
    assert parent['status'] == 'complete' and review['status'] == 'passed'
    binding = parent['binding']
    assert binding['recipe']['recipe_id'] == 'parametric-umap-image-map-champion-bs16k-v1'
    n = int(binding['train_rows'])
    graph_root = Path(binding['edges_path']).parent.parent
    gather_path = Path(spec.get('gather_receipt', graph_root / 'materialized/gather_receipt.json'))
    graph_path = graph_root / 'graph/graph_receipt.json'
    gather, graph = (json.loads(p.read_text()) for p in (gather_path, graph_path))
    assert gather['status'] == graph['status'] == 'complete'
    assert gather['rows'] == n and gather['role_manifest_id'] == binding['role_manifest_id']
    assert gather['role_identity']['ordered_ids_sha256'] == binding['source_store_identity']['role_id_manifest_sha256']['train']
    assert graph['role_identity'] == gather['role_identity']
    assert sha(gather['output']['path']) == gather['output']['sha256']
    cp = parent['inference_roles']['train']['coordinates']
    assert sha(cp['path']) == cp['sha256']
    indices_path = graph_root / 'graph/knn_indices.npy'
    distances_path = graph_root / 'graph/knn_cosine_distances.npy'
    for p in (indices_path, distances_path):
        assert sha(p) == graph['artifacts'][p.name]['sha256']
    x = np.load(gather['output']['path'], mmap_mode='r', allow_pickle=False)
    z = np.load(cp['path'], mmap_mode='r', allow_pickle=False)
    neighbors = np.load(indices_path, mmap_mode='r', allow_pickle=False)
    distances = np.load(distances_path, mmap_mode='r', allow_pickle=False)
    assert x.shape[0] == z.shape[0] == n and z.shape[1] == 2 and neighbors.shape == (n, 15)
    rng = np.random.default_rng(spec['seed'])
    anchors = rng.choice(n, size=min(int(spec['anchor_count']), n), replace=False)
    positive_slots = rng.integers(0, 15, size=len(anchors))
    tree = cKDTree(z)
    triplets, verified, map_ranks = [], [], []
    for start in range(0, len(anchors), 512):
        a = anchors[start:start+512]
        pos = neighbors[a, positive_slots[start:start+512]]
        _, candidates = tree.query(z[a], k=int(spec['map_candidates'])+1, workers=int(spec.get('threads', 4)))
        ds = cosine(x[a], x[candidates])
        dp = cosine(x[a], x[pos][:, None, :])[:, 0]
        radius = np.asarray(distances[a, -1], dtype=np.float32)
        threshold = spec['source_radius_multiplier'] * radius + spec['source_absolute_margin']
        acceptable = (candidates != a[:, None]) & (ds > threshold[:, None])
        present = acceptable.any(axis=1)
        first = acceptable.argmax(axis=1)
        selected = candidates[np.arange(len(a)), first]
        triplets.append(np.stack((a[present], pos[present], selected[present]), axis=1).astype(np.int32))
        verified.append(np.stack((dp[present], ds[np.arange(len(a)), first][present], radius[present]), axis=1))
        map_ranks.append(first[present].astype(np.int16))
    triplets, verified, map_ranks = np.concatenate(triplets), np.concatenate(verified), np.concatenate(map_ranks)
    assert len(triplets) >= .1 * len(anchors), 'too few qualified source-far competitors'
    assert (triplets >= 0).all() and (triplets < n).all()
    # Independently recompute a deterministic witness in FP64, using explicit
    # dot/norm arithmetic and checking graph membership rather than miner flags.
    sample = np.linspace(0, len(triplets)-1, min(4096, len(triplets)), dtype=np.int64)
    aa, pp, nn = triplets[sample].T
    assert np.any(neighbors[aa] == pp[:, None], axis=1).all()
    assert not np.any(neighbors[aa] == nn[:, None])
    ax, nx = np.asarray(x[aa], np.float64), np.asarray(x[nn], np.float64)
    exact = 1 - (ax*nx).sum(axis=1) / (np.sqrt((ax*ax).sum(axis=1))*np.sqrt((nx*nx).sum(axis=1)))
    assert np.max(np.abs(exact-verified[sample, 1])) < 3e-6
    assert np.all(exact > spec['source_radius_multiplier']*verified[sample, 2] + spec['source_absolute_margin']-3e-6)
    out.mkdir(parents=True)
    artifacts = {}
    for name, arr in [('triplets', triplets), ('source_distances_positive_negative_radius', verified),
                      ('map_candidate_position', map_ranks)]:
        p = out / f'{name}.npy'
        np.save(p, arr, allow_pickle=False)
        artifacts[name] = dict(path=str(p), sha256=sha(p), shape=list(arr.shape), dtype=str(arr.dtype))
    result = dict(status='complete', schema='source-verified-training-triplets-v1',
                  spec=spec, spec_sha256=sha(spec_path), parent_model_sha256=parent['model_sha256'],
                  role_manifest_sha256=binding['role_manifest_sha256'],
                  training_ids_sha256=binding['train_ids_sha256'],
                  train_coordinates_sha256=cp['sha256'], gather_receipt_sha256=sha(gather_path),
                  gather_receipt_path=str(gather_path),
                  graph_receipt_sha256=sha(graph_path), candidate_anchors=len(anchors), triplets=len(triplets),
                  retention_fraction=len(triplets)/len(anchors), source_fp64_audit_rows=len(sample),
                  source_fp64_max_error=float(np.max(np.abs(exact-verified[sample, 1]))),
                  roles_opened=['train'], sealed_test_opened=False, development_opened=False,
                  refresh_policy='single frozen parent pool shared by candidate and control',
                  artifacts=artifacts, elapsed_seconds=time.monotonic()-started)
    write(out / 'receipt.json', result)
    print(json.dumps({k: result[k] for k in ('status', 'triplets', 'retention_fraction', 'elapsed_seconds')}))


if __name__ == '__main__':
    run(sys.argv[1])
