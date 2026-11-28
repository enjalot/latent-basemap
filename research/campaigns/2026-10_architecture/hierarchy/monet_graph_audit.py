"""Exhaustive FP64 validation of MONET's retained CLIP 4M training graph."""
import gc
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from hierarchy_gpu import Lease

OUT = H / 'monet-clip4m-graph-audit-v1'
DATA = Path('/data2/monet/random-clip-4m/clip-substrate.f32.npy')
GRAPH = Path('/data/latent-basemap/sandbox/monet-random-clip-4m/knn_indices.npy')
TOL = 1e-12
K = 15


def normalized(a):
    x = np.array(a, dtype=np.float32, order='C', copy=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    assert np.isfinite(x).all()
    return x


def run():
    started = time.monotonic()
    intent = read(H / 'monet-clip4m-graph-audit-intent-v1.json')
    checked(DATA, intent['source_sha256'])
    checked(GRAPH, intent['graph_sha256'])
    write(OUT / 'contract.json', intent)
    mm = np.load(DATA, mmap_mode='r')
    graph = np.load(GRAPH, mmap_mode='r')
    assert mm.shape == (4000000, 512) and graph.shape == (4000000, 15)
    qids = np.asarray(intent['training_query_rows'], np.int64)
    proposed = np.array(graph[qids], np.int64)
    assert not (proposed == qids[:, None]).any()
    assert all(len(np.unique(row)) == K for row in proposed)
    qcpu = normalized(mm[qids]).astype(np.float64)
    all_values = np.empty((len(qids), K), np.float64)
    all_ids = np.empty((len(qids), K), np.int64)
    above = np.empty(len(qids), np.int64)
    ties = np.empty(len(qids), np.int64)
    proposed_scores = np.empty((len(qids), K), np.float64)
    with Lease('hierarchy-monet-clip4m-graph-audit') as lease:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_num_threads(2)
        data = torch.empty(mm.shape, dtype=torch.float64, device='cuda')
        for begin in range(0, len(mm), 65536):
            lease.check()
            block = normalized(mm[begin:begin+65536])
            data[begin:begin+len(block)].copy_(torch.from_numpy(block).to(device='cuda', dtype=torch.float64))
        torch.cuda.synchronize()
        load_seconds = time.monotonic() - started
        truth_start = time.monotonic()
        for qb in range(0, len(qids), 128):
            qe = min(qb + 128, len(qids))
            q = torch.from_numpy(qcpu[qb:qe]).to('cuda')
            own = torch.as_tensor(qids[qb:qe], device='cuda')
            vals = torch.full((qe-qb, K), -torch.inf, dtype=torch.float64, device='cuda')
            idx = torch.full((qe-qb, K), -1, dtype=torch.int64, device='cuda')
            for begin in range(0, len(mm), 131072):
                lease.check(); end = min(begin + 131072, len(mm))
                score = q @ data[begin:end].T
                inside = (own >= begin) & (own < end)
                score[torch.arange(len(q), device='cuda')[inside], own[inside]-begin] = -torch.inf
                value, index = torch.topk(score, K, dim=1)
                joined = torch.cat([vals, value], dim=1)
                joined_idx = torch.cat([idx, index + begin], dim=1)
                vals, order = torch.topk(joined, K, dim=1)
                idx = joined_idx.gather(1, order)
                del score, value, index, joined, joined_idx
            boundary = vals[:, -1]
            greater = torch.zeros(len(q), dtype=torch.int64, device='cuda')
            band = torch.zeros_like(greater)
            # Complete boundary scan: the graph is not penalized for choosing
            # a different member of a tied top-k boundary.
            for begin in range(0, len(mm), 131072):
                lease.check(); end = min(begin + 131072, len(mm))
                score = q @ data[begin:end].T
                inside = (own >= begin) & (own < end)
                score[torch.arange(len(q), device='cuda')[inside], own[inside]-begin] = -torch.inf
                greater += (score > boundary[:, None] + TOL).sum(dim=1)
                band += (torch.abs(score - boundary[:, None]) <= TOL).sum(dim=1)
                del score
            nn = torch.as_tensor(proposed[qb:qe], device='cuda')
            actual = torch.einsum('qkd,qd->qk', data[nn], q)
            all_values[qb:qe] = vals.cpu().numpy(); all_ids[qb:qe] = idx.cpu().numpy()
            above[qb:qe] = greater.cpu().numpy(); ties[qb:qe] = band.cpu().numpy()
            proposed_scores[qb:qe] = actual.cpu().numpy()
            write(OUT / 'progress.json', {'status': 'exhaustive_FP64_graph_audit', 'utc': now(),
                  'completed_queries': qe, 'queries': len(qids), 'reference_rows': len(mm),
                  'seconds': time.monotonic() - started})
        torch.cuda.synchronize()
        truth_seconds = time.monotonic() - truth_start
        lease.check()
        del data, q, own, vals, idx, boundary, greater, band, nn, actual
        torch.cuda.empty_cache()
    assert np.all(above < K) and np.all(ties >= K - above)
    boundary = all_values[:, -1]
    got_above = (proposed_scores > boundary[:, None] + TOL).sum(axis=1)
    got_band = (np.abs(proposed_scores - boundary[:, None]) <= TOL).sum(axis=1)
    assert np.all(got_above <= above)
    recall = (got_above + np.minimum(got_band, K - above)) / K
    strict = np.array([len(set(a).intersection(b)) / K for a, b in zip(proposed, all_ids)])
    witness = np.linspace(0, len(qids)-1, 8, dtype=int)
    cpu_top = np.full((len(witness), K), -np.inf, np.float64)
    with threadpool_limits(limits=2):
        for begin in range(0, len(mm), 65536):
            guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))
            x = normalized(mm[begin:begin+65536]).astype(np.float64)
            score = qcpu[witness] @ x.T
            for j, row in enumerate(qids[witness]):
                if begin <= row < begin + len(x):
                    score[j, row-begin] = -np.inf
            local = np.partition(score, -K, axis=1)[:, -K:]
            cpu_top = np.sort(np.partition(np.concatenate([cpu_top, local], axis=1), -K, axis=1)[:, -K:], axis=1)[:, ::-1]
    np.testing.assert_allclose(cpu_top, all_values[witness], atol=TOL, rtol=0)
    arrays = {'training_query_rows.u32.npy': qids.astype(np.uint32),
              'source_top15_indices.u32.npy': all_ids.astype(np.uint32),
              'source_top15_scores.f64.npy': all_values, 'stored_neighbor_scores.f64.npy': proposed_scores,
              'strictly_above_boundary.i64.npy': above, 'boundary_band_count.i64.npy': ties,
              'tie_aware_graph_recall.f64.npy': recall, 'strict_id_recall.f64.npy': strict}
    for name, a in arrays.items():
        np.save(OUT / name, a)
    passes = bool(recall.mean() >= .995 and np.quantile(recall, .1) >= .99)
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic() - started,
          'source_load_and_binding_seconds': load_seconds, 'GPU_truth_and_boundary_seconds': truth_seconds,
          'reference_rows': len(mm), 'calibration_queries': len(qids), 'source_metric': intent['source_metric'],
          'mean_tie_aware_recall': float(recall.mean()), 'p10_tie_aware_recall': float(np.quantile(recall, .1)),
          'minimum_tie_aware_recall': float(recall.min()), 'mean_strict_ID_overlap': float(strict.mean()),
          'graph_accuracy_gate_passed': passes, 'queries_with_boundary_ties': int((ties > K - above).sum()),
          'tolerance': TOL, 'complete_boundary_scan': True,
          'independent_CPU_full_reference_witnesses': witness.tolist(),
          'CPU_max_top_score_difference': float(np.abs(cpu_top - all_values[witness]).max()),
          'sampled_peak_device_bytes': lease.peak, 'source_sha256': intent['source_sha256'],
          'graph_sha256': intent['graph_sha256'], 'files': {name: sha(OUT / name) for name in arrays},
          'final_test_queries_used': False,
          'meaning': 'Accuracy of a retained training graph on fixed training calibration IDs; not a map quality result.'})
    print(read(OUT / 'summary.json'), flush=True)


if __name__ == '__main__':
    run()
