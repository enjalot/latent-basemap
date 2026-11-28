"""Four exact child graphs per region, selected only from parent training geometry."""
import gc
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from hierarchy_gpu import Lease
from monet_roles import header
from monet_local_graphs import norm, array_sha

OUT = H / 'monet-child-graphs-v2'
PRIOR = H / 'monet-child-graphs-v1'
PARENTS = H / 'monet-parent-fits-v1'
REGIONS = H / 'monet-local-graphs-v1'
ROLES = H / 'monet-regional-roles-v1'
D = Path('/data2/monet')


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def gather(ids):
    check(); data = np.empty((len(ids), 512), np.float32)
    for part, mask, offset in [('pool-20m', ids < 19344847, 0), ('pool-complement-88m', ids >= 19344847, 19344847)]:
        mm = np.load(D / part / 'clip512.f32.npy', mmap_mode='r')
        data[mask] = mm[ids[mask]-offset]; del mm
    return norm(data)


def graph(x, q, lease):
    data = torch.from_numpy(x.astype(np.float64)).to('cuda')
    nearest = np.empty((len(x), 30), np.int32); values = np.empty((len(x), 30), np.float64)
    for begin in range(0, len(x), 2048):
        lease.check(); end = min(begin+2048, len(x))
        scores = data[begin:end] @ data.T
        scores[torch.arange(end-begin, device='cuda'), torch.arange(begin, end, device='cuda')] = -torch.inf
        top, index = torch.topk(scores, 30, dim=1)
        nearest[begin:end] = index.cpu().numpy(); values[begin:end] = top.cpu().numpy()
        del scores, top, index
    query = torch.from_numpy(q.astype(np.float64)).to('cuda')
    scores = query @ data.T; top, index = torch.topk(scores, 30, dim=1)
    qnn = index.cpu().numpy().astype(np.int32); qcos = top.cpu().numpy(); allq = scores.cpu().numpy()
    witness = np.linspace(0, len(x)-1, 8, dtype=int)
    cpu = x[witness].astype(np.float64) @ x.astype(np.float64).T
    cpu[np.arange(8), witness] = -np.inf
    expected = np.sort(np.partition(cpu, -30, axis=1)[:, -30:], axis=1)[:, ::-1]
    np.testing.assert_allclose(expected, values[witness], atol=1e-12, rtol=0)
    qcpu = q[:8].astype(np.float64) @ x.astype(np.float64).T
    np.testing.assert_allclose(qcpu, allq[:8], atol=1e-12, rtol=0)
    audit = {'CPU_training_witnesses': witness.tolist(),
             'CPU_training_top30_max_error': float(abs(expected-values[witness]).max()),
             'CPU_query_allscore_max_error': float(abs(qcpu-allq[:8]).max())}
    ni = np.column_stack([np.arange(len(x), dtype=np.int32), nearest])
    nd = np.column_stack([np.zeros(len(x)), np.maximum(0, 1-values)]).astype(np.float32)
    del data, query, scores, top, index; torch.cuda.empty_cache(); lease.check()
    return ni, nd, qnn, qcos, audit


def region_graph_worker(key):
    """A fresh process releases its CUDA context when each region is complete."""
    check(); tick = time.monotonic(); folder = OUT / key
    geometry = read(folder / 'geometry.json')
    for name, digest in geometry['files'].items(): checked(folder / name, digest)
    ids = np.load(ROLES / key / 'reference-fullpos.u32.npy')
    qids = np.load(ROLES / key / 'development-fullpos.u32.npy')
    x, q = gather(ids), gather(qids)
    r = read(REGIONS / key / 'complete.json')
    assert array_sha(x) == r['reference_vectors_sha256'] and array_sha(q) == r['query_vectors_sha256']
    rows = np.load(folder / 'child-parent-indices.u32.npy')
    centers = np.load(folder / 'centers.f64.npy'); owner = np.load(folder / 'owner.i8.npy')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.set_num_threads(2)
    children = []
    with Lease(f'hierarchy-monet-child-graphs-{key}') as lease:
        for j in range(4):
            lease.check(); sub = folder / f'child{j}'; sub.mkdir()
            idx = rows[j]; xx = np.ascontiguousarray(x[idx])
            ni, nd, qnn, qcos, audit = graph(xx, q, lease)
            for name, a in [('parent-indices.u32.npy', idx), ('neighbors-with-self.i32.npy', ni),
                            ('cosdist-with-self.f32.npy', nd), ('development-nearest.i32.npy', qnn),
                            ('development-cosine.f64.npy', qcos)]: np.save(sub / name, a)
            child = {'status': 'complete', 'child': j, 'rows': len(idx),
                     'parent_center': centers[j].tolist(), 'radius': geometry['radii'][j],
                     'owned_rows': int((owner == j).sum()), 'source_vector_sha256': array_sha(xx),
                     'query_vector_sha256': array_sha(q), 'graph_exact_FP64': True,
                     'audit': audit, 'files': {p.name: sha(p) for p in sub.glob('*.npy')},
                     'query_quality_computed': False, 'confirmation_quality_opened': False}
            write(sub / 'complete.json', child); children.append(child)
    write(folder / 'graph-worker.json', {'status': 'complete', 'utc': now(), 'children': children,
          'sampled_peak_device_bytes': lease.peak, 'seconds': time.monotonic()-tick})


def run():
    start = time.monotonic(); plan = read(H / 'monet-hierarchy-restart-amendment-v1.json')
    checked(H / 'monet-hierarchy-comparison-intent-v1.json', plan['original_intent_sha256'])
    write(OUT / 'contract.json', plan)
    roles = read(ROLES / 'summary.json'); checked(ROLES / 'summary.json', plan['roles_summary_sha256'])
    for record in roles['source_headers'] + roles['map_headers']: assert header(Path(record['path'])) == record
    pending = [(d, w) for d in [2, 3] for w in range(16)]; results = []
    assert read(PRIOR / 'terminal.json')['status'] == 'failed_or_interrupted'
    reused = []
    for d, w in list(pending):
        key = f'{d}d-w{w:02d}'; old = PRIOR / key
        if not (old / 'complete.json').exists(): continue
        record = read(old / 'complete.json')
        checked(PARENTS / key / 'complete.json', record['parent_fit_receipt_sha256'])
        checked(REGIONS / key / 'complete.json', record['regional_graph_receipt_sha256'])
        for name, digest in record['files'].items(): checked(old / name, digest)
        for child in record['children']:
            for name, digest in child['files'].items(): checked(old / f'child{child["child"]}' / name, digest)
        for source in old.rglob('*'):
            target = OUT / key / source.relative_to(old)
            if source.is_dir(): target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True); os.link(source, target)
        pending.remove((d, w)); results.append(record); reused.append(key)
    while pending:
        check()
        ready = [(d, w) for d, w in pending if (PARENTS / f'{d}d-w{w:02d}/complete.json').exists()]
        if not ready:
            if (PARENTS / 'terminal.json').exists(): assert read(PARENTS / 'terminal.json')['status'] == 'complete'
            write(OUT / 'progress.json', {'status': 'waiting_for_parent_training_geometry_without_GPU_lease',
                  'utc': now(), 'completed_regions': len(results), 'total_regions': 32})
            time.sleep(5); continue
        for d, w in ready:
            check(); tick = time.monotonic(); key = f'{d}d-w{w:02d}'
            parent = PARENTS / key; receipt = read(parent / 'complete.json')
            checked(parent / 'parent100-aligned.f64.npy', receipt['files']['parent100-aligned.f64.npy'])
            native = np.load(parent / 'parent100-aligned.f64.npy')
            region = REGIONS / key; r = read(region / 'complete.json')
            ids = np.load(ROLES / key / 'reference-fullpos.u32.npy')
            qids = np.load(ROLES / key / 'development-fullpos.u32.npy')
            seed = 20261018+d*100+w
            centers = MiniBatchKMeans(n_clusters=4, n_init=3, batch_size=4096, random_state=seed).fit(native).cluster_centers_
            m = int(np.ceil(.35*len(ids)))
            distances, rows = cKDTree(native).query(centers, k=m, workers=2)
            contains = np.zeros((len(ids), 4), bool)
            for j in range(4): contains[rows[j], j] = True
            distance = np.linalg.norm(native[:, None]-centers[None], axis=2)
            distance[~contains] = np.inf
            owner = np.argmin(distance, axis=1).astype(np.int8); owner[~contains.any(1)] = -1
            folder = OUT / key; folder.mkdir()
            np.save(folder / 'centers.f64.npy', centers); np.save(folder / 'owner.i8.npy', owner)
            np.save(folder / 'child-parent-indices.u32.npy', rows.astype(np.uint32))
            costs = {'flat_row_epochs': 200*len(ids), 'hierarchy_row_epochs': 100*len(ids)+71*4*m,
                     'restart_row_epochs': 200*len(ids)}
            assert costs['hierarchy_row_epochs'] <= costs['flat_row_epochs']
            write(folder / 'geometry.json', {'status': 'complete', 'radii': distances[:, -1].tolist(),
                  'files': {p.name: sha(p) for p in folder.glob('*.npy')}})
            subprocess.run([sys.executable, '-u', str(Path(__file__)), '--region', key], check=True)
            worker = read(folder / 'graph-worker.json'); assert worker['status'] == 'complete'
            children = worker['children']
            result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w,
                      'regional_rows': len(ids), 'children': children, 'row_epoch_budget': costs,
                      'covered_rows': int((owner >= 0).sum()), 'uncovered_keep_parent': int((owner < 0).sum()),
                      'parent_fit_receipt_sha256': sha(parent / 'complete.json'),
                      'regional_graph_receipt_sha256': sha(region / 'complete.json'),
                      'files': {p.name: sha(p) for p in folder.glob('*.npy')},
                      'sampled_peak_device_bytes': worker['sampled_peak_device_bytes'], 'seconds': time.monotonic()-tick,
                      'graph_worker_exited': True,
                      'child_centers_used_only_parent_training_coordinates': True,
                      'query_quality_computed': False, 'confirmation_quality_opened': False}
            write(folder / 'complete.json', result); results.append(result); pending.remove((d, w))
            write(OUT / 'progress.json', {'status': 'building_exact_child_graphs', 'utc': now(),
                  'completed_regions': len(results), 'total_regions': 32, 'seconds': time.monotonic()-start})
            del native; gc.collect()
    for record in roles['source_headers'] + roles['map_headers']: assert header(Path(record['path'])) == record
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'regions': results, 'children_total': 128, 'contract_sha256': sha(OUT / 'contract.json'),
          'no_embedding_cache_written': True, 'query_quality_computed': False, 'confirmation_quality_opened': False,
          'completed_prior_regions_reused': reused, 'GPU_context_exits_between_regions': True})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--region'); args = p.parse_args()
    with threadpool_limits(limits=2):
        if args.region: region_graph_worker(args.region)
        else: run()
