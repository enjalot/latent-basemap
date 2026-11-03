"""Search only inputs moved to another fine view by registered coordinate routers."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from common import H, read, write, sha, now
from gpu import Lease
from source_search import support_neighbors
from scaled_math import bound
from coordinate_routing_math import ROUTERS, build, predict, scalar_audit


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'coordinate-routing-intent-v1.json')
    write(out/'intent.json', intent)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = []
    for name in intent['panels']:
        training = H/'training-panels-v1'/name
        roles = H/'evaluation-panels-v1'/name
        tr, rr = read(training/'complete.json'), read(roles/'complete.json')
        assert rr['training_receipt_sha256'] == sha(training/'complete.json')
        assert sha(training/'vectors.f32.npy') == tr['files']['vectors.f32.npy']
        support = np.array(np.load(training/'vectors.f32.npy', mmap_mode='r')[:65536])
        vectors = np.concatenate([bound(roles, 'reference-vectors.f32.npy', rr), bound(roles, 'query-vectors.f32.npy', rr)])
        for d in intent['dimensions']:
            start = time.monotonic()
            key = f'{name}-{d}d'
            folder = out/key
            folder.mkdir()
            parent = H/'parent-maps-v2'/key
            pr = read(parent/'complete.json')
            coordinate = bound(parent, 'parent100.f32.npy', pr)
            model, owner, windows = build(coordinate)
            np.testing.assert_array_equal(owner, bound(parent, 'owner.i16.npy', pr))
            for w, window in enumerate(windows):
                for field in ['core', 'ids']:
                    np.testing.assert_array_equal(window[field], bound(parent, f'window{w:02d}-{field}.i32.npy', pr))
            train_routes = predict(model, coordinate)
            train_check = scalar_audit(model, coordinate, train_routes)
            for label in ROUTERS:
                model[label+'_training_owner_disagreement_fraction'] = float(np.mean(train_routes[label] != owner))
            static = H/'static-evaluation-v2'/key
            placed = bound(static, 'parent100-projected.f32.npy')
            assert placed.shape == (264192, d)
            routes = predict(model, placed)
            qualification = scalar_audit(model, placed, routes)
            old = H/'zoom-neighbors-v1'/key
            oldr = read(old/'complete.json')
            assert oldr['owner_sha256'] == pr['files']['owner.i16.npy']
            assert sha(old/'route.u8.npy') == oldr['route_sha256']
            oldroute = np.load(old/'route.u8.npy')
            for label in ROUTERS:
                np.save(folder/f'{label}-route.u8.npy', routes[label])
            write(folder/'router.json', model)
            parts = []
            with Lease('hierarchy-transfer-coordinate-routing') as lease:
                torch.cuda.set_per_process_memory_fraction(.8)
                for w in range(16):
                    lease.check()
                    t = time.monotonic()
                    root = folder/f'w{w:02d}'
                    root.mkdir()
                    mask = (oldroute != w) & ((routes[ROUTERS[0]] == w) | (routes[ROUTERS[1]] == w))
                    positions = np.flatnonzero(mask).astype(np.int32)
                    if len(positions):
                        padded = positions if len(positions) >= 16 else np.resize(positions, 16)
                        nn, cos, check = support_neighbors(support[windows[w]['ids']], vectors[padded], lease, root)
                        nn, cos = nn[:len(positions)], cos[:len(positions)]
                        check['repeated_inputs_for_small_batch'] = len(padded)-len(positions)
                    else:
                        nn, cos, check = np.empty((0, 30), np.int32), np.empty((0, 30), np.float64), {'no_changed_inputs': True}
                    for filename, array in [('changed-positions.i32.npy', positions), ('nearest.i32.npy', nn), ('cosine.f64.npy', cos)]:
                        np.save(root/filename, array)
                    r = {'status': 'complete', 'utc': now(), 'window': w, 'changed_union_inputs': len(positions),
                         'assigned_by_router': {a: int(np.sum(routes[a] == w)) for a in ROUTERS},
                         'neighbor_qualification': check, 'window_ids_sha256': sha(parent/f'window{w:02d}-ids.i32.npy'),
                         'files': {p.name: sha(p) for p in root.glob('*.npy')}, 'seconds': time.monotonic()-t}
                    write(root/'complete.json', r)
                    parts.append(r)
                    write(out/'progress.json', {'status': 'coordinate_route_source', 'utc': now(), 'case': key, 'windows_complete': w+1, 'total': 16})
            r = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'windows': parts,
                 'training_routing_audit': train_check, 'heldout_routing_audit': qualification,
                 'training_core_and_halo_reconstruction_exact': True,
                 'parent_receipt_sha256': sha(parent/'complete.json'), 'static_receipt_sha256': sha(static/'complete.json'),
                 'old_neighbor_receipt_sha256': sha(old/'complete.json'), 'role_receipt_sha256': sha(roles/'complete.json'),
                 'training_receipt_sha256': sha(training/'complete.json'), 'router_sha256': sha(folder/'router.json'),
                 'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-start, 'map_quality_scored': False}
            write(folder/'complete.json', r)
            records.append({'name': name, 'dimension': d, 'receipt_sha256': sha(folder/'complete.json')})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': records, 'seconds': time.monotonic()-tick})


if __name__ == '__main__':
    run()
