"""Training-only source and overlap frame translations, with geometry invariants."""
import os
from pathlib import Path
import time
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha
from seam_math import operators
from frame_math import source_frames, overlap_terms, overlap_frames, fixture


def invariants(stitched, proposed, owner, shift):
    residual = proposed-stitched
    np.testing.assert_allclose(residual, shift[owner], rtol=0, atol=1e-12)
    pair_error = 0.
    for w in range(len(shift)):
        ids = np.flatnonzero(owner == w)
        a = ids[np.linspace(0, len(ids)-1, 32).astype(int)]
        b = ids[(np.arange(32)*127+41) % len(ids)]
        before = np.linalg.norm(stitched[a]-stitched[b], axis=1)
        after = np.linalg.norm(proposed[a]-proposed[b], axis=1)
        pair_error = max(pair_error, float(np.max(abs(before-after))))
    assert pair_error < 1e-11
    center_change = np.mean(residual, axis=0)
    assert np.max(abs(center_change)) < 1e-11
    return {'within_core_pair_distance_max_error': pair_error, 'pairs_checked': 32*len(shift),
            'all_rows_have_their_window_translation_to_1e_minus12': True,
            'centroid_change': center_change.tolist()}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'frame-seam-intent-v1.json')
    write(out/'intent.json', intent)
    write(out/'math-qualification.json', {'status': 'passed', 'utc': now(), **fixture()})
    records = []
    with threadpool_limits(limits=2):
        for name in intent['panels']:
            for d in [2, 3]:
                guard()
                start = time.monotonic()
                key = f'{name}-{d}d'
                folder = out/key
                folder.mkdir()
                source = H/'parent-maps-v2'/key
                local = H/'local-maps-v2'/key
                pr, lr = read(source/'complete.json'), read(local/'complete.json')
                for filename in ['parent100.f32.npy', 'owner.i16.npy', 'graph.npz']:
                    assert sha(source/filename) == pr['files'][filename]
                assert sha(local/'stitched.f64.npy') == lr['files']['stitched.f64.npy']
                parent = np.load(source/'parent100.f32.npy').astype(np.float64)
                owner = np.load(source/'owner.i16.npy')
                stitched = np.load(local/'stitched.f64.npy')
                matrices, metadata = operators(load_npz(source/'graph.npz'), owner, 202610181450+d)
                laplacian = matrices['seam']
                del matrices
                a, shift_a, record_a = source_frames(parent, stitched, owner, laplacian)
                point_minimum = lr['repairs']['seam-1']['objective_after']
                assert record_a['objective_after'] >= point_minimum-1e-6*max(1, point_minimum)
                record_a['pointwise_smoothing_objective'] = point_minimum
                ids, aligned = [], []
                for w in range(16):
                    p = source/f'window{w:02d}-ids.i32.npy'
                    y = local/f'w{w:02d}-aligned.f64.npy'
                    assert sha(p) == pr['files'][p.name]
                    assert sha(y) == lr['files'][y.name]
                    ids.append(np.load(p))
                    aligned.append(np.load(y))
                # Undirected mass, matching sum_edge w||r_i-r_j||^2 in r.T L r.
                target_mass = float(.5*laplacian.diagonal().sum())
                terms, overlap_info = overlap_terms(ids, aligned, len(owner), target_mass)
                b, shift_b, record_b = overlap_frames(stitched, owner, terms)
                variants = {}
                for label, proposed, shift, record in [('source-frame-1', a, shift_a, record_a),
                                                       ('overlap-frame-1', b, shift_b, record_b)]:
                    record['invariants'] = invariants(stitched, proposed, owner, shift)
                    record['translation_norm_quantiles'] = np.quantile(np.linalg.norm(shift, axis=1), [0, .5, .9, 1]).tolist()
                    np.save(folder/f'{label}.f64.npy', proposed)
                    np.save(folder/f'{label}-translations.f64.npy', shift)
                    variants[label] = record
                r = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
                     'variants': variants, 'overlap': overlap_info, 'source_seam': metadata,
                     'parent_receipt_sha256': sha(source/'complete.json'),
                     'local_receipt_sha256': sha(local/'complete.json'),
                     'files': {p.name: sha(p) for p in folder.glob('*.npy')},
                     'seconds': time.monotonic()-start, 'heldout_used': False,
                     'scope': 'One translation per core; no refit, coordinate rotations or per-point updates. '
                              'Objective decrease and exact within-core invariance are not map-fidelity evidence.'}
                write(folder/'complete.json', r)
                records.append(r)
                write(out/'progress.json', {'status': 'frame_translations', 'utc': now(), 'complete': len(records), 'total': 16})
                print({'complete': key}, flush=True)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
