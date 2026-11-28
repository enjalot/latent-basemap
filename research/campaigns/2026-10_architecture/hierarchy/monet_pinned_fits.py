"""Raw-frame restart, free children and pinned-halo children on fixed roles."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_fit_canary import VENDOR
from monet_pinned_core import fuzzy_graph, continue_layout, align

OUT = H/'monet-pinned-fits-v1'
PARENTS = H/'monet-parent-fits-v1'
GRAPHS = H/'monet-child-graphs-v2'
REGIONS = H/'monet-local-graphs-v1'
CANARY = H/'monet-pinned-canary-v1'


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def bound(path):
    record = read(path/'complete.json')
    assert record['status'] == 'complete'
    for name, digest in record.get('files', {}).items(): checked(path/name, digest)
    return record


def save_fit(path, raw, transform, record):
    path.mkdir(); np.save(path/'local.f32.npy', raw)
    aligned = align(raw, transform); np.save(path/'aligned.f64.npy', aligned)
    result = {'status': 'complete', 'utc': now(), **record, 'alignment': transform,
              'files': {p.name: sha(p) for p in path.glob('*.npy')}, 'query_features_used_in_fit': False}
    write(path/'complete.json', result)
    return aligned, result


def one(spec):
    with threadpool_limits(limits=4): return region(*spec)


def region(d, w):
    check(); started = time.monotonic(); key = f'{d}d-w{w:02d}'
    destination = OUT/key; destination.mkdir()
    parent = PARENTS/key; pr = bound(parent); graph = GRAPHS/key; gr = bound(graph)
    checked(parent/'complete.json', gr['parent_fit_receipt_sha256'])
    raw = np.load(parent/'parent100-local.f32.npy')
    target = np.load(parent/'parent100-aligned.f64.npy'); transform = pr['alignment']['parent100']
    np.testing.assert_array_equal(align(raw, transform), target)
    owner = np.load(graph/'owner.i8.npy'); assert owner.shape == (len(raw),)
    seed = 2026101903+d*100+w
    reg = REGIONS/key; rr = bound(reg)
    fullgraph, _, _ = fuzzy_graph(np.load(reg/'neighbors-with-self.i32.npy'), np.load(reg/'cosdist-with-self.f32.npy'), seed)
    restart, restart_record = continue_layout(raw, fullgraph, 100, seed+50000, None, check)
    _, restart_record = save_fit(destination/'raw_restart100', restart, transform, restart_record)
    stitched = {mode: target.copy() for mode in ['free', 'pinned']}
    seen = np.zeros(len(raw), np.uint8); children = []
    for j in range(4):
        check(); child = graph/f'child{j}'; cr = bound(child)
        idx = np.load(child/'parent-indices.u32.npy'); pinned = owner[idx] != j
        initial = np.ascontiguousarray(raw[idx]); nn = np.load(child/'neighbors-with-self.i32.npy')
        dd = np.load(child/'cosdist-with-self.f32.npy')
        fuzzy, _, _ = fuzzy_graph(nn, dd, seed+10000*j)
        child_records = {}
        for mode in ['free', 'pinned']:
            path = destination/mode; path.mkdir(exist_ok=True)
            if w == 0 and j == 0:
                canary = CANARY/key; ca = bound(canary)
                checked(child/'complete.json', ca['child_graph_receipt_sha256'])
                fitted = np.load(canary/f'{mode}.f32.npy')
                fit_record = dict(ca['runs']['free' if mode == 'free' else 'halo'])
                fit_record.update(canary_reused=True, canary_receipt_sha256=sha(canary/'complete.json'))
            else:
                fitted, fit_record = continue_layout(initial, fuzzy, 71, seed+10000*j,
                                                     None if mode == 'free' else pinned, check)
            if mode == 'pinned': np.testing.assert_array_equal(fitted[pinned], initial[pinned])
            fit_record.update(seed=seed+10000*j, pin_definition='child rows not owned by this child',
                              child_graph_receipt_sha256=sha(child/'complete.json'))
            aligned, fit_record = save_fit(path/f'child{j}', fitted, transform, fit_record)
            take = owner[idx] == j
            if mode == 'pinned': np.testing.assert_array_equal(aligned[pinned], target[idx[pinned]])
            stitched[mode][idx[take]] = aligned[take]; child_records[mode] = fit_record
        seen[idx[take]] += 1
        children.append({'child': j, 'rows': len(idx), 'core_rows': int((~pinned).sum()),
                         'halo_rows': int(pinned.sum()), 'modes': child_records})
    np.testing.assert_array_equal(seen, (owner >= 0).astype(np.uint8))
    for mode in ['free', 'pinned']:
        np.testing.assert_array_equal(stitched[mode][owner < 0], target[owner < 0])
        np.save(destination/f'{mode}-hierarchy-aligned.f64.npy', stitched[mode])
    costs = {'flat_row_epochs': 200*len(raw), 'raw_restart_row_epochs': 200*len(raw),
             'free_hierarchy_row_epochs': 100*len(raw)+71*sum(c['rows'] for c in children),
             'pinned_hierarchy_row_epochs': 100*len(raw)+71*sum(c['rows'] for c in children)}
    assert costs['free_hierarchy_row_epochs'] == gr['row_epoch_budget']['hierarchy_row_epochs']
    record = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w,
              'seconds': time.monotonic()-started, 'parent_fit_receipt_sha256': sha(parent/'complete.json'),
              'child_graph_receipt_sha256': sha(graph/'complete.json'),
              'regional_graph_receipt_sha256': sha(reg/'complete.json'),
              'children': children, 'raw_restart': restart_record, 'row_epoch_budget': costs,
              'files': {p.name: sha(p) for p in destination.glob('*.npy')},
              'all_owned_rows_stitched_once': True, 'uncovered_keep_parent': True,
              'same_parent_similarity_all_children': True, 'query_features_used_in_fit': False,
              'candidate_quality_computed': False}
    write(destination/'complete.json', record); return record


def run():
    started = time.monotonic(); plan = read(H/'monet-pinned-fit-intent-v1.json')
    write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    assert read(CANARY/'summary.json')['qualification_passed']
    records = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, (d, w)) for d in [2, 3] for w in range(16)]
        for f in as_completed(futures):
            records.append(f.result())
            write(OUT/'progress.json', {'status': 'fitting_raw_restart_free_and_pinned_children', 'utc': now(),
                  'completed_regions': len(records), 'total_regions': 32, 'seconds': time.monotonic()-started})
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'regions': sorted(records, key=lambda x: (x['dimension'], x['window'])),
          'candidate_quality_computed': False, 'scope': 'Training only. Free/pinned paired mechanism control, same rawparent frame and graph/epochs/seed. Rowepochs matched to flat200; walltime and graph cost measured separately.'})


if __name__ == '__main__': run()
