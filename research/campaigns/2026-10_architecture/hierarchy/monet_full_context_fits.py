"""Matched full-parent-context block refinement with one or two sweeps."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_pinned_core import fuzzy_graph, continue_layout, align
from monet_full_context_core import continue_core
from monet_fit_canary import VENDOR

OUT = H/'monet-full-context-fits-v1'
CANARY = H/'monet-full-context-canary-v1'


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def bind(folder):
    record = read(folder/'complete.json')
    assert record['status'] == 'complete'
    for name, digest in record.get('files', {}).items(): checked(folder/name, digest)
    return record


def one(spec):
    with threadpool_limits(limits=4): return region(*spec)


def region(d, w):
    started = time.monotonic(); check(); key = f'{d}d-w{w:02d}'
    folder = OUT/key; folder.mkdir()
    parent = H/'monet-parent-fits-v1'/key; pr = bind(parent)
    original = np.load(parent/'parent100-local.f32.npy'); target = np.load(parent/'parent100-aligned.f64.npy')
    transform = pr['alignment']['parent100']; np.testing.assert_array_equal(align(original, transform), target)
    geometry = H/'monet-child-graphs-v2'/key; gr = bind(geometry)
    checked(parent/'complete.json', gr['parent_fit_receipt_sha256'])
    owner = np.load(geometry/'owner.i8.npy'); centers = np.load(geometry/'centers.f64.npy')
    missing = owner < 0; missing_count = int(missing.sum())
    owner[missing] = np.linalg.norm(target[missing, None]-centers, axis=2).argmin(1)
    cores = [np.flatnonzero(owner == j).astype(np.int32) for j in range(4)]
    assert min(len(c) for c in cores) > 1024
    np.testing.assert_array_equal(np.sort(np.concatenate(cores)), np.arange(len(original)))
    np.save(folder/'complete-owner.i8.npy', owner)
    region_graph = H/'monet-local-graphs-v1'/key; rr = bind(region_graph)
    seed = 2026101943+d*100+w
    graph, _, _ = fuzzy_graph(np.load(region_graph/'neighbors-with-self.i32.npy'), np.load(region_graph/'cosdist-with-self.f32.npy'), seed)
    cases = {}
    for name, schedule, blocked in [('whole100', [100], False), ('whole50x2', [50, 50], False),
                                     ('block100', [100], True), ('block50x2', [50, 50], True)]:
        check(); path = folder/name; path.mkdir(); points = original.copy(); stages = []
        for stage, epochs in enumerate(schedule):
            start = time.monotonic(); stage_seed = seed+50000*stage
            if blocked:
                context = points.copy(); following = context.copy(); seen = np.zeros(len(context), np.uint8); records = []
                for j, core in enumerate(cores):
                    fitted, record = continue_core(context, graph, core, epochs, stage_seed+10000*j, check)
                    following[core] = fitted; seen[core] += 1
                    np.save(path/f'stage{stage}-core{j}.f32.npy', fitted)
                    record.update(child=j, seed=stage_seed+10000*j); records.append(record)
                np.testing.assert_array_equal(seen, np.ones(len(context), np.uint8))
                assert sum(r['directed_core_edges'] for r in records) == records[0]['parent_directed_edges']
                points = following
                stages.append({'stage': stage, 'epochs': epochs, 'cores': records,
                               'core_row_epochs': sum(r['core_row_epochs'] for r in records),
                               'all_rows_assigned_once': True, 'context_updated_only_after_all4cores': True,
                               'seconds': time.monotonic()-start})
            else:
                if name == 'whole100' and w == 0:
                    canary = CANARY/key; cr = bind(canary)
                    checked(parent/'complete.json', cr['parent_receipt_sha256'])
                    checked(region_graph/'complete.json', cr['graph_receipt_sha256'])
                    points = np.load(canary/'all-core.f32.npy')
                    record = dict(cr['reference']); record.update(canary_reused=True, canary_receipt_sha256=sha(canary/'complete.json'))
                else:
                    points, record = continue_layout(points, graph, epochs, stage_seed, None, check)
                record.update(stage=stage, seed=stage_seed, core_row_epochs=len(points)*epochs); stages.append(record)
            assert np.isfinite(points).all(); np.save(path/f'stage{stage}-local.f32.npy', points)
        np.save(path/'local.f32.npy', points); np.save(path/'aligned.f64.npy', align(points, transform))
        cost = 100*len(original)+sum(r['core_row_epochs'] for r in stages)
        assert cost == 200*len(original)
        record = {'status': 'complete', 'utc': now(), 'case': name, 'schedule': schedule, 'blocked': blocked,
                  'stages': stages, 'total_row_epochs_with_parent': cost, 'alignment': transform,
                  'files': {p.name: sha(p) for p in path.glob('*.npy')},
                  'query_features_used_in_fit': False, 'Adam_state_reset_between_sweeps': len(schedule) > 1}
        write(path/'complete.json', record); cases[name] = record
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w,
              'seconds': time.monotonic()-started, 'rows': len(original), 'cases': cases,
              'parent_receipt_sha256': sha(parent/'complete.json'), 'graph_receipt_sha256': sha(region_graph/'complete.json'),
              'geometry_receipt_sha256': sha(geometry/'complete.json'), 'fallback_owned_rows': missing_count,
              'fallback_assignment': 'Nearest savedchildcenter inparent100aligned geometry;trainingonly',
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'allN_core_rows_covered': True,
              'same200N_row_epoch_budget_all4cases': True, 'candidate_quality_computed': False}
    write(folder/'complete.json', result); return result


def run():
    started = time.monotonic(); plan = read(H/'monet-full-context-fit-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    assert read(CANARY/'summary.json')['qualification_passed']
    records = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, (d, w)) for d in [2, 3] for w in range(16)]
        for future in as_completed(futures):
            records.append(future.result())
            write(OUT/'progress.json', {'status': 'fitting_full_parent_context', 'utc': now(),
                  'completed_regions': len(records), 'total_regions': 32, 'seconds': time.monotonic()-started})
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'regions': sorted(records, key=lambda r: (r['dimension'], r['window'])),
          'candidate_quality_computed': False, 'scope': 'Trainingonly fullparentcontext coreupdates. One100 or two50sweeps,matched whole100/whole50x2 controls;all200Nrowepochs includingparent100. Separate dynamic sourcepartition and largerregion studies remain distinct.'})


if __name__ == '__main__': run()
