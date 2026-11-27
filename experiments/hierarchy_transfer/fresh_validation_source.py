"""Compute query-only source truth and routes, with old-query replay mode."""
import argparse
import gc
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, OA, PRIOR, guard, now, read, write, sha
from fresh_validation_math import Workflow, subset_truth, geometry_labels, fixtures, key
from source_search import support_neighbors, source_truth
from gpu import Lease


def qualified_neighbors(reference, queries, lease, folder):
    assert len(queries)
    # Legacy independent witness indices require at least sixteen rows.
    padded = queries if len(queries) >= 16 else np.concatenate(
        [queries, np.repeat(queries[:1], 16-len(queries), axis=0)])
    nn, cos, qualification = support_neighbors(reference, padded, lease, folder)
    return nn[:len(queries)], cos[:len(queries)], {
        **qualification, 'real_queries': len(queries), 'padded_repeated_first_query': len(padded)-len(queries)}


def metadata(w, name, roles, positions, rows):
    from cohorts import text_metadata
    import pyarrow.dataset as ds
    if name.startswith('monet'):
        sources = w.local_array(roles, 'query-source.u8.npy')[positions]
        path = PRIOR/'monet-identity-metadata-v1/summary.json'
        w.bind(path)
        names = read(path)['source_names']
        return {'source': [names[int(s)] for s in sources]}, [{'path': str(path), 'sha256': sha(path)}]
    if name == 'openalex':
        directory = OA/'candidate-pool/metadata'
        table = ds.dataset(directory, format='parquet').to_table(
            columns=['store_row', 'field', 'year', 'type'],
            filter=ds.field('store_row').isin(rows.tolist()), use_threads=False)
        lookup = {int(x['store_row']): x for x in table.to_pylist()}
        assert len(lookup) == len(rows)
        ordered = [lookup[int(x)] for x in rows]
        labels = {'field': [str(x.get('field') or 'unknown') for x in ordered],
                  'type': [str(x.get('type') or 'unknown') for x in ordered],
                  'decade': [str(int(x['year'])//10*10)+'s' if x.get('year') else 'unknown' for x in ordered]}
        return labels, [{'directory': str(directory), 'matched_rows': len(rows),
                         'row_role_sha256': w.bind(roles/'query-rows.u32.npy')}]
    training = w.receipt(H/'training-panels-v1'/name)
    return text_metadata(name, training['source'], rows)


def one(w, name, out, lease):
    tick = time.monotonic()
    folder = out/name; folder.mkdir()
    pop = w.populations[name]
    role, positions, families = w.query_role(name)
    queries = np.array(w.local_array(role, 'query-vectors.f32.npy')[positions])
    rows = np.array(w.local_array(role, 'query-rows.u32.npy')[positions])
    training = w.array(pop['training_vectors'])
    references = w.array(pop['reference_vectors'])
    recipes = [r for r in w.recipes if r['name'] == name]
    support_sizes = sorted({65536} | {r['support_prefix_rows'] for r in recipes})
    searches, replay = {}, []
    for size in support_sizes:
        root = folder/f'support{size}'; root.mkdir()
        t = time.monotonic()
        if size == 1048576:
            from fresh_support_scale import neighbors as million_neighbors
            nn, cos, check = million_neighbors(w, name, queries, positions, w.mode, root, lease)
        else:
            nn, cos, check = qualified_neighbors(training[:size], queries, lease, root)
        np.save(root/'nearest.i32.npy', nn); np.save(root/'cosine.f64.npy', cos)
        if w.mode == 'development_canary':
            stage, offset = {65536: ('source-search-v1', 262144),
                             262144: ('large-source-search-v1', 262144),
                             1048576: ('million-support-source-v2', 1048576)}[size]
            old = H/stage/name
            np.testing.assert_array_equal(nn, w.local_array(old, 'nearest-support.i32.npy')[offset+positions])
            np.testing.assert_array_equal(cos, w.local_array(old, 'support-cosine.f64.npy')[offset+positions])
            replay.append({'support_rows': size, 'queries': len(queries), 'NN30_and_FP64_cosine_bit_exact': True})
        receipt = {'status': 'complete', 'utc': now(), 'support_rows': size,
                   'queries': len(queries), 'qualification': check, 'seconds': time.monotonic()-t,
                   'files': {p.name: sha(p) for p in root.glob('*.npy')}}
        write(root/'complete.json', receipt)
        searches[size] = (nn, cos)
    t = time.monotonic()
    ids, mass, ip, truth_check = source_truth(references, queries, lease)
    truth_seconds = time.monotonic()-t
    for f, a in [('truth-indptr.i64.npy', ip), ('truth-indices.i32.npy', ids),
                 ('truth-weights.f64.npy', mass), ('query-family.npy', families),
                 ('query-rows.u32.npy', rows), ('role-positions.i32.npy', positions)]:
        np.save(folder/f, a)
    if w.mode == 'development_canary':
        old = H/'source-search-v1'/name
        oldtruth = subset_truth(w.local_array(old, 'truth-indptr.i64.npy'),
                               w.local_array(old, 'truth-indices.i32.npy'),
                               w.local_array(old, 'truth-weights.f64.npy'), positions)
        for a, b in zip((ip, ids, mass), oldtruth): np.testing.assert_array_equal(a, b)
        replay.append({'source_truth_ID_mass_and_offsets_bit_exact': True})
    labels, metadata_bindings = metadata(w, name, role, positions, rows)
    profile_root = H/'profiles-v1'/name
    profile = w.receipt(profile_root)
    geometry, descriptors, thresholds = geometry_labels(*searches[65536],
        w.local_array(profile_root, 'neighbors.i32.npy'), profile)
    labels.update(geometry)
    if w.mode == 'development_canary':
        old = H/'cohorts-v1'/name
        cr = w.receipt(old); w.bind(old/'labels.json', cr['files']['labels.json'])
        previous = read(old/'labels.json')
        assert set(previous) == set(labels)
        for axis, values in labels.items():
            assert values == [previous[axis][int(i)] for i in positions], (name, axis)
        for feature, values in descriptors.items():
            np.testing.assert_array_equal(values, w.local_array(old, f'query-{feature}.f64.npy')[positions])
        replay.append({'all_metadata_and_geometry_cohorts_bit_exact': True})
    write(folder/'labels.json', labels)
    for feature, values in descriptors.items(): np.save(folder/f'query-{feature}.f64.npy', values)
    fine_receipts, boundary_bindings = [], {}
    for d in sorted({r['dimension'] for r in recipes}):
        owner = w.local_array(H/'parent-maps-v2'/f'{name}-{d}d', 'owner.i16.npy')
        labels15 = owner[searches[65536][0][:, :15]]
        fraction = np.stack([(labels15 == k).mean(1) for k in range(16)], axis=1).max(1)
        boundary = fraction < .8
        np.save(folder/f'boundary-{d}d.bool.npy', boundary)
        if w.mode == 'development_canary':
            old = H/'static-evaluation-v2'/f'{name}-{d}d'
            np.testing.assert_array_equal(boundary, w.local_array(old, 'query-boundary.bool.npy')[positions])
        boundary_bindings[str(d)] = {'rule': 'original65Kparent:maximum_source15_owner_fraction<.8',
                                    'queries': int(boundary.sum())}
    for recipe in [r for r in recipes if r['kind'] == 'fine_parent_policy']:
        # Pure source-space routing; no fresh coordinates or quality enter it.
        from scaled_math import route_majority
        root = folder/f"{recipe['dimension']}d-{recipe['label']}"; root.mkdir()
        route, fraction = route_majority(w.array(recipe['owner']), searches[recipe['support_prefix_rows']][0])
        np.save(root/'route.u8.npy', route); np.save(root/'majority.f64.npy', fraction)
        if w.mode == 'development_canary':
            np.testing.assert_array_equal(route, w.array(recipe['reference_and_development_route'])[262144+positions])
        local = []
        for window in recipe['windows']:
            lease.check(); number = window['window']; dest = root/f'w{number:02d}'; dest.mkdir()
            assigned = np.flatnonzero(route == number).astype(np.int32)
            np.save(dest/'assigned.i32.npy', assigned)
            t = time.monotonic()
            if len(assigned):
                indices = w.array(window['training_indices'])
                nn, cos, check = qualified_neighbors(training[indices], queries[assigned], lease, dest)
                if w.mode == 'development_canary':
                    old_positions = w.array(window['development_assigned_positions'])
                    selected = np.searchsorted(old_positions, 262144+positions[assigned])
                    np.testing.assert_array_equal(old_positions[selected], 262144+positions[assigned])
                    np.testing.assert_array_equal(nn, w.array(window['development_nearest'])[selected])
                    np.testing.assert_array_equal(cos, w.array(window['development_cosine'])[selected])
            else:
                nn, cos = np.empty((0, 30), np.int32), np.empty((0, 30), np.float64)
                check = {'empty_assignment': True}
            np.save(dest/'nearest.i32.npy', nn); np.save(dest/'cosine.f64.npy', cos)
            record = {'status': 'complete', 'utc': now(), 'window': number, 'queries': len(assigned),
                      'qualification': check, 'seconds': time.monotonic()-t,
                      'files': {p.name: sha(p) for p in dest.glob('*.npy')}}
            write(dest/'complete.json', record); local.append(record)
        record = {'status': 'complete', 'utc': now(), 'recipe_key': key(recipe), 'windows': local,
                  'files': {p.name: sha(p) for p in root.glob('*.npy')},
                  'development_route_and_assigned_NN_bit_exact': w.mode == 'development_canary'}
        write(root/'complete.json', record)
        fine_receipts.append({'path': str(root/'complete.json'), 'sha256': sha(root/'complete.json')})
    record = {'status': 'complete', 'utc': now(), 'mode': w.mode, 'name': name,
              'queries': len(queries), 'references': len(references), 'support_sizes': support_sizes,
              'truth_qualification': truth_check, 'truth_seconds': truth_seconds,
              'source_metadata_bindings': metadata_bindings, 'training_thresholds': thresholds,
              'boundary': boundary_bindings, 'development_replays': replay, 'fine_receipts': fine_receipts,
              'source_role_receipt_sha256': w.bind(role/'complete.json'),
              'files': {p.name: sha(p) for p in folder.iterdir() if p.suffix in ['.npy', '.json']},
              'seconds': time.monotonic()-tick, 'map_outcomes_read': w.mode == 'development_canary',
              'fresh_map_outcomes_computed': False}
    write(folder/'complete.json', record)
    del training, references, queries
    gc.collect(); torch.cuda.empty_cache()
    return {'name': name, 'receipt_sha256': sha(folder/'complete.json'), 'seconds': record['seconds']}


def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT'])
    w = Workflow(intent_name); write(out/'intent.json', w.intent)
    write(out/'fixtures.json', fixtures())
    # This records the successful gate before the first fresh vector read.
    write(out/'opening-gate.json', {'status': 'passed', 'utc': now(), 'mode': w.mode,
        'intent_sha256': w.intent_sha, 'opening_contract': w.intent.get('opening_contract'),
        'fresh_vectors_read_before_this_receipt': False})
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = []
    with threadpool_limits(limits=2), Lease('hierarchy-transfer-fresh-source-'+w.mode) as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for name in w.populations:
            records.append(one(w, name, out, lease))
            write(out/'progress.json', {'status': 'source_replay' if w.mode == 'development_canary' else 'fresh_source',
                'utc': now(), 'complete': len(records), 'total': len(w.populations)})
            print({'completed': name, 'mode': w.mode, 'seconds': records[-1]['seconds']}, flush=True)
    write(out/'bindings.json', w.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'mode': w.mode,
        'seconds': time.monotonic()-tick, 'populations': records, 'recipes': len(w.recipes),
        'intent_sha256': w.intent_sha, 'bindings_sha256': sha(out/'bindings.json'),
        'fresh_vectors_source_truth_opened': w.mode == 'fresh', 'fresh_map_outcomes_computed': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--intent-name', required=True)
    run(parser.parse_args().intent_name)
