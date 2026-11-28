"""Concrete complete named-view indexes and serialized payloads for M2 overlap."""
from pathlib import Path
import gc
import hashlib
import os
import pickle
import resource
import sys
import time
import traceback
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .architecture_rank_v1 import _expanded_radius
from .point_payload_v1 import encode, decode, ROW


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def rss():
    return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')


def run(spec, out):
    scored = read(checked(spec['profiles_binding']))['result']
    prepared = read(checked(scored['preparation']))['result']
    source = read(checked(prepared['source']))['result']
    qi, qf = [array(source['roles']['query'][key]) for key in ('ids', 'families')]
    ri, rf = [array(source['roles']['reference'][key]) for key in ('ids', 'families')]
    if len(qi) != 4096 or len(ri) != 1000000 or len(np.intersect1d(qi, ri)) or len(np.intersect1d(qf, rf)):
        raise ValueError('Full original clean 4096/1M disjoint roles required')
    roots = {role: array(prepared['normalized'][role]['root']) for role in ('query', 'reference')}
    core = {role: array(prepared['routes'][role]['core']) for role in ('query', 'reference')}
    auxiliary = array(prepared['routes']['reference']['auxiliary_TON'])
    active = array(prepared['active'])
    projected = read(spec['projection_result'])['result'] if spec.get('projection_result') else None
    if projected is not None and (projected['pilot'] or projected['preparation'] != scored['preparation']):
        raise ValueError('Production projection must match frozen preparation')
    records = {}
    if spec.get('reuse_root_index'):
        old = read(checked(spec['reuse_root_index']))['result']
        if old['preparation'] != scored['preparation']:
            raise ValueError('Inherited root index belongs to different frozen memberships')
        for name, record in old['cases'].items():
            if name.endswith('-head'):
                raise ValueError('Only unchanged root controls can reuse measured index results')
            expected = unbundle(scored['profiles'][name]['profile'])
            saved = unbundle(record['measurements'])
            if not np.array_equal(saved['top15_ids'], expected['map_top15_reference_ids']) or not np.array_equal(saved['payload_rows'], expected['eligible_reference_count']):
                raise AssertionError('Reused root output identity differs')
            records[name] = dict(record, reused_prior_measurement=True, source_index_result=spec['reuse_root_index'])
    for name, rec in scored['profiles'].items():
        if name in records:
            continue
        head = name.endswith('-head')
        arm = name.split('-')[0]
        reference, query = None, roots['query']
        model = None
        if head:
            if projected is None:
                raise ValueError('Missing full head projections')
            key = arm+'-u'+str(spec['successful_updates'])
            reference = array(projected['coordinates'][key]['reference'])
            query = array(projected['coordinates'][key]['query'])[:, 0]
            model = projected['models'][key]
        indices = {}
        begun = time.monotonic()
        allrows = np.arange(len(ri))
        indices[-1] = (allrows, cKDTree(roots['reference'].astype(np.float64), leafsize=16,
                          copy_data=True, compact_nodes=True, balanced_tree=True))
        if name != 'root-all':
            aux = np.full(len(ri), -1, np.int16) if arm == 'B' else auxiliary[:, ('T', 'O', 'N').index(arm)]
            for view in np.flatnonzero(active):
                positions = np.flatnonzero((core['reference'] == view) | (aux == view))
                if not len(positions):
                    indices[int(view)] = (positions, None)
                    continue
                coordinates = roots['reference'][positions].copy() if reference is None else reference[positions, 0].copy()
                if head and arm != 'B':
                    spilled = aux[positions] == view
                    coordinates[spilled] = reference[positions[spilled], 1]
                indices[int(view)] = (positions, cKDTree(coordinates.astype(np.float64), leafsize=16,
                    copy_data=True, compact_nodes=True, balanced_tree=True))
        build = time.monotonic()-begun
        temporary = out/'scratch'/(name+'.pkl')
        begun = time.monotonic()
        with temporary.open('xb') as handle:
            pickle.dump(indices, handle, protocol=5)
        serialization = time.monotonic()-begun
        serialized = dict(**bind(temporary), bytes=temporary.stat().st_size)
        del indices
        gc.collect()
        begun = time.monotonic()
        with temporary.open('rb') as handle:
            indices = pickle.load(handle)
        reload_seconds = time.monotonic()-begun
        loaded_rss = rss()
        expected = unbundle(rec['profile'])
        requested = expected['requested_budget']
        times = np.zeros((4096, 6), np.float64)
        encode_times, decode_times = np.zeros_like(times), np.zeros_like(times)
        returned, boundaries, encoded_bytes = (np.zeros((4096, 6), np.int64) for _ in range(3))
        payload = np.zeros(4096, np.int64)
        top = np.full((4096, 15), -1, np.int64)
        digest = hashlib.sha256()
        examples = {}
        for row in range(4096):
            view = -1 if name == 'root-all' else int(core['query'][row])
            positions, tree = indices[view]
            payload[row] = len(positions)
            point = query[row].astype(np.float64)
            for col, budget in enumerate(requested[row]):
                begun = time.monotonic()
                count = min(int(budget), len(positions))
                chosen = np.empty(0, np.int64)
                ids = np.empty(0, np.int64)
                detail = np.empty((0, 2), np.float32)
                if count:
                    distance, _ = tree.query(point, k=count, workers=1)
                    local = np.asarray(tree.query_ball_point(point, _expanded_radius(float(np.atleast_1d(distance)[-1]), 2), workers=1), np.int64)
                    candidates = positions[local]
                    delta = tree.data[local]-point
                    squared = delta[:, 0]*delta[:, 0]+delta[:, 1]*delta[:, 1]
                    order = np.lexsort((ri[candidates], squared))
                    if len(order) < count:
                        raise AssertionError('Index omitted requested eligible rows')
                    boundaries[row, col] = int((squared <= squared[order[count-1]]).sum())
                    take = order[:count]
                    chosen = candidates[take]
                    ids = np.array(ri[chosen], copy=True)
                    detail = np.array(tree.data[local[take]], dtype=np.float32, copy=True)
                returned[row, col] = count
                if col == 0:
                    top[row, :count] = ids
                times[row, col] = time.monotonic()-begun
                begun = time.monotonic()
                blob = encode(dict(preparation=scored['preparation'], model=model, map=name,
                                   reference_panel='clean1M', query_stable_id=int(qi[row]),
                                   requested_budget=int(budget)), ids, roots['reference'][chosen], detail, view)
                encode_times[row, col] = time.monotonic()-begun
                encoded_bytes[row, col] = len(blob)
                begun = time.monotonic()
                header, decoded = decode(blob)
                decode_times[row, col] = time.monotonic()-begun
                if (not np.array_equal(decoded['stable_id'], ids) or
                    not np.array_equal(decoded['overview'].view(np.uint32), roots['reference'][chosen].view(np.uint32)) or
                    not np.array_equal(decoded['detail'].view(np.uint32), detail.view(np.uint32)) or
                    not np.all(decoded['chart'] == view)):
                    raise AssertionError('Complete payload roundtrip differs')
                digest.update(blob)
                if row == 0:
                    path = out/'retained'/f'{name}-B{int(budget)}.bin'
                    path.write_bytes(blob)
                    examples[str(int(budget))] = dict(**bind(path), bytes=len(blob))
        if not np.array_equal(top, expected['map_top15_reference_ids']) or not np.array_equal(payload, expected['eligible_reference_count']) or not np.array_equal(returned, expected['actual_budget']):
            raise AssertionError('Complete top15/payload/budget profile identity differs: '+name)
        path = out/'retained'/(name+'-measurements.json')
        write(path, bundle(path.with_suffix('.npz'), dict(search_seconds=times, encode_seconds=encode_times,
            decode_seconds=decode_times, returned_rows=returned, boundary_rows=boundaries,
            payload_rows=payload, encoded_bytes=encoded_bytes, top15_ids=top)))
        records[name] = dict(profile=rec['profile'], model=model, measurements=bind(path),
            build_seconds=build, serialization_seconds=serialization, reload_seconds=reload_seconds,
            serialized_index=serialized, index_retired=True, named_views=len(indices),
            repeated_reference_entries=sum(len(p) for p, _ in indices.values()),
            index_loaded_process_RSS_bytes=loaded_rss,
            cumulative_numerical_process_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            search_seconds_quantiles={str(q):np.quantile(times, q, axis=0, method='linear').tolist() for q in (.5, .95, .99)},
            encode_seconds_quantiles={str(q):np.quantile(encode_times, q, axis=0, method='linear').tolist() for q in (.5, .95, .99)},
            decode_seconds_quantiles={str(q):np.quantile(decode_times, q, axis=0, method='linear').tolist() for q in (.5, .95, .99)},
            payload_bytes_mean=encoded_bytes.mean(0).tolist(), payload_record_bytes=ROW.itemsize,
            payload_stream_sha256=digest.hexdigest(), examples=examples,
            exact_all_24576_responses_and_profile_top15_payload_budget=True)
        temporary.unlink()
        del indices, reference, expected
        gc.collect()
        write(out/'progress.json', dict(complete_cases=list(records)))
    return dict(scientific=spec['scientific'], preparation=scored['preparation'], profiles=spec['profiles_binding'],
                cases=records, reuse_root_index=spec.get('reuse_root_index'),
                scope='Complete point-selected indexes include the full root fallback plus every active named view. All clean1M references eligible in a selected view use that view coordinate, including spilled rows. Original4096 development queries are stable-ID and family-disjoint from reference, explicitly checked. Six independent budget searches fetch complete boundary ties before stable-ID serialization. Payload includes ID/overview/detail/chart/header. Timers separate index build/serialization/reload, search/gather, encoding and decode; roundtrip verification is charged in task CPU outside decode timer. Loaded RSS is whole numerical process, with source/profile/coordinate arrays; peak is cumulative across cases. OS cache uncontrolled, no disk-cold, browser/network or raw-text encoder claim. Root-control reuse carries exact earlier observations without charging execution twice.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    begun = time.monotonic()
    try:
        result = run(spec, out)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
                                     scientific_rejection=False, elapsed_seconds=time.monotonic()-begun))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
