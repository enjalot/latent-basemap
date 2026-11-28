"""Measure final R4 display indexes and all original six-budget payloads."""
from pathlib import Path
import gc
import hashlib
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
from .owner_m2_payload_cost_v1 import groups
from .architecture_rank_v1 import _expanded_radius
from .point_payload_v1 import encode, decode, ROW


PRODUCTS = ('root-all', 'root-width2-full', 'root-width32-full')


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def rss_bytes():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('Linux resident memory observation unavailable')


def measure_panel(spec, out, cached, routes, definition, panel, indices, family_counts,
                  ri, rf, root_reference, release):
    name = definition['id']
    ident = name + '--' + panel
    qrole, n = ('fitted_A', 512) if panel == 'fitted' else ('dev', 2048 if panel == 'clean' else 512)
    profiles = read(spec['profile_results'][panel])['result']['profiles']
    expected = unbundle(profiles[ident]['profile'])
    qi, qf = [array(cached['roles'][qrole][k])[:n] for k in ('ids', 'families')]
    qm = array(cached['coordinates'][qrole]['root2'])[:n]
    membership = definition['membership']
    qc = np.zeros(n, np.int32) if membership is None else array(routes['memberships'][membership][qrole])[:n]
    requested = expected['requested_budget']
    if requested.shape != (n, 6):
        raise ValueError('Original full query roster and six budgets required')
    search = np.zeros((n, 6), np.float64)
    encode_seconds = np.zeros((n, 6), np.float64)
    returned = np.zeros((n, 6), np.int64)
    boundary_rows = np.zeros((n, 6), np.int64)
    payload_bytes = np.zeros((n, 6), np.int64)
    eligible = np.zeros(n, np.int64)
    top = np.full((n, 15), -1, np.int64)
    digest = hashlib.sha256()
    examples = {}
    for row in range(n):
        chart = int(qc[row])
        if chart not in indices:
            raise ValueError('Qualified final chart has no reference posting list')
        positions, tree = indices[chart]
        excluded = family_counts[chart].get(int(qf[row]), 0)
        eligible[row] = len(positions) - excluded
        query = qm[row].astype(np.float64)
        for col, budget in enumerate(requested[row]):
            started = time.monotonic()
            selected = np.empty(0, np.int64)
            ids = np.empty(0, np.uint64)
            coordinates = np.empty((0, 2), np.float32)
            count = min(int(budget), int(eligible[row]))
            k = min(count + excluded, len(positions))
            if count and k:
                distance, _ = tree.query(query, k=k, workers=1)
                radius = _expanded_radius(float(np.atleast_1d(distance)[-1]), 2)
                local = np.asarray(tree.query_ball_point(query, radius, workers=1), np.int64)
                candidate = positions[local]
                legal = (ri[candidate] != qi[row]) & (rf[candidate] != qf[row])
                candidate, local = candidate[legal], local[legal]
                delta = tree.data[local] - query
                squared = delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1]
                order = np.lexsort((ri[candidate], squared))
                if len(order) < count:
                    raise AssertionError('Index omitted eligible budget rows')
                boundary_rows[row, col] = int((squared <= squared[order[count - 1]]).sum())
                chosen = order[:count]
                selected = candidate[chosen]
                ids = np.array(ri[selected], copy=True)
                coordinates = np.array(tree.data[local[chosen]], dtype=np.float32, copy=True)
                returned[row, col] = len(ids)
                if col == 0:
                    top[row, :count] = ids
            search[row, col] = time.monotonic() - started
            started = time.monotonic()
            blob = encode(dict(release=release, map=name, reference_panel=panel,
                               query_stable_id=int(qi[row]), requested_budget=int(budget)),
                          ids, root_reference[selected], coordinates, chart)
            encode_seconds[row, col] = time.monotonic() - started
            payload_bytes[row, col] = len(blob)
            header, decoded = decode(blob)
            if (not np.array_equal(decoded['stable_id'], ids)
                    or not np.array_equal(decoded['overview'].view(np.uint32), root_reference[selected].view(np.uint32))
                    or not np.array_equal(decoded['detail'].view(np.uint32), coordinates.view(np.uint32))
                    or not np.all(decoded['chart'] == chart)):
                raise AssertionError('R4 full display payload did not roundtrip')
            digest.update(blob)
            if row == 0:
                example = out / 'retained' / f'{ident}-B{int(budget)}.bin'
                with example.open('xb') as handle:
                    handle.write(blob)
                examples[str(int(budget))] = bind(example)
    if (not np.array_equal(top, expected['map_top15_reference_ids'])
            or not np.array_equal(eligible, expected['eligible_reference_count'])
            or not np.array_equal(returned, expected['actual_budget'])):
        raise AssertionError('Original top15, payload or actual budget differs: ' + ident)
    folder = out / 'retained' / ident
    folder.mkdir()
    write(folder / 'measurements.json', bundle(folder / 'measurements.npz', dict(
        search_seconds=search, serialization_seconds=encode_seconds, returned_rows=returned,
        boundary_rows=boundary_rows, eligible_reference_count=eligible,
        requested_budget=requested, serialized_payload_bytes=payload_bytes)))
    return dict(map=definition, panel=panel, queries=n, references=len(ri),
                index_key=name + '--' + ('reference_clean' if panel == 'clean' else 'train_A_1000000'),
                profile=profiles[ident]['profile'], measurements=bind(folder / 'measurements.json'),
                budget_labels=expected['budget_labels'].tolist(),
                requested_budgets=np.unique(requested, axis=0).tolist(),
                search_seconds_total=search.sum(0).tolist(),
                search_seconds_quantiles={str(p): np.quantile(search, p, axis=0, method='higher').tolist()
                                          for p in (.5, .9, .95, .99, 1)},
                serialization_seconds_total=encode_seconds.sum(0).tolist(),
                serialization_seconds_quantiles={str(p): np.quantile(encode_seconds, p, axis=0, method='higher').tolist()
                                                 for p in (.5, .95, .99, 1)},
                mean_payload_bytes=payload_bytes.mean(0).tolist(), maximum_payload_bytes=payload_bytes.max(0).tolist(),
                mean_returned_rows=returned.mean(0).tolist(), eligible_count_mean=float(eligible.mean()),
                row_bytes=ROW.itemsize, examples=examples, all_responses_sha256=digest.hexdigest(),
                all_payloads_roundtripped=True, exact_all_query_top15_payload_and_budget_parity=True,
                worker_cumulative_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def run(spec, out):
    cached = read(spec['source_cache_result'])['result']
    routes = read(spec['routes_result'])['result']
    scoring = read(checked(spec['scoring']))
    release = dict(source_cache=bind(spec['source_cache_result']), routing=bind(spec['routes_result']))
    records, index_records = {}, {}
    for rrole, panels in [('reference_clean', ('clean',)), ('train_A_1000000', ('fitted', 'unseen_fitted'))]:
        ri, rf = [array(cached['roles'][rrole][k]) for k in ('ids', 'families')]
        if len(ri) != 1000000 or len(rf) != 1000000:
            raise ValueError('Full original million-reference population required')
        root_reference = array(cached['coordinates'][rrole]['root2'])
        for name in PRODUCTS:
            definition = next(v for v in scoring['maps'] if v['id'] == name)
            membership = definition['membership']
            baseline_rss = rss_bytes()
            started = time.monotonic()
            rc = np.zeros(len(ri), np.int32) if membership is None else array(routes['memberships'][membership][rrole])
            indices = {chart: (pos, cKDTree(root_reference[pos].astype(np.float64), leafsize=16,
                                           copy_data=True, balanced_tree=True, compact_nodes=True))
                       for chart, pos in groups(rc)}
            build_seconds = time.monotonic() - started
            key = name + '--' + rrole
            temp = out / 'scratch' / (key + '.pkl')
            started = time.monotonic()
            with temp.open('xb') as handle:
                pickle.dump(indices, handle, protocol=5)
            serialize_seconds = time.monotonic() - started
            serialized = dict(**bind(temp), bytes=temp.stat().st_size)
            del indices
            gc.collect()
            started = time.monotonic()
            with temp.open('rb') as handle:
                indices = pickle.load(handle)
            reload_seconds = time.monotonic() - started
            loaded_rss = rss_bytes()
            family_counts = {}
            for chart, (positions, tree) in indices.items():
                families, counts = np.unique(rf[positions], return_counts=True)
                family_counts[chart] = dict(zip(families.tolist(), counts.tolist()))
            index_records[key] = dict(map=definition, reference_role=rrole, references=len(ri),
                reference_coordinates=cached['coordinates'][rrole]['root2'],
                reference_ids=cached['roles'][rrole]['ids'], reference_families=cached['roles'][rrole]['families'],
                reference_memberships=None if membership is None else routes['memberships'][membership][rrole],
                serialized_index=serialized, build_seconds=build_seconds, serialize_seconds=serialize_seconds,
                reload_seconds=reload_seconds, baseline_worker_RSS_bytes=baseline_rss,
                loaded_worker_RSS_bytes=loaded_rss, worker_RSS_with_family_counts_bytes=rss_bytes(),
                tree_coordinate_bytes=sum(t.data.nbytes for _, t in indices.values()),
                tree_index_bytes=sum(t.indices.nbytes for _, t in indices.values()),
                posting_bytes=sum(p.nbytes for p, _ in indices.values()),
                serialized_index_retired_after_measurement=True,
                memory_scope='Observed whole worker RSS includes interpreter, arrays, allocator history and all loaded indexes. Differences are diagnostic, not isolated native allocator peaks.')
            for panel in panels:
                records[name + '--' + panel] = measure_panel(spec, out, cached, routes, definition, panel,
                    indices, family_counts, ri, rf, root_reference, release)
                write(out / 'progress.json', dict(completed=list(records)))
            temp.unlink()
            del indices, family_counts, rc
            gc.collect()
        del ri, rf, root_reference
    if len(records) != 9 or len(index_records) != 6:
        raise AssertionError('Three final products, three panels and both reference indexes required')
    return dict(cases=records, indexes=index_records, scientific=spec['scientific'], scoring=spec['scoring'],
                scope='Saved final global/root-width2/root-width32 displays; 3 original query panels and all 6 budgets. Index build/serialization/reload measured once per product and reference population. Search includes deterministic eligible-ID and FP32 coordinate gathering; encoding adds stableID, duplicated fixed-root overview/detail, chart and release metadata. Scientific fractional ties remain unchanged. Full payloads roundtripped; examples/digest retained. OS page cache uncontrolled; no network/browser or new placement timing. Repeatable indexes retired with identities and original rebuild sources; hidden diagnostic code indexes and half states are not final deployment products.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    started = time.monotonic()
    try:
        result = run(spec, out)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
              scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
