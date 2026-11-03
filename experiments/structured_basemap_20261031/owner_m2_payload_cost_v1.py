"""Complete M2 final-view indexes and six-budget cached search/payload costs."""
from pathlib import Path
import gc
import pickle
import sys
import time
import traceback
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .architecture_rank_v1 import _expanded_radius
from .owner_r4_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def groups(labels):
    order = np.argsort(labels, kind='stable')
    starts = np.r_[0, np.flatnonzero(labels[order][1:] != labels[order][:-1])+1, len(order)]
    return [(int(labels[order[a]]), order[a:b]) for a, b in zip(starts[:-1], starts[1:])]


def run(spec, out):
    source = read(spec['source_result'])['result']
    books = read(spec['books_result'])['result']
    projection = read(spec['projection_result'])['result']
    cohorts = read(spec['cohorts_result'])['result']
    science = read(checked(spec['scientific']))
    profiles = read(spec['profile_result'])['result']['profiles']
    qi, qf = [array(source['roles']['query'][k]) for k in ('ids', 'families')]
    ri, rf = [array(source['roles']['reference'][k]) for k in ('ids', 'families')]
    root = {role: array(books['normalized'][role]['root']) for role in ('query', 'reference')}
    definitions = science['profiles']
    budgets = [15, 250, 2000, 100, 1000, 10000]
    if len(qi) != 4096 or len(ri) != 1000000 or len(definitions) != 18:
        raise ValueError('Original complete final M2 query/reference/profile roster required')
    records, index_records = {}, {}
    configurations = [('C', 'RQ'), ('A', 'RQ'), ('U', 'RQ'), ('root', 'RQ'), ('root', 'URT'), ('root', 'all'), ('root', 'H04'), ('root', 'H08')]
    for arm, router in configurations:
        name = arm+'-'+router
        start = time.monotonic()
        reference = query = None
        if arm != 'root':
            reference = array(projection['coordinates'][arm+'-u65536']['reference'])
            query = array(projection['coordinates'][arm+'-u65536']['query'])
        indices = {}
        def add(prefix, positions, values):
            indices[prefix] = (positions, cKDTree(values[positions].astype(np.float64), leafsize=16, copy_data=True, balanced_tree=True, compact_nodes=True))
        if router in ('RQ', 'URT', 'all'):
            add(0, np.arange(len(ri)), root['reference'])
        if router in ('RQ', 'URT'):
            active = array(books['registries'][router]['active'])
            paths = array(books['routes'][router]['reference']['paths'])
            for depth in range(3):
                values = root['reference'] if reference is None else reference[:, depth]
                for prefix, positions in groups(paths[:, depth]):
                    if active[prefix]:
                        add(prefix, positions, values)
        elif router.startswith('H0'):
            depth = router[2:]
            for prefix, positions in groups(array(cohorts['H0'][depth]['reference'])):
                add(prefix, positions, root['reference'])
        build_seconds = time.monotonic()-start
        filename = out/'scratch'/(name+'.pkl')
        start = time.monotonic()
        with filename.open('xb') as handle:
            pickle.dump(indices, handle, protocol=5)
        serialize_seconds = time.monotonic()-start
        serialized = dict(**bind(filename), bytes=filename.stat().st_size)
        del indices
        gc.collect()
        start = time.monotonic()
        with filename.open('rb') as handle:
            indices = pickle.load(handle)
        reload_seconds = time.monotonic()-start
        family_counts = {}
        for prefix, (positions, tree) in indices.items():
            f, count = np.unique(rf[positions], return_counts=True)
            family_counts[prefix] = dict(zip(f.tolist(), count.tolist()))
        index_records[name] = dict(serialized_index=serialized, build_seconds=build_seconds,
            serialization_seconds=serialize_seconds, reload_seconds=reload_seconds,
            named_views=len(indices), repeated_record_entries=sum(len(p) for p, _ in indices.values()),
            retired=True, scope='One shared all-depth index bundle per final head/router, including root fallback. Repeated entries across levels are charged; reuse across requested levels is not charged again. H0 bundles contain only their declared depth.')
        for definition in definitions:
            ident = definition['id']
            selected_case = (arm in ('C', 'A', 'U') and definition['arm'] == arm) or (arm == 'root' and router == 'RQ' and definition['arm'] == 'restricted-root') or (arm == 'root' and router == 'URT' and definition.get('router') == 'URT') or (router == 'all' and ident == 'root-all') or (router.startswith('H0') and ident == 'H0-depth'+router[2:]+'-root')
            if not selected_case:
                continue
            if router in ('RQ', 'URT'):
                selected = cohorts['selections'][router][str(definition['level'])]['query']
                prefix = array(selected['prefix'])
                depth = array(selected['depth'])
                coordinates = root['query'].copy()
                if query is not None:
                    rows = np.flatnonzero(depth > 0)
                    coordinates[rows] = query[rows, depth[rows]-1]
            elif router == 'all':
                prefix = np.zeros(len(qi), np.int64)
                coordinates = root['query']
            else:
                prefix = array(cohorts['H0'][router[2:]]['query'])
                coordinates = root['query']
            times = np.zeros((len(qi), 6), np.float64)
            returned = np.zeros((len(qi), 6), np.int64)
            boundaries = np.zeros((len(qi), 6), np.int64)
            payload = np.zeros(len(qi), np.int64)
            top = np.full((len(qi), 15), -1, np.int64)
            for row in range(len(qi)):
                owner = int(prefix[row])
                if owner not in indices:
                    continue
                positions, tree = indices[owner]
                excluded = family_counts[owner].get(int(qf[row]), 0)
                payload[row] = len(positions)-excluded
                for col, budget in enumerate(budgets):
                    start = time.monotonic()
                    count = min(budget, int(payload[row]))
                    k = min(count+excluded, len(positions))
                    if count and k:
                        distance, _ = tree.query(coordinates[row].astype(np.float64), k=k, workers=1)
                        radius = float(np.atleast_1d(distance)[-1])
                        local = np.asarray(tree.query_ball_point(coordinates[row].astype(np.float64), _expanded_radius(radius, 2), workers=1), np.int64)
                        candidate = positions[local]
                        legal = (ri[candidate] != qi[row]) & (rf[candidate] != qf[row])
                        candidate, local = candidate[legal], local[legal]
                        delta = tree.data[local]-coordinates[row].astype(np.float64)
                        squared = delta[:, 0]*delta[:, 0]+delta[:, 1]*delta[:, 1]
                        order = np.lexsort((ri[candidate], squared))
                        if len(order) < count:
                            raise ValueError('Index omitted eligible requested rows')
                        cutoff = squared[order[count-1]]
                        boundaries[row, col] = int((squared <= cutoff).sum())
                        choose = order[:count]
                        returned_ids = np.array(ri[candidate[choose]], copy=True)
                        returned_coordinates = np.array(tree.data[local[choose]], dtype=np.float32, copy=True)
                        returned[row, col] = len(returned_ids)
                        if col == 0:
                            top[row, :count] = returned_ids
                    times[row, col] = time.monotonic()-start
            expected = unbundle(profiles[ident]['profile'])
            if not np.array_equal(top, expected['map_top15_reference_ids']) or not np.array_equal(payload, expected['eligible_reference_count']):
                raise ValueError('Named-view exact top15 or family-excluded payload differs: '+ident)
            folder = out/'retained'/ident
            folder.mkdir()
            write(folder/'measurements.json', bundle(folder/'measurements.npz', dict(seconds=times, returned_rows=returned, boundary_rows=boundaries, payload_rows=payload)))
            records[ident] = dict(definition=definition, index_bundle=name, budgets=budgets,
                measurements=bind(folder/'measurements.json'), profile=profiles[ident]['profile'],
                search_seconds_total=times.sum(axis=0).tolist(), search_seconds_quantiles={str(p):np.quantile(times, p, axis=0, method='higher').tolist() for p in (.5, .9, .95, .99, 1)},
                payload_mean=float(payload.mean()), payload_quantiles={str(p):int(np.quantile(payload, p, method='higher')) for p in (0, .5, .9, .95, .99, 1)},
                mean_returned_rows=returned.mean(axis=0).tolist(), detail_ID_coordinate_bytes_per_row=16,
                optional_retained_overview_additional_coordinate_bytes_per_row=8,
                exact_all4096_top15_and_payload_profile_parity=True)
            write(out/'progress.json', dict(completed=list(records)))
        filename.unlink()
        del indices, reference, query
        gc.collect()
    if set(records) != {d['id'] for d in definitions}:
        raise ValueError('Missing original final profile cost case')
    return dict(cases=records, index_bundles=index_records, scientific=spec['scientific'],
        scope='All18 final deployed-map/control definitions, full clean1M and4096dev queries, six original budgets. Shared all-depth index bundles charged once per head/router. Exact FP64 top15 stable-ID output and legal payload match original full profiles; full cutoff ties fetched before deterministic output prefix. Quality still uses its own fractional map-tie law. All eligible references use the query-selected named depth function, never their own point fallback. Cost includes index/serialization/reload and six independent searches plus host ID/coordinate gathers; excludes canonical-input placement, source encoder, network transfer and browser. OS cache uncontrolled; no disk-cold or hardware-independent performance claim.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    started = time.monotonic()
    try:
        result = run(spec, out)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
