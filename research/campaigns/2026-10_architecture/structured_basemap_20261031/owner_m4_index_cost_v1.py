"""Full M4 named-view indexes and original-budget payload costs at both tiers."""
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
from .owner_m2_payload_cost_v1 import groups
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def run(spec, out):
    source = read(checked(spec['source_result']))['result']
    projection = read(spec['projection_result'])['result']
    policy = read(spec['policy_result'])['result']
    utility = read(spec['utility_result'])['result']
    qi, qf = [array(source['roles']['query'][k]) for k in ('ids', 'families')]
    qo = array(projection['owners']['query'])
    if len(qi) != 4096:
        raise ValueError('Original full query panel required')
    records, indexes = {}, {}
    for tier in (65536, 262144):
        profiles = read(spec['profile_results'][str(tier)])['result']['profiles']
        ri, rf = [array(source['roles']['reference'][k])[:tier] for k in ('ids', 'families')]
        ro = array(projection['owners']['reference'])[:tier]
        if len(ri) != tier or len(ro) != tier:
            raise ValueError('Original reference tier required')
        for bank in ('F0-all', 'F0-filter', 'W0', 'W+', 'W-released', 'I', 'D'):
            begun = time.monotonic()
            if bank.startswith('F0'):
                qm = array(projection['root']['query'])[:, None, :]
                rm = array(projection['root']['reference'])[:tier, None, :]
                local = bank == 'F0-filter'
            elif bank == 'W-released':
                selection = np.asarray(utility['wide_release']['selected'], np.int64)
                qm = array(projection['maps']['W0']['query']).copy()
                rm = array(projection['maps']['W0']['reference'])[:tier].copy()
                qother = array(projection['maps']['W+']['query'])
                rother = array(projection['maps']['W+']['reference'])[:tier]
                qm[selection[qo] == 1] = qother[selection[qo] == 1]
                rm[selection[ro] == 1] = rother[selection[ro] == 1]
                del qother, rother
                local = True
            else:
                qm = array(projection['maps'][bank]['query'])
                rm = array(projection['maps'][bank]['reference'])[:tier]
                local = True
            qowner = qo if local else np.zeros(len(qi), np.int32)
            rowner = ro if local else np.zeros(len(ri), np.int32)
            members = groups(rowner)
            indices = {}
            for view in range(rm.shape[1]):
                for owner, positions in members:
                    indices[(owner, view)] = (positions, cKDTree(rm[positions, view].astype(np.float64), leafsize=16, copy_data=True, balanced_tree=True, compact_nodes=True))
            build_seconds = time.monotonic()-begun
            bundle_name = str(tier)+'-'+bank
            filename = out/'scratch'/(bundle_name+'.pkl')
            begun = time.monotonic()
            with filename.open('xb') as handle:
                pickle.dump(indices, handle, protocol=5)
            serialize_seconds = time.monotonic()-begun
            serialized = dict(**bind(filename), bytes=filename.stat().st_size)
            del indices
            gc.collect()
            begun = time.monotonic()
            with filename.open('rb') as handle:
                indices = pickle.load(handle)
            reload_seconds = time.monotonic()-begun
            family_counts = {}
            for owner, positions in members:
                f, count = np.unique(rf[positions], return_counts=True)
                family_counts[owner] = dict(zip(f.tolist(), count.tolist()))
            indexes[bundle_name] = dict(serialized_index=serialized, build_seconds=build_seconds,
                serialization_seconds=serialize_seconds, reload_seconds=reload_seconds,
                named_views=len(indices), repeated_record_entries=sum(len(pos) for pos, tree in indices.values()),
                references=tier, dimensions=int(rm.shape[2]), retired=True,
                scope='One complete index bundle per bank and reference tier. I/D include all three persistent views; fixed, linear and MLP policies share it without a repeated storage charge. Every reference uses the query-selected owner/view function. W-released indexes only the per-owner selected wide version.')
            if bank in ('I', 'D'):
                definitions = [(bank+'-view'+str(view), np.full(len(qi), view, np.int64)) for view in range(3)]
                definitions += [(bank+'-fixed', np.asarray(utility['fixed'][bank]['selected'], np.int64)[qo])]
                definitions += [(bank+'-'+label, array(policy['policies'][bank+'_'+kind]['query']['selected'])) for kind, label in (('linear', 'linear'), ('mlp', 'MLP'))]
            else:
                definitions = [(bank, np.zeros(len(qi), np.int64))]
            for name, selected in definitions:
                expected = unbundle(profiles[name]['profile'])
                requested = expected['requested_budget']
                times = np.zeros((len(qi), 6), np.float64)
                returned = np.zeros((len(qi), 6), np.int64)
                boundaries = np.zeros((len(qi), 6), np.int64)
                payload = np.zeros(len(qi), np.int64)
                top = np.full((len(qi), 15), -1, np.int64)
                for row in range(len(qi)):
                    owner, view = int(qowner[row]), int(selected[row])
                    positions, tree = indices[(owner, view)]
                    excluded = family_counts[owner].get(int(qf[row]), 0)
                    payload[row] = len(positions)-excluded
                    query = qm[row, view].astype(np.float64)
                    for col, budget in enumerate(requested[row]):
                        begun = time.monotonic()
                        count = min(int(budget), int(payload[row]))
                        k = min(count+excluded, len(positions))
                        if count and k:
                            distance, _ = tree.query(query, k=k, workers=1)
                            radius = float(np.atleast_1d(distance)[-1])
                            candidate_local = np.asarray(tree.query_ball_point(query, _expanded_radius(radius, rm.shape[2]), workers=1), np.int64)
                            candidate = positions[candidate_local]
                            legal = (ri[candidate] != qi[row]) & (rf[candidate] != qf[row])
                            candidate, candidate_local = candidate[legal], candidate_local[legal]
                            delta = tree.data[candidate_local]-query
                            squared = delta[:, 0]*delta[:, 0]
                            for dim in range(1, rm.shape[2]):
                                squared += delta[:, dim]*delta[:, dim]
                            order = np.lexsort((ri[candidate], squared))
                            if len(order) < count:
                                raise AssertionError('Index omitted eligible requested rows')
                            boundaries[row, col] = int((squared <= squared[order[count-1]]).sum())
                            choose = order[:count]
                            ids = np.array(ri[candidate[choose]], copy=True)
                            coordinates = np.array(tree.data[candidate_local[choose]], dtype=np.float32, copy=True)
                            returned[row, col] = len(ids)
                            if col == 0:
                                top[row, :count] = ids
                        times[row, col] = time.monotonic()-begun
                if not np.array_equal(top, expected['map_top15_reference_ids']) or not np.array_equal(payload, expected['eligible_reference_count']) or not np.array_equal(returned, expected['actual_budget']):
                    raise AssertionError('Original top15/payload/actual budget mismatch: '+str(tier)+'/'+name)
                ident = str(tier)+'-'+name
                directory = out/'retained'/ident
                directory.mkdir()
                write(directory/'measurements.json', bundle(directory/'measurements.npz', dict(seconds=times, returned_rows=returned, boundary_rows=boundaries, payload_rows=payload, requested_budget=requested)))
                records[ident] = dict(name=name, references=tier, index_bundle=bundle_name,
                    measurements=bind(directory/'measurements.json'), profile=profiles[name]['profile'],
                    budget_labels=expected['budget_labels'].tolist(), distinct_requested_budgets=np.unique(requested, axis=0).tolist(),
                    search_seconds_total=times.sum(axis=0).tolist(),
                    search_seconds_quantiles={str(p):np.quantile(times, p, axis=0, method='higher').tolist() for p in (.5, .9, .95, .99, 1)},
                    mean_returned_rows=returned.mean(axis=0).tolist(), payload_mean=float(payload.mean()),
                    exact_all4096_top15_payload_and_actual_budget_profile_parity=True,
                    detail_ID_coordinate_bytes_per_row=8+4*int(rm.shape[2]),
                    optional_retained_overview_coordinate_bytes_per_row=8 if local and not bank.startswith('F0') else 0)
                write(out/'progress.json', dict(completed=list(records)))
                del expected
            filename.unlink()
            del indices, qm, rm
            gc.collect()
    if len(records) != 34 or len(indexes) != 14:
        raise AssertionError('All17 implementable profiles at both original tiers required')
    return dict(cases=records, index_bundles=indexes, scientific=spec['scientific'],
        scope='All17 implementable named-view/control profiles at65536 and262144 references,4096 queries and all six original budgets including ceil-scaled fractions. Oracle policies are diagnostic, not deployments. Build/serialize/reload, loaded exact search, eligible ID/FP32 coordinate gather included; canonical placement, selectors, navigation, network/browser excluded. Family-count setup/hashing and provenance work are outside named microtimers but charged in whole task. Cache state uncontrolled. Rebuildable indexes retired after full top15/payload/budget parity; hashes and sizes retained. Fractional map-tie quality remains in original profiles; payload uses stable-ID tie breaking.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    started = time.monotonic()
    try:
        write(out/'result.json', dict(status='complete', result=run(spec, out), elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
