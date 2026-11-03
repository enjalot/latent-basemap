"""P4 saved3D parent/residual index costs at both registered reference tiers."""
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
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def run(spec, out):
    cached = read(spec['r4_cache_result'])['result']
    data = read(spec['data_result'])['result']
    projection = read(spec['projection_result'])['result']
    qi, qf = [array(data['roles']['query'][k]) for k in ('ids', 'families')]
    if len(qi) != 4096:
        raise ValueError('Original4096 query panel required')
    records, indexes = {}, {}
    for tier in (65536, 262144):
        profiles = read(spec['profile_results'][str(tier)])['result']['profiles']
        ri, rf = [array(cached['roles']['reference_clean'][k])[:tier] for k in ('ids', 'families')]
        families, counts = np.unique(rf, return_counts=True)
        family_counts = dict(zip(families.tolist(), counts.tolist()))
        for name, entry in profiles.items():
            definition = entry['definition']
            mapped = projection['projections'][definition['projection_id']]
            begin = time.monotonic()
            qm = array(mapped['maps']['query']['coordinates'])
            rm = array(mapped['maps']['reference']['coordinates'])[:tier]
            if qm.shape != (4096, 3) or rm.shape != (tier, 3):
                raise ValueError('Exact original3D population required')
            tree = cKDTree(rm.astype(np.float64), leafsize=16, copy_data=True, balanced_tree=True, compact_nodes=True)
            build = time.monotonic()-begin
            temp = out/'scratch'/(name+'.pkl')
            begin = time.monotonic()
            with temp.open('xb') as handle:
                pickle.dump(tree, handle, protocol=5)
            serialize = time.monotonic()-begin
            serialized = dict(**bind(temp), bytes=temp.stat().st_size)
            del tree
            gc.collect()
            begin = time.monotonic()
            with temp.open('rb') as handle:
                tree = pickle.load(handle)
            reload = time.monotonic()-begin
            expected = unbundle(entry['profile'])
            budgets = expected['requested_budget']
            times = np.zeros((len(qi), 6), np.float64)
            returned = np.zeros((len(qi), 6), np.int64)
            boundaries = np.zeros((len(qi), 6), np.int64)
            payload = np.zeros(len(qi), np.int64)
            top = np.full((len(qi), 15), -1, np.int64)
            for row in range(len(qi)):
                query = qm[row].astype(np.float64)
                excluded = family_counts.get(int(qf[row]), 0)
                payload[row] = tier-excluded
                for col, budget in enumerate(budgets[row]):
                    begin = time.monotonic()
                    count = min(int(budget), int(payload[row]))
                    k = min(count+excluded, tier)
                    if count and k:
                        distance, _ = tree.query(query, k=k, workers=1)
                        radius = float(np.atleast_1d(distance)[-1])
                        candidates = np.asarray(tree.query_ball_point(query, _expanded_radius(radius, 3), workers=1), np.int64)
                        candidates = candidates[(ri[candidates] != qi[row]) & (rf[candidates] != qf[row])]
                        delta = tree.data[candidates]-query
                        squared = delta[:, 0]*delta[:, 0]
                        for dim in (1, 2):
                            squared += delta[:, dim]*delta[:, dim]
                        order = np.lexsort((ri[candidates], squared))
                        if len(order) < count:
                            raise AssertionError('Missing eligible budget rows')
                        boundaries[row, col] = int((squared <= squared[order[count-1]]).sum())
                        chosen = candidates[order[:count]]
                        ids = np.array(ri[chosen], copy=True)
                        coordinates = np.array(tree.data[chosen], dtype=np.float32, copy=True)
                        returned[row, col] = len(ids)
                        if col == 0:
                            top[row, :count] = ids
                    times[row, col] = time.monotonic()-begin
            if not np.array_equal(top, expected['map_top15_reference_ids']) or not np.array_equal(payload, expected['eligible_reference_count']) or not np.array_equal(returned, expected['actual_budget']):
                raise AssertionError('Original profile/index parity failed: '+name)
            folder = out/'retained'/name
            folder.mkdir()
            write(folder/'measurements.json', bundle(folder/'measurements.npz', dict(seconds=times, requested_budget=budgets, returned_rows=returned, boundary_rows=boundaries, payload_rows=payload)))
            indexes[name] = dict(serialized_index=serialized, build_seconds=build, serialization_seconds=serialize,
                reload_seconds=reload, references=tier, dimensions=3, retired=True,
                scope='One exact full-reference3D index per saved map and tier. Embedded coordinates are FP64; stable IDs/families remain external. No duplicate required FP32 coordinate-cache charge.')
            records[name] = dict(definition=definition, index_bundle=name, measurements=bind(folder/'measurements.json'),
                profile=entry['profile'], budget_labels=expected['budget_labels'].tolist(),
                distinct_requested_budgets=np.unique(budgets, axis=0).tolist(),
                search_seconds_total=times.sum(axis=0).tolist(),
                search_seconds_quantiles={str(p):np.quantile(times, p, axis=0, method='higher').tolist() for p in (.5, .9, .95, .99, 1)},
                mean_returned_rows=returned.mean(axis=0).tolist(), payload_mean=float(payload.mean()),
                ID_and_FP32_coordinate_bytes_per_row=20, optional_separate_parent_coordinate_bytes_per_row=12,
                exact_all4096_top15_payload_and_actual_budget_profile_parity=True)
            temp.unlink()
            del tree, qm, rm, expected
            gc.collect()
            write(out/'progress.json', dict(completed=list(records)))
    if len(records) != 14:
        raise ValueError('All7 parent/half/full maps at both tiers required')
    return dict(cases=records, index_bundles=indexes, scientific=spec['scientific'], scoring=spec['scoring'],
        scope='Complete14 original profile cases,4096 queries, all6 original inspection budgets and full self/family exclusions. Exact scalar-ordered FP64 squared distances and stable-ID payload ties match original top15; fractional ties remain the quality law. Build/serialize/reload/search/ID+FP32 coordinate gather included. Family setup/hashing/provenance outside named microtimers but charged by whole task. Source embedding/PCA/parent/residual placement, network/browser excluded. OS cache uncontrolled. Temporary indexes retired after parity; rebuild sources/hashes/sizes remain. Historical attempts preserved; no scientific gate changed.')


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
