"""Original first32 calibration/full1M costs on all saved pilot and F0 maps.

Only cost observations are used for admission. Persist complete scientific tie
profiles separately; this disposable pilot does not replace a registered fit.
"""
from pathlib import Path
import gc
import pickle
import resource
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def run(spec, out, np):
    from scipy.spatial import cKDTree
    from .architecture_profiles_v1 import point_window_rank, score_from_rank
    from .architecture_inverse_v1 import inverse_mass_thresholds
    from .owner_r4_profiles_v1 import unbundle
    from .owner_r4_truth_v1 import bundle, CanonicalRows
    from .m3_profiles_v1 import six_budget_excess

    truth_result = read(checked(spec['truth_cost']))
    if truth_result['status'] != 'complete':
        raise ValueError('Completed original calibration truth required')
    truth_result = truth_result['result']
    if truth_result['dataset'] != spec['dataset']:
        raise ValueError('Truth dataset differs')
    truth = unbundle(truth_result['source_truth'])
    cache_binding = truth_result['reference_cache']
    cache = read(checked(cache_binding))['result']
    roles = truth_result['roles']
    query = np.load(checked(roles['query']), allow_pickle=False)
    qi = np.load(checked(roles['query_ids']), allow_pickle=False)
    qf = np.load(checked(roles['query_families']), allow_pickle=False)
    reference = cache['roles']['reference_clean']
    ri = np.load(checked(reference['ids']), allow_pickle=False)
    rf = np.load(checked(reference['families']), allow_pickle=False)
    if query.shape != (32, 768) or len(ri) != 1000000:
        raise ValueError('Original cost population changed')
    records = {}
    for binding in spec['placement_results']:
        placed = read(checked(binding))
        if placed['status'] != 'complete':
            raise ValueError('Completed placement required')
        for key, value in placed['result']['records'].items():
            if key.startswith(spec['dataset']+'-'):
                if key in records:
                    raise ValueError('Duplicate placed map')
                records[key] = value
    expected = {spec['dataset']+'-'+a for a in ('O6', 'A2', 'M256', 'F0')}
    if set(records) != expected:
        raise ValueError('Original four-map cost roster incomplete')
    refs = CanonicalRows(cache['canonical']['reference_clean'])
    result = {}
    try:
        for name in sorted(records):
            placed = records[name]
            if placed['cache'] != cache_binding:
                raise ValueError('Coordinate reference identity differs')
            if not np.array_equal(qi, np.load(checked(placed['calibration_ids']), allow_pickle=False)):
                raise ValueError('Coordinate query order differs')
            qm = np.load(checked(placed['calibration_coordinates']), allow_pickle=False)
            rm = np.load(checked(placed['reference_coordinates']), allow_pickle=False)
            if qm.shape != (32, 3) or rm.shape != (1000000, 3):
                raise ValueError('Coordinate dimensions or population changed')
            folder = out/'retained'/name
            folder.mkdir()
            t = time.monotonic()
            ranks = point_window_rank(qm, rm, qi, ri, truth,
                query_families=qf, reference_families=rf)
            profile = score_from_rank(qi, ri, truth, ranks, query_families=qf,
                reference_families=rf, budget_rounding_rule='half_up')
            rank_seconds = time.monotonic()-t
            t = time.monotonic()
            inverse = inverse_mass_thresholds(profile, (1.5, 3.75, 7.5, 11.25, 13.5))
            inverse_seconds = time.monotonic()-t
            t = time.monotonic()
            excess = six_budget_excess(query, refs, qm, rm, qi, ri, qf, rf,
                truth['source_top15_mean_squared_distance'])
            excess_seconds = time.monotonic()-t
            write(folder/'profile.json', bundle(folder/'profile.npz', profile))
            write(folder/'inverse.json', bundle(folder/'inverse.npz', inverse))
            write(folder/'excess.json', bundle(folder/'excess.npz', excess))

            t = time.monotonic()
            tree = cKDTree(rm.astype(np.float64))
            build_seconds = time.monotonic()-t
            index_path = out/'scratch'/(name+'.pkl')
            t = time.monotonic()
            with index_path.open('wb') as f:
                pickle.dump(tree, f, protocol=5)
            serialize_seconds = time.monotonic()-t
            t = time.monotonic()
            with index_path.open('rb') as f:
                loaded = pickle.load(f)
            load_seconds = time.monotonic()-t
            t = time.monotonic()
            distances, positions = loaded.query(qm.astype(np.float64), k=10000, workers=1)
            search_seconds = time.monotonic()-t
            if positions.shape != (32, 10000) or not np.isfinite(distances).all():
                raise AssertionError('Full operational search missing')
            t = time.monotonic()
            payload = np.ascontiguousarray(ri[positions], dtype='<i8').tobytes()
            if not np.array_equal(np.frombuffer(payload, dtype='<i8').reshape(32, 10000), ri[positions]):
                raise AssertionError('Payload round trip differs')
            payload_seconds = time.monotonic()-t
            result[name] = dict(queries=32, references=1000000,
                rank_seconds=rank_seconds, all_five_inverse_seconds=inverse_seconds,
                all_six_budget_source_excess_seconds=excess_seconds,
                source_rows_read=excess['source_rows_read'], model=placed['model'],
                profile=bind(folder/'profile.json'), inverse=bind(folder/'inverse.json'),
                excess=bind(folder/'excess.json'),
                index=dict(build_seconds=build_seconds, serialize_seconds=serialize_seconds,
                    load_seconds=load_seconds, budget10000_search_seconds=search_seconds,
                    payload_seconds=payload_seconds, bytes=index_path.stat().st_size,
                    sha256=bind(index_path)['sha256'],
                    scope='Cost-only cKDTree operational list. Scientific profiles above use complete tie mass; this list does not claim stable-ID tie order.'))
            write(out/'progress.json', dict(completed=list(result)))
            del tree, loaded, profile, inverse, excess, ranks, qm, rm, positions, distances
            gc.collect()
    finally:
        refs.close()
    return dict(dataset=spec['dataset'], records=result, truth_cost=spec['truth_cost'],
        host_process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        production_authorized=False, scientific_quality=False,
        scope='Actual stored160-update candidate and original F0 geometry cost, first32 calibration against full clean1M. No development outcomes or horizon selection by quality.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np, torch, guard = environment(spec)
        result = run(spec, out, np)
        write(out/'result.json', dict(status='complete', result=result,
            elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc),
            traceback=traceback.format_exc(), scientific_rejection=False,
            elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
