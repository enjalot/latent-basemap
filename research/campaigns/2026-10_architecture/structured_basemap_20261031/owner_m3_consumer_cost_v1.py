"""Independent CPU cost paths on original calibration and full1M reference.

Synthetic map geometry exercises sparse and fully tied paths. These are cost
and arithmetic observations, never M3 candidate geometry outcomes.
"""
from pathlib import Path
import gc
import math
import pickle
import resource
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def run(spec, out, np, torch):
    from scipy.spatial import cKDTree
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    from .architecture_truth_v1 import build_truth, complete_truth_identity
    from .architecture_rank_v1 import truth_identity
    from experiments.benchmark_20261019.truth import array_sha256
    from .architecture_profiles_v1 import point_window_rank, score_from_rank, subset_truth
    from .architecture_inverse_v1 import inverse_mass_thresholds
    from .owner_r4_truth_v1 import bundle, CanonicalRows
    from .owner_r4_assets_v1 import save_array
    from .m3_profiles_v1 import six_budget_excess, qualify
    fixture = qualify()
    write(out/'retained/primitive-qualification.json', fixture)
    science = read(checked(spec['scientific']))
    original = read(checked(spec['source_result']))['result']['datasets'][spec['dataset']]
    producer = read(checked(original['producer']))['result']
    cache_binding = producer['source_cache_result']
    cache = read(checked(cache_binding))['result']
    role = science['source_and_roles'][spec['dataset']]
    source = Source(spec['dataset'])
    import_guard, _ = clamp_known_import_effects()
    refs = None
    try:
        actual = bind(source.role_path)
        if actual['sha256'] != role['role_manifest']['sha256']:
            raise ValueError('M3 original source role manifest differs')
        reader = source.role('calibration', 32)
        query = np.array(reader[np.arange(32)], np.float32, copy=True)
        qi = np.asarray(reader.ids, np.int64).copy()
        families = np.load(checked(role['roles']['calibration']['query_families']), allow_pickle=False)
        qf = families[:32].astype(np.int64)
        rr = cache['roles']['reference_clean']
        ri = np.load(checked(rr['ids']), allow_pickle=False).astype(np.int64)
        rf = np.load(checked(rr['families']), allow_pickle=False).astype(np.int64)
        expected = np.load(checked(role['roles']['reference_clean']['ids']), mmap_mode='r', allow_pickle=False)
        if not np.array_equal(ri, expected[:1000000]) or len(ri) != 1000000:
            raise ValueError('Original full1M reference order differs')
        expected._mmap.close()
        refs = CanonicalRows(cache['canonical']['reference_clean'])
        roles = {k: save_array(out/'retained'/(k+'.npy'), v) for k,v in
                 dict(query=query, query_ids=qi, query_families=qf).items()}
        t = time.monotonic()
        truth = build_truth(query, refs, qi, ri, qf, rf,
            provenance=dict(scientific=spec['scientific'], cache=cache_binding, dataset=spec['dataset'],
                scope='Original first32 calibration, full clean1M reference, cost qualification only.'),
            query_batch_rows=32, reference_chunk_rows=20000, maximum_tied_entries=32000000)
        truth_seconds = time.monotonic()-t
        write(out/'retained/truth.json', bundle(out/'retained/truth.npz', truth))
        results = {}
        for name, count in [('synthetic-spread', 32), ('synthetic-collapsed', 1)]:
            # Deterministic arbitrary geometry unrelated to trained candidate quality.
            pos = np.arange(len(ri), dtype=np.float64)
            rm = np.column_stack([np.sin(pos*value) for value in (.013, .017, .019)]).astype(np.float32)
            qm = np.column_stack([np.cos(np.arange(count)*value+.5) for value in (.013, .017, .019)]).astype(np.float32)
            if name == 'synthetic-collapsed': rm.fill(0); qm.fill(0)
            selected = np.arange(count)
            sub, flat = subset_truth(truth, selected, qi[selected])
            sub['source_distances_squared'] = truth['source_distances_squared'][flat]
            for key in ('strict_source_count', 'boundary_source_count', 'source_top15_mean_squared_distance'):
                sub[key] = truth[key][selected]
            sub['query_families_sha256'] = array_sha256(qf[selected])
            sub['rank_truth_identity'] = truth_identity(sub)
            sub['complete_truth_identity'] = complete_truth_identity(sub)
            t = time.monotonic()
            rank = point_window_rank(qm, rm, qi[:count], ri, sub, query_families=qf[:count], reference_families=rf)
            profile = score_from_rank(qi[:count], ri, sub, rank, query_families=qf[:count], reference_families=rf,
                                      budget_rounding_rule='half_up')
            rank_seconds = time.monotonic()-t
            t = time.monotonic(); inverse = inverse_mass_thresholds(profile, (1.5, 3.75, 7.5, 11.25, 13.5))
            inverse_seconds = time.monotonic()-t
            t = time.monotonic()
            excess = six_budget_excess(query[:count], refs, qm, rm, qi[:count], ri, qf[:count], rf,
                                      sub['source_top15_mean_squared_distance'])
            excess_seconds = time.monotonic()-t
            folder = out/'retained'/name;folder.mkdir(exist_ok=True)
            write(folder/'profile.json', bundle(folder/'profile.npz', profile))
            write(folder/'excess.json', bundle(folder/'excess.npz', excess))
            write(folder/'inverse.json', bundle(folder/'inverse.npz', inverse))
            t = time.monotonic(); tree = cKDTree(rm.astype(np.float64)); build_seconds = time.monotonic()-t
            t = time.monotonic(); index_path = out/'scratch'/(name+'.pkl')
            with index_path.open('wb') as f: pickle.dump(tree, f, protocol=5)
            serialize_seconds = time.monotonic()-t
            t = time.monotonic()
            with index_path.open('rb') as f: loaded = pickle.load(f)
            load_seconds = time.monotonic()-t
            t = time.monotonic(); distance, positions = loaded.query(qm.astype(np.float64), k=10000, workers=1)
            search_seconds = time.monotonic()-t
            if positions.shape != (count, 10000): raise AssertionError('Incomplete operational query cost')
            # Cost-only spatial-tree output: it is not a stable-ID or scientific tie policy.
            t = time.monotonic(); payload = np.ascontiguousarray(ri[positions], dtype='<i8').tobytes()
            decoded = np.frombuffer(payload, dtype='<i8').reshape(count, 10000)
            if not np.array_equal(decoded, ri[positions]): raise AssertionError('Payload round trip failed')
            payload_seconds = time.monotonic()-t
            results[name] = dict(queries=count, references=len(ri), rank_seconds=rank_seconds,
                all_five_inverse_seconds=inverse_seconds, all_six_budget_source_excess_seconds=excess_seconds,
                source_rows_read=excess['source_rows_read'], profile=bind(folder/'profile.json'),
                excess=bind(folder/'excess.json'), inverse=bind(folder/'inverse.json'),
                index=dict(build_seconds=build_seconds, serialize_seconds=serialize_seconds, load_seconds=load_seconds,
                    search_budget10000_seconds=search_seconds, payload_seconds=payload_seconds,
                    bytes=index_path.stat().st_size, sha256=bind(index_path)['sha256'],
                    boundary='Synthetic geometry and spatial-tree operational list, no stable-ID tie ordering claim.'))
            write(out/'progress.json', dict(completed=list(results), source_truth_seconds=truth_seconds))
            del tree, loaded, rm, qm, profile, excess, inverse, rank
            gc.collect()
        return dict(dataset=spec['dataset'], primitive=fixture, source_truth=bind(out/'retained/truth.json'),
            source32_calibration_full1M_seconds=truth_seconds, source_truth_timing=truth['timing'],
            roles=roles, reference_cache=cache_binding, cases=results,
            actual_source_read_seconds=source.read_seconds, actual_source_pca_seconds=source.pca_seconds,
            host_process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            pending=['Original whole-source cohort construction/support distance cost',
                '65536 original family resamples and all summary columns', 'Bounded2048 auxiliary co-ranking',
                'Actual candidate coordinate geometry and full serving/artifact union costs'],
            production_authorized=False, scientific_quality=False,
            scope='Original calibration cost paths and synthetic spread/collapsed maps. Complete1M rank, all-five inverse, all-six fractional source-excess and index/payload cost. Not a shortened scientific profile roster.')
    finally:
        if refs is not None: refs.close()
        source.close()


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    start=time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np,torch,guard=environment(spec)
        result=run(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),
            scientific_rejection=False,elapsed_seconds=time.monotonic()-start))
        raise


if __name__=='__main__':main(sys.argv[1])
