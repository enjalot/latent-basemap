"""Trace public-wrapper versus frozen insertion without changing either recipe."""
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, checked, now, read, sha, write
from umap_frozen_transform import insert, wrapper_single, uu, VENDOR
from openalex_parallel_insert_canary import check

OUT = H / 'openalex-public-insert-diagnostic-v1'


def run():
    start = time.monotonic()
    plan = read(H / 'openalex-public-insert-diagnostic-intent-v1.json')
    write(OUT / 'contract.json', plan)
    for path, digest in plan['input_sha256'].items():
        check()
        checked(path, digest)
    for name, digest in read(VENDOR / 'manifest.json').items():
        checked(VENDOR / name, digest)
    fit = H / 'openalex-4m-full-fit-v1/2d-w000'
    search = H / 'openalex-local-search-v1/2d-w000'
    for folder in [fit, search]:
        for name, digest in read(folder / 'complete.json')['files'].items():
            checked(folder / name, digest)
    reference = np.load(fit / 'local.f32.npy')
    nearest = np.load(search / 'nearest-local.i32.npy')
    cosine = np.load(search / 'cosine.f64.npy')
    chosen = np.sort(np.random.default_rng(2026101968).choice(len(nearest), 1024, replace=False))
    rows = sorted(set([0, 255, int(chosen[0]), int(chosen[-1])]))
    original_optimizer = uu.optimize_layout_euclidean
    trace = {}

    def capture(*args, **kwargs):
        trace.clear()
        trace.update(initial=args[0].copy(), reference=args[1].copy(), head=args[2].copy(),
                     tail=args[3].copy(), epochs_per_sample=args[6].copy(),
                     n_epochs=args[4], n_vertices=args[5], a=args[7], b=args[8],
                     rng_state=args[9].copy(), gamma=args[10], alpha=args[11],
                     negative_sample_rate=args[12], parallel=args[13])
        return original_optimizer(*args, **kwargs)

    results = []
    uu.optimize_layout_euclidean = capture
    try:
        for threads in [1, 4]:
            numba.set_num_threads(threads)
            for q in rows:
                check()
                nn = nearest[q:q+1].copy()
                cos = cosine[q:q+1].copy()
                local, report = insert(reference, nn, cos, check=check)
                public = wrapper_single(reference, nn, cos)
                distance = np.maximum(0., 1-cos[:, :15]).astype(np.float32)
                ordering = np.argsort(distance[0])
                reordered, re = insert(reference, nn[:, :15][:, ordering], cos[:, :15][:, ordering], check=check)
                folder = OUT / f't{threads}-q{q:05d}'
                folder.mkdir()
                arrays = {'local': local, 'public': public, 'distance_sorted_local': reordered,
                          'nearest': nn, 'cosine': cos, 'FP32_distances': distance}
                for name in ['initial', 'head', 'tail', 'epochs_per_sample']:
                    arrays['local_'+name] = report[name]
                    arrays['public_'+name] = trace[name]
                    arrays['distance_sorted_'+name] = re[name]
                for name, value in arrays.items():
                    np.save(folder / f'{name}.npy', value)
                np.testing.assert_array_equal(trace['reference'], reference)
                result = {'status': 'complete', 'utc': now(), 'threads': threads, 'query_row_in_search': q,
                          'failed_preflight_boundary_query': q in [int(chosen[0]), int(chosen[-1])],
                          'local_public_max_error': float(abs(local-public).max()),
                          'distance_sorted_local_public_max_error': float(abs(reordered-public).max()),
                          'FP32_distance_sort_permutation': ordering.tolist(),
                          'FP32_duplicate_distance_count': 15-len(np.unique(distance)),
                          'public_tail': trace['tail'].tolist(), 'local_tail': report['tail'].tolist(),
                          'initial_bitexact': bool(np.array_equal(report['initial'].view(np.uint32), trace['initial'].view(np.uint32))),
                          'head_bitexact': bool(np.array_equal(report['head'], trace['head'])),
                          'tail_bitexact': bool(np.array_equal(report['tail'], trace['tail'])),
                          'schedule_bitexact': bool(np.array_equal(report['epochs_per_sample'], trace['epochs_per_sample'])),
                          'public_parameters': {k: trace[k] for k in ['n_epochs', 'n_vertices', 'a', 'b', 'gamma', 'alpha', 'negative_sample_rate', 'parallel']},
                          'files': {p.name: sha(p) for p in folder.glob('*.npy')}}
                write(folder / 'complete.json', result)
                results.append(result)
                write(OUT / 'progress.json', {'status': 'tracing_wrapper', 'utc': now(), 'checks_complete': len(results)})
    finally:
        uu.optimize_layout_euclidean = original_optimizer
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'cases': results, 'recipe_changed': False, 'existing_scores_changed': False,
          'scope': 'Engineering diagnostic. Captures publicoptimizer inputs then invokes unchangedoriginal. Tests onlyolddevelopment/reference searchrows. Does not repair stored maps, change frozen selection, or replace full parallel qualification.'})


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
