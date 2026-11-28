"""Early numerical check in the CPU slot released by six completed 1M regions."""
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, checked, now, read, sha, write
import openalex_parallel_insert_canary as canary

OUT = H / 'openalex-parallel-insert-preflight-v2'


def run():
    start = time.monotonic()
    plan = read(H / 'openalex-parallel-insert-preflight-intent-v2.json')
    write(OUT / 'contract.json', plan)
    canary.OUT = OUT
    for path, digest in plan['input_sha256'].items():
        canary.check()
        checked(path, digest)
    for name, digest in read(canary.VENDOR / 'manifest.json').items():
        checked(canary.VENDOR / name, digest)
    assert len(list((H / 'monet-scale-fits1m-v1').glob('*d-w*/complete.json'))) >= 6
    contexts = []
    fit = H / 'openalex-4m-full-fit-v1/2d-w000'
    search = H / 'openalex-local-search-v1/2d-w000'
    for folder in [fit, search]:
        for name, digest in read(folder / 'complete.json')['files'].items():
            checked(folder / name, digest)
    nearest = np.load(search / 'nearest-local.i32.npy')
    cosine = np.load(search / 'cosine.f64.npy')
    chosen = np.sort(np.random.default_rng(2026101968).choice(len(nearest), 1024, replace=False))
    contexts.append(('openalex-2d', np.load(fit / 'local.f32.npy'), nearest[chosen], cosine[chosen]))
    for d in [2, 3]:
        key = f'{d}d-w00'
        fit = H / 'monet-scale-fits1m-v1' / key
        graph = H / 'monet-scale-graphs1m-v1' / key
        for folder in [fit, graph]:
            for name, digest in read(folder / 'complete.json')['files'].items():
                checked(folder / name, digest)
        contexts.append((f'monet1m-{d}d', np.load(fit / 'full_unit-local.f32.npy'),
                         np.load(graph / 'development-nearest.i32.npy'),
                         np.load(graph / 'development-cosine.f64.npy')))
        rng = np.random.default_rng(2026101968+d)
        reference = rng.normal(size=(128, d)).astype(np.float32)
        reference[1:4] = reference[0]
        nearest = np.tile(np.arange(30, dtype=np.int32), (64, 1))
        cosine = np.tile(np.linspace(1., .8, 30), (64, 1))
        cosine[:, :4] = 1.
        contexts.append((f'coincident-{d}d', reference, nearest, cosine))
    # The validation oracle must restore the caller even if its public API raises.
    from umap_frozen_transform import uu, wrapper_single
    original = uu.UMAP.transform
    def injected_failure(*args, **kwargs):
        assert numba.get_num_threads() == 1
        raise RuntimeError('intentional_oracle_restore_fixture')
    numba.set_num_threads(4)
    uu.UMAP.transform = injected_failure
    try:
        try:
            wrapper_single(contexts[0][1], contexts[0][2][:1], contexts[0][3][:1])
        except RuntimeError as error:
            assert str(error) == 'intentional_oracle_restore_fixture'
        else:
            raise AssertionError('Expected fixture exception')
        assert numba.get_num_threads() == 4
    finally:
        uu.UMAP.transform = original
    records = []
    for context in contexts:
        records.append(canary.compare_context(*context))
        assert numba.get_num_threads() == 4
        write(OUT / 'progress.json', {'status': 'numerical_preflight', 'utc': now(),
              'completed_contexts': len(records), 'total_contexts': len(contexts)})
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(),
          'seconds': time.monotonic()-start, 'contexts': records,
          'all_thread_counts_bitexact': True, 'permutation_and_batch_replays_bitexact': True,
          'public_single_query_bitexact': True, 'public_oracle_thread_restore_success_and_exception_verified': True,
          'full_map_parity_tested': False,
          'OpenAlex3D_real_context_tested': False,
          'original_queued_full_canary_still_required': True,
          'primary_candidate_changed': False, 'new_confirmation_used': False,
          'final_test_queries_used': False, 'production_promotion': False,
          'scope': 'Early realOpenAlex2D/realMONET1M2D+3D/coincident2D+3D numerical check of unchanged code77 query-parallel backend, with publicoracle forcedtoone thread andrestored.1/2/4threads, two repeats, batch/permutation/public wrapper. Uses released1Mfit CPU slot. Does not replace queued realOpenAlex3D and full2,005,000row replay or qualify production throughput.'})


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
