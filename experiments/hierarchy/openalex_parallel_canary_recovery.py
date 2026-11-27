"""Complete unchanged parallel-placement qualification with a serial API oracle."""
import time
import numba
from threadpoolctl import threadpool_limits
from hierarchy_common import H, checked, now, read, sha, write
import openalex_parallel_insert_canary as core

OUT = H / 'openalex-parallel-insert-canary-v3'


def wait(folder, success=True):
    while not (folder / 'terminal.json').exists():
        core.check()
        time.sleep(5)
    terminal = read(folder / 'terminal.json')
    if success:
        assert terminal['status'] == 'complete'
        checked(folder / 'summary.json', terminal['summary_sha256'])
    return terminal


def run():
    queued = time.monotonic()
    plan = read(H / 'openalex-parallel-insert-recovery-intent-v2.json')
    write(OUT / 'contract.json', plan)
    core.OUT = OUT
    # Replaces the completed secondary-seed/title chain's CPU slot, not the
    # original canary slot now reserved by the already queued3D audit.
    wait(H / 'openalex-title-pack-cost-v2', success=False)
    wait(H / 'openalex-parallel-insert-preflight-v2')
    wait(H / 'openalex-3d-transfer-scores-v1', success=False)
    wait(H / 'openalex-3d-transfer-search-v1')
    wait(H / 'openalex-parallel-insert-canary-v1', success=False)
    active = time.monotonic()
    for path, digest in plan['input_sha256'].items():
        checked(path, digest)
    for name, digest in read(core.VENDOR / 'manifest.json').items():
        checked(core.VENDOR / name, digest)
    records = []
    for context in core.contexts():
        records.append(core.compare_context(*context))
        assert numba.get_num_threads() == 4
    write(OUT / 'qualification.json', {'status': 'passed', 'utc': now(), 'contexts': records,
          'all_thread_counts_bitexact': True, 'public_oracle_forces_one_thread_and_restores_caller': True})
    replay = core.full_replay()
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(),
          'seconds_including_queue': time.monotonic()-queued, 'active_seconds': time.monotonic()-active,
          'contexts': records, 'qualification_passed': True, 'full_replay': replay,
          'files': {p.name: sha(p) for p in OUT.glob('*.npy')},
          'public_oracle_forces_one_thread_and_restores_caller': True,
          'query_kernel_and_serial_recipe_unchanged_from_code77': True,
          'primary_candidate_changed': False, 'new_confirmation_used': False,
          'final_test_queries_used': False, 'production_promotion': False,
          'original_failure_preserved': True,
          'scope': 'Engineering recovery changes only public-wrapper oracle thread handling. All original1/2/4thread,real2D/3D/bothdatasets,batch/permutation/repeat/full2,005,000row byteparity gates remain. Existing3Dpipeline uses originalqualifiedserial fallback; this result measures futureproduction options.'})


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
