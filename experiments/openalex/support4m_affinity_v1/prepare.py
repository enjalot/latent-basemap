"""Freeze bounded affinity construction only; later fits need a separate contract."""
import ast
from pathlib import Path
import shutil
import time
from common import C, CODE, GRAPH, STUDY, now, read, write, sha, memory_available


def run():
    assert not STUDY.exists() and not CODE.exists()
    assert read(GRAPH / 'preparation-complete.json')['status'] == 'complete'
    assert read(GRAPH / 'independent-array-audit.json')['status'] == 'passed'
    assert not Path('/proc', str(read(GRAPH / 'launch.json')['pid'])).exists()
    assert shutil.disk_usage(C).free >= (150 + 49.5) * 2**30
    assert memory_available() > 80 * 2**30
    inputs = [GRAPH / 'contract.json', GRAPH / 'preparation-complete.json', GRAPH / 'independent-array-audit.json',
              GRAPH / 'graph/complete.json', C / 'support-4m-feasibility-v1/complete.json']
    receipt = read(GRAPH / 'graph/complete.json')
    for name in ['neighbors.u32.npy', 'cosine-distance.f32.npy']:
        path = GRAPH / 'graph' / name
        assert sha(path) == receipt['files'][name]
        inputs.append(path)
    for p in Path(__file__).parent.glob('*.py'):
        ast.parse(p.read_text())
    STUDY.mkdir()
    CODE.mkdir()
    for p in Path(__file__).parent.glob('*.py'):
        shutil.copy2(p, CODE / p.name)
    write(CODE / 'manifest.json', {p.name: sha(p) for p in sorted(CODE.glob('*.py'))})
    plan = {'status': 'registered', 'registered_utc': now(), 'anchors': 4000000, 'k': 300, 'perplexity': 100,
        'hypothesis_scope': 'Shared affinity preparation for a later fixed larger-support comparison; no development scores or coordinate fits.',
        'conditional_method': 'Installed openTSNE solver, FP64 cosine distances,4096 rows/chunk,16threads; original solver epsilon behavior.',
        'joint_method': 'One directed CSR transpose in RAM; two8192-row passes to count and save symmetrized rows; exact-sizedFP64/int64 mmap arrays; installed pair-wise normalization.',
        'fixture': '4096rows,k300,p100; randomized neighbor order;read-only inputs;64rowblocks;bit-exact conditional,joint values,index order against installed standard;unchanged input hashes.',
        'verification': 'Finite/range/mass checks over all arrays;fixed pair/directional witnesses;fixed corpus solver replay;all saved hashes.',
        'maximum_worker_RSS_gib': 64, 'minimum_available_host_gib': 16, 'minimum_free_disk_gib': 150,
        'watchdog': 'Separate process samples every2s,terminates only own Popen child on breach;retains partials.',
        'maximum_seconds': 5400, 'additional_storage_reservation_gib': 49.5,
        'total_support4m_reservation_gib': 75, 'reservation_includes_later_fits_not_yet_admitted': True,
        'previous_campaign_storage_plan_gib': 251.54, 'new_campaign_storage_plan_gib': 301.04,
        'GPU_used': False, 'coordinate_fit_admitted': False, 'final_test_queries_used': False,
        'input_sha256': {str(p): sha(p) for p in inputs}}
    write(STUDY / 'contract.json', plan)
    write(STUDY / 'execution.json', {'contract_sha256': sha(STUDY / 'contract.json'), 'manifest_sha256': sha(CODE / 'manifest.json')})
    write(STUDY / 'window.json', {'created_utc': now(), 'deadline_timestamp': min(time.time() + 5400, 1792283127)})
    print(read(STUDY / 'execution.json'))


if __name__ == '__main__':
    run()
