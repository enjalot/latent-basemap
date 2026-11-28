"""Admit bounded shared preparation, leaving all new coordinate fits unadmitted."""
import ast
import numpy as np
from build_common import *


def run():
    assert not STUDY.exists() and not CODE.exists()
    preflight = C / 'affinity-scale-preflight-v2'
    assert read(preflight / 'complete.json')['status'] == 'complete'
    assert not Path('/proc', str(read(preflight / 'launch.json')['pid'])).exists()
    assert shutil.disk_usage(C).free > 190 * 2**30 and memory_available() > 64 * 2**30
    graph_receipt = read(GRAPH / 'complete.json')
    assert graph_receipt['anchors'] == 2000000
    needed = [preflight / 'contract.json', preflight / 'complete.json',
        C / 'multiscale-prior-evidence-review-v1.json', GRAPH / 'complete.json',
        GRAPH / 'neighbors.u32.npy', GRAPH / 'cosine-distance.f32.npy',
        PARENT / 'state.pkl', PARENT / 'complete.json', PARENT / 'contract.json',
        C / 'large-tsne-2m-v1/anchor_store_rows.u32.npy',
        ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy',
        C / 'native-refinement-transport-v1/fit/contract.json']
    inputs = {str(p): sha(p) for p in needed}
    for name in ['neighbors.u32.npy', 'cosine-distance.f32.npy']:
        assert inputs[str(GRAPH / name)] == graph_receipt['files'][name]
    assert inputs[str(PARENT / 'state.pkl')] == read(PARENT / 'complete.json')['checkpoint_sha256']
    ids = np.load(C / 'large-tsne-2m-v1/anchor_store_rows.u32.npy')
    np.testing.assert_array_equal(ids, np.load(ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy'))
    assert np.all(ids >= 260000)
    for role in ['reference', 'query']:
        assert np.intersect1d(ids, np.load(C / f'density-2m-v1/{role}_store_rows.u32.npy')).size == 0
    for p in Path(__file__).parent.glob('*.py'):
        ast.parse(p.read_text())
    STUDY.mkdir()
    CODE.mkdir()
    for p in Path(__file__).parent.iterdir():
        if p.is_file() and p.suffix in ['.py', '.json', '.patch']:
            shutil.copy2(p, CODE / p.name)
    write(CODE / 'manifest.json', {p.name: sha(p) for p in sorted(CODE.iterdir()) if p.is_file()})
    plan = {'status': 'registered', 'registered_utc': now(), 'anchors': 2000000, 'common_k': 300,
        'cases': ['p30', 'mean30_100'],
        'p30': 'Installed unchanged solver on all300 stored cosine distances,FP64 conditional chunks,then symmetric pair normalization.',
        'mean30_100': 'Add normalized newp30 and immutable completedp100 joint matrices,then normalize;same common300support.',
        'p100_fingerprints': read(C / 'native-refinement-transport-v1/fit/contract.json')['affinity_fingerprints'],
        'storage': 'Retain p30conditional workspace and twoFP64/int32 joint matrices;read oldp100 checkpoint without a second disk copy.',
        'fixture': 'Exact joint values/index order versus installed single-scale and Multiscale APIs with readonly directed inputs;before corpus construction.',
        'verification': 'All-array finite/range/probability checks,scalar conditional/joint pair witnesses,p100 memory and file hashes unchanged;full probability exceptions recorded.',
        'CPU_threads': 4, 'maximum_seconds': 1800, 'maximum_worker_RSS_gib': 48,
        'minimum_available_host_gib': 16, 'minimum_free_disk_gib': 150,
        'watchdog': 'Separate process monitors only own child every2seconds and enforces RSS,host,disk,deadline;retains partials.',
        'additional_storage_reservation_gib': 40, 'reservation_includes_later_fits_not_yet_admitted': True,
        'previous_campaign_storage_plan_gib': 301.09, 'new_campaign_storage_plan_gib': 341.09,
        'concurrency': '4thread preparation alongside existing16thread4Mfit;no new optimizer fitting here.',
        'counterevidence': 'Earlier291556-anchor PCA mixture fails to improve both tight and broad scales;proposed future native-layout experiment changes regime.',
        'GPU_used': False, 'coordinate_fit_admitted': False, 'final_test_queries_used': False,
        'input_sha256': inputs}
    write(STUDY / 'contract.json', plan)
    write(STUDY / 'execution.json', {'contract_sha256': sha(STUDY / 'contract.json'), 'manifest_sha256': sha(CODE / 'manifest.json')})
    write(STUDY / 'window.json', {'created_utc': now(), 'deadline_timestamp': min(time.time() + 1800, 1792283127)})
    print(read(STUDY / 'execution.json'))


if __name__ == '__main__':
    run()
