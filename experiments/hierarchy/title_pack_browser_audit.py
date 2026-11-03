"""Independently validate title-pack sampling, source joins and browser decoding."""
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from threadpoolctl import threadpool_limits

from hierarchy_common import H, ROOT, checked, guard, now, read, sha, write

OUT = H / 'openalex-title-pack-browser-audit-v1'
TITLE = H / 'openalex-title-pack-cost-v2'


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def run():
    queued = time.monotonic()
    plan = read(H / 'openalex-title-pack-browser-audit-intent-v1.json')
    write(OUT / 'contract.json', plan)
    for folder in [TITLE, H / 'monet-halo-score-audit-v1']:
        while not (folder / 'terminal.json').exists():
            check()
            time.sleep(5)
    active = time.monotonic()
    terminal = read(TITLE / 'terminal.json')
    assert terminal['status'] == 'complete'
    checked(TITLE / 'summary.json', terminal['summary_sha256'])
    summary = read(TITLE / 'summary.json')
    bindings = dict(plan['input_sha256'])
    bindings[str(TITLE / 'summary.json')] = terminal['summary_sha256']
    for path, digest in list(bindings.items()):
        check()
        checked(path, digest)
    source_bindings = read(TITLE / 'input-bindings.json')
    checked(TITLE / 'input-bindings.json', summary['input_bindings_sha256'])
    for path, digest in source_bindings.items():
        check()
        checked(path, digest)
        bindings[path] = digest
    for name, item in summary['root_files'].items():
        path = TITLE / name
        assert path.stat().st_size == item['bytes']
        checked(path, item['sha256'])
        bindings[str(path)] = item['sha256']
    sample_plan = read(H / 'openalex-title-pack-cost-intent-v2.json')
    assert summary['sample_rows'] == sample_plan['sample_rows'] == 131072
    assert summary['selection_seed'] == sample_plan['selection_seed'] == 2026101975
    assert summary['permutation_seed'] == sample_plan['permutation_seed'] == 2026101976
    uniform = np.load(ROOT / 'training/uniform-12000000/graph/store_rows.u32.npy', mmap_mode='r')
    pool = np.load(ROOT / 'qualified-selection/pool_store_rows.u32.npy', mmap_mode='r')
    np.testing.assert_array_equal(uniform, pool[:12000000])
    expected = np.sort(np.random.default_rng(2026101975).choice(uniform, 131072, replace=False)).astype(np.uint32)
    selected = np.load(TITLE / 'sample_store_rows.u32.npy')
    np.testing.assert_array_equal(selected, expected)
    assert selected.min() >= 260000 and len(np.unique(selected)) == 131072
    candidate_sources = np.load(ROOT / 'candidate-pool/source_rows.u32.npy', mmap_mode='r')
    sources = np.load(TITLE / 'sample_source_rows.u32.npy')
    np.testing.assert_array_equal(sources, candidate_sources[selected])
    cohort_sources = np.load(ROOT / 'projection-cohort/source_rows.u32.npy', mmap_mode='r')
    cohort_ids = np.load(ROOT / 'projection-cohort/work_ids.u64.npy', mmap_mode='r')
    map_rows = np.load(TITLE / 'sample_map_rows.u32.npy')
    assert len(cohort_sources) == 125130657 and map_rows.max() < len(cohort_sources)
    np.testing.assert_array_equal(map_rows, np.searchsorted(cohort_sources, sources))
    np.testing.assert_array_equal(cohort_sources[map_rows], sources)
    ids = np.load(TITLE / 'work_ids.u64.npy')
    np.testing.assert_array_equal(ids, cohort_ids[map_rows])
    assert len(np.unique(ids)) == len(ids) and ids.min() > 0
    for name, expected_order in [('source_order', np.argsort(sources, kind='stable')),
            ('random_order', np.random.default_rng(2026101976).permutation(len(selected)))]:
        np.testing.assert_array_equal(np.load(TITLE / name / 'order.u32.npy'), expected_order)
        assert read(TITLE / name / 'complete.json') == summary['orders'][name]
    check()
    script = Path(__file__).parent / 'verify_title_pages.mjs'
    env = dict(os.environ, UV_THREADPOOL_SIZE='1')
    with (OUT / 'browser.log').open('x') as log:
        subprocess.run(['node', str(script), str(TITLE), str(OUT)], check=True,
                       env=env, stdout=log, stderr=subprocess.STDOUT,
                       timeout=max(1, float(os.environ['HIERARCHY_STUDY_DEADLINE'])-time.time()-5))
    browser = read(OUT / 'browser-validation.json')
    assert browser['status'] == 'passed' and sum(x['rows'] for x in browser['checks']) == 262144
    for name, field in [('PackedTextSource.ts', 'browser_source_sha256'), ('types.ts', 'types_source_sha256')]:
        path = '/home/enjalot/code/latent-craft/frontend/src/text/' + name
        assert browser[field] == bindings[path]
    assert browser['script_sha256'] == sha(script)
    write(OUT / 'input-bindings.json', bindings)
    write(OUT / 'summary.json', {
        'status': 'complete', 'utc': now(), 'seconds_including_queue': time.monotonic()-queued,
        'active_seconds': time.monotonic()-active, 'sample_rows': len(selected),
        'source_sampling_and_both_permutations_reproduced': True,
        'immutable_store_source_map_and_work_ID_joins_exact': True,
        'actual_browser_decoder_and_mapper_passed_all_262144_records': True,
        'unknown_year_empty_string_accepted_null_rejected': True,
        'browser_validation_sha256': sha(OUT / 'browser-validation.json'),
        'input_bindings_sha256': sha(OUT / 'input-bindings.json'),
        'quality_or_confirmation_or_final_test_used': False, 'GPU_used': False,
        'production_package_created': False,
        'scope': 'Sampled title pages and source identity validated independently. Browser decoder/mapper runs in Node Web APIs. No network range, geometry, final coordinates, browser rendering or navigation claim.',
    })


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
