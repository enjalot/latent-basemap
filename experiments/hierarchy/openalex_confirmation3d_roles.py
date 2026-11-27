"""Freeze new query identities outside all retained OpenAlex training/research roles."""
import os
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha, checked, guard

OUT = H/'openalex-confirmation3d-roles-v3'


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def normalize(values):
    values = np.array(values, np.float32, copy=True); values /= np.linalg.norm(values, axis=1, keepdims=True)
    assert np.isfinite(values).all(); return values


def run():
    from openalex_confirmation3d_common import gate
    if not gate(OUT, 'roles'): return
    start = time.monotonic(); plan = read(H/'openalex-confirmation3d-role-intent-v3.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): check(); checked(path, digest)
    assert read(H/'openalex-3d-audit-v3/summary.json')['full3D_development_screen_passed']
    selection = ROOT/'qualified-selection'; receipt = read(selection/'complete.json')
    assert receipt['status'] == 'passed' and receipt['qualified_pool_unique_vector_families'] == receipt['pool_rows']
    assert receipt['evaluation_pool_overlap_families'] == 0
    poolpath = selection/'pool_store_rows.u32.npy'; checked(poolpath, receipt['files'][poolpath.name]['sha256'])
    pool = np.load(poolpath, mmap_mode='r'); eligible = np.zeros(24260000, bool)
    eligible[pool[15000000:]] = True; eligible[:260000] = False
    excluded = sorted(set((ROOT/'training').rglob('store_rows.u32.npy')) | set((ROOT/'research').rglob('*store_rows*.npy')) | set(H.glob('openalex-*/**/*store_rows*.npy')))
    assert H/'openalex-confirmation-roles-v1/query_store_rows.u32.npy' in excluded
    bindings = {str(poolpath): sha(poolpath), str(selection/'complete.json'): sha(selection/'complete.json')}
    counts = []
    for path in excluded:
        check(); ids = np.load(path, mmap_mode='r'); assert ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer)
        if len(ids): assert ids.min() >= 0 and ids.max() < len(eligible)
        eligible[ids] = False; bindings[str(path)] = sha(path); counts.append({'path': str(path), 'rows': len(ids)})
    # All old source roles and new hierarchy confirmation roles are explicitly excluded.
    for path in [C/'density-2m-v1/reference_store_rows.u32.npy', C/'density-2m-v1/query_store_rows.u32.npy',
                 C/'support4m-graph-v1/anchor_store_rows.u32.npy']:
        assert str(path) in bindings and not eligible[np.load(path, mmap_mode='r')].any()
    available = np.flatnonzero(eligible); seed = 2026101973
    chosen = np.sort(np.random.default_rng(seed).choice(available, 5000, replace=False)).astype(np.uint32)
    assert len(np.unique(chosen)) == 5000 and np.all(chosen >= 260000)
    for path in excluded: assert not np.intersect1d(chosen, np.load(path, mmap_mode='r')).size
    # Publish identities before downstream work. A retry must reuse this exact array.
    np.save(OUT/'query_store_rows.u32.npy', chosen)
    sourcepath = ROOT/'candidate-pool/source_rows.u32.npy'; source = np.load(sourcepath, mmap_mode='r')
    bindings[str(sourcepath)] = sha(sourcepath)
    storepath = ROOT/'candidate-pool/embeddings.f16.npy'; expected = read(ROOT/'candidate-pool/complete.json')['files'][storepath.name]['sha256']
    check(); checked(storepath, expected); bindings[str(storepath)] = expected
    for path in (ROOT/'candidate-pool/shards').glob('*.json'):
        check(); item = read(path); metadata = ROOT/'candidate-pool'/item['metadata_file']
        checked(metadata, item['metadata_sha256']); bindings[str(metadata)] = item['metadata_sha256']
    import pyarrow as pa
    import pyarrow.dataset as ds
    pa.set_cpu_count(2); pa.set_io_thread_count(1)
    table = ds.dataset(ROOT/'candidate-pool/metadata', format='parquet').to_table(
        columns=['store_row', 'row', 'field', 'year', 'type', 'title'], filter=ds.field('store_row').isin(chosen.tolist()))
    metadata = sorted(table.to_pylist(), key=lambda row: row['store_row'])
    np.testing.assert_array_equal([r['store_row'] for r in metadata], chosen)
    np.testing.assert_array_equal([r['row'] for r in metadata], source[chosen])
    for row in metadata: row['decade'] = f"{row['year']//10*10}s" if row['year'] and row['year'] > 0 else 'unknown'
    np.save(OUT/'query_store_rows.u32.npy', chosen); np.save(OUT/'query_source_rows.u32.npy', source[chosen])
    write(OUT/'query-metadata.json', metadata)
    store = np.load(storepath, mmap_mode='r'); np.save(OUT/'query-vectors.f32.npy', normalize(store[chosen]))
    np.save(OUT/'reference-witness-vectors.f32.npy', normalize(store[:4096]))
    calibration = pool[14000000:14000512]; assert not np.intersect1d(calibration, chosen).size
    np.save(OUT/'calibration-vectors.f32.npy', normalize(store[calibration]))
    np.save(OUT/'calibration_store_rows.u32.npy', calibration)
    reference = np.load(C/'density-2m-v1/reference_store_rows.u32.npy'); np.testing.assert_array_equal(reference[:250000], np.arange(250000))
    assert not np.intersect1d(reference, chosen).size
    write(OUT/'input-bindings.json', bindings)
    files = {p.name: sha(p) for p in OUT.glob('*.npy')}; files['query-metadata.json'] = sha(OUT/'query-metadata.json')
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'queries': 5000, 'selection_seed': seed, 'eligible_rows_after_exclusion': len(available),
          'exclusions': counts, 'input_bindings_sha256': sha(OUT/'input-bindings.json'), 'files': files,
          'all_stored_training_and_research_roles_disjoint': True, 'all_prior_fresh_replication_roles_excluded': True,
          'qualified_exact_vector_families_disjoint': True, 'metadata_source_ids_exact': True,
          'selection_receipt_sha256': sha(H/'openalex-confirmation3d-selection-v1.json'), 'confirmation_quality_opened': False,
          'final_test_queries_used': False, 'scope': 'New5K eligible unused identities from qualified pool after first15M, excluding every retained training/research store-row role including previous fresh panels and the hierarchy2D confirmation. Titles/cohorts only; no abstracts. Identity and feature preparation only, no map scores.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
