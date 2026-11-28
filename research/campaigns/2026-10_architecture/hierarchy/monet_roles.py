"""Freeze full-density regional roles before graphs or quality measurements."""
import gc
import os
from pathlib import Path
import time
import numpy as np
from hierarchy_common import H, read, write, now, sha, checked, guard

OUT = H / 'monet-regional-roles-v1'
META = H / 'monet-identity-metadata-v1'
D = Path('/data2/monet')
S = Path('/data/latent-basemap/sandbox')
N = 103816750
KEYTYPE = np.dtype([('prefix', '<u2'), ('value', '<u8')])


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def membership(values, sorted_keys):
    if len(sorted_keys) == 0:
        return np.zeros(len(values), bool)
    index = np.searchsorted(sorted_keys, values)
    return (index < len(sorted_keys)) & (sorted_keys[np.minimum(index, len(sorted_keys)-1)] == values)


def header(path):
    a = np.load(path, mmap_mode='r'); st = path.stat()
    return {'path': str(path), 'shape': list(a.shape), 'dtype': str(a.dtype),
            'bytes': st.st_size, 'inode': st.st_ino, 'mtime_ns': st.st_mtime_ns}


def run():
    started = time.monotonic(); plan = read(H / 'monet-regional-roles-intent-v1.json')
    write(OUT / 'contract.json', plan)
    for path, digest in plan['input_sha256'].items():
        check(); checked(Path(path), digest)
    summary = read(META / 'summary.json'); assert summary['status'] == 'complete'
    meta = {}
    for name, digest in summary['files'].items():
        check(); checked(META / name, digest); meta[name] = np.load(META / name, mmap_mode='r')
    cluster = meta['cluster.u64.npy']; valid = meta['cluster-valid.bool.npy'] & meta['id-valid.bool.npy'] & (meta['source.u8.npy'] < 9)
    def keys(rows):
        result = np.empty(len(rows), KEYTYPE)
        result['prefix'] = meta['id-prefix.u16.npy'][rows]
        result['value'] = meta['id-value.u64.npy'][rows]
        return result
    reserved = []
    registry = []
    for path, meaning in plan['reserved_role_arrays'].items():
        check(); a = np.load(path)
        assert a.ndim == 1 and a.min() >= 0 and a.max() < N
        if meaning == 'pool_position': assert a.max() < 19344847
        reserved.append(a.astype(np.uint32))
        registry.append({'path': path, 'rows': len(a), 'meaning': meaning, 'sha256': sha(Path(path))})
    protected = np.unique(np.concatenate(reserved)); del reserved
    protected_clusters = np.unique(cluster[protected][meta['cluster-valid.bool.npy'][protected]])
    protected_keys = np.unique(keys(protected)[meta['id-valid.bool.npy'][protected]])
    native_rows = np.load(D / 'random-clip-4m/pool_pos.npy')
    assert native_rows.shape == (4000000,) and np.unique(native_rows).size == 4000000
    native_clusters = np.unique(cluster[native_rows][meta['cluster-valid.bool.npy'][native_rows]])
    native_keys = np.unique(keys(native_rows))
    # Identity join of the retained4M training draw against full-corpus metadata.
    old_ids = np.load(D / 'random-clip-4m/id.npy', allow_pickle=True)
    witness = np.sort(np.random.default_rng(2026101882).choice(len(native_rows), 2048, replace=False))
    old = old_ids[witness]; encoded = keys(native_rows[witness])
    decoded = [f'{int(p):03d}_{int(v):016x}' for p, v in zip(encoded['prefix'], encoded['value'])]
    np.testing.assert_array_equal(np.asarray(decoded), old)
    pool = np.load(D / 'pool-20m/clip512.f32.npy', mmap_mode='r')
    training = np.load(D / 'random-clip-4m/clip-substrate.f32.npy', mmap_mode='r')
    a = np.array(pool[native_rows[witness]], np.float32); a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.array(training[witness], np.float32); b /= np.linalg.norm(b, axis=1, keepdims=True)
    np.testing.assert_allclose(a, b, atol=2e-7, rtol=1e-6)
    join_error = float(abs(a-b).max())
    del old_ids, pool, training, a, b; gc.collect()
    def allowed(rows):
        return (valid[rows] & ~membership(rows, protected) &
                ~membership(cluster[rows], protected_clusters) & ~membership(keys(rows), protected_keys))
    windows = {}; selected = {}; chosen_clusters = set(); chosen_ids = set()
    # Sampling order and inner/outer quotas are fixed in the prospective intent.
    for d in [2, 3]:
        raw = np.load(H / f'monet-scale-geometry/clip4m-{d}d/full103m-nearest50k.u32.npy')
        assert raw.shape == (16, 50000)
        for w in range(16):
            check(); rows = raw[w]; assert len(np.unique(rows)) == len(rows)
            eligible = allowed(rows) & ~membership(cluster[rows], native_clusters) & ~membership(keys(rows), native_keys)
            rng = np.random.default_rng(2026101883 + d*100+w)
            dev, confirmation = [], []
            for band, index in [('inner', np.arange(25000)), ('outer', np.arange(25000, 50000))]:
                candidates = rng.permutation(rows[index[eligible[index]]])
                picked = []
                for pos in candidates:
                    family = int(cluster[pos]); identity = (int(meta['id-prefix.u16.npy'][pos]), int(meta['id-value.u64.npy'][pos]))
                    if family in chosen_clusters or identity in chosen_ids: continue
                    chosen_clusters.add(family); chosen_ids.add(identity); picked.append(int(pos))
                    if len(picked) == 128: break
                assert len(picked) == 128, (d, w, band, len(picked))
                dev += picked[:64]; confirmation += picked[64:]
            selected[(d, w)] = {'development': np.asarray(dev, np.uint32),
                                 'confirmation': np.asarray(confirmation, np.uint32)}
            windows[(d, w)] = rows
    all_queries = np.concatenate([r[k] for r in selected.values() for k in ['development', 'confirmation']])
    assert len(np.unique(all_queries)) == 8192
    query_clusters = np.unique(cluster[all_queries]); query_keys = np.unique(keys(all_queries))
    assert len(query_clusters) == len(query_keys) == 8192
    assert not membership(query_clusters, native_clusters).any()
    assert not membership(query_keys, native_keys).any()
    assert allowed(all_queries).all()
    np.save(OUT / 'protected-rows.u32.npy', protected)
    np.save(OUT / 'query-families.u64.npy', query_clusters)
    np.save(OUT / 'query-identities.npy', query_keys)
    records = []
    for (d, w), rows in windows.items():
        check(); keep = allowed(rows) & ~membership(cluster[rows], query_clusters) & ~membership(keys(rows), query_keys)
        references = rows[keep]
        # Exact identity duplicates count only once in each regional reference.
        _, first = np.unique(keys(references), return_index=True); references = references[np.sort(first)]
        assert len(references) >= 20000
        assert not membership(cluster[references], query_clusters).any()
        assert not membership(keys(references), query_keys).any()
        assert allowed(references).all()
        folder = OUT / f'{d}d-w{w:02d}'; folder.mkdir()
        np.save(folder / 'reference-fullpos.u32.npy', references)
        counts = {}
        for role, q in selected[(d, w)].items():
            np.save(folder / f'{role}-fullpos.u32.npy', q)
            source = meta['source.u8.npy'][q]
            counts[role] = {summary['source_names'][int(c)]: int((source == c).sum()) for c in np.unique(source)}
        record = {'dimension': d, 'window': w, 'raw_rows': len(rows), 'reference_rows': len(references),
                  'development_queries': 128, 'confirmation_queries': 128,
                  'each_query_role_inner_outer': [64, 64], 'source_counts': counts,
                  'family_disjoint_from_native_training': True, 'query_identity_family_overlap_with_references': 0,
                  'reserved_identity_family_overlap_with_references': 0,
                  'files': {p.name: sha(p) for p in folder.glob('*.npy')}}
        write(folder / 'roles.json', record); records.append(record)
    source_headers = [header(D / part / 'clip512.f32.npy') for part in ['pool-20m', 'pool-complement-88m']]
    map_headers = [header(S / name / 'coords.f32.npy') for name in
                   ['monet-clip-fullcorpus-proj-4m-20260905', 'monet-clip-fullcorpus-proj-4m-3d-20260905']]
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'metadata_summary_sha256': sha(META / 'summary.json'), 'protected_role_registry': registry,
          'protected_unique_rows': len(protected), 'protected_known_families': len(protected_clusters),
          'new_development_rows': 4096, 'new_confirmation_rows': 4096, 'windows': records,
          'native_identity_join_witnesses': witness.tolist(), 'native_normalized_feature_join_max_error': join_error,
          'source_headers': source_headers, 'map_headers': map_headers,
          'qualification_remaining': 'Gathered feature validity and exact-vector query leakage check before graph/fitting. Source-local quality and global route coverage are separate.',
          'scope': '32 full-density regional views, each selected before source quality; not corpus-wide map quality.',
          'confirmation_quality_opened': False, 'final_test_queries_scored': False})


if __name__ == '__main__':
    run()
