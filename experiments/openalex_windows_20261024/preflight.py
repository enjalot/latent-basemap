"""Bind corrected parents and the historical development-only target panel."""
from .common import *
import sys
import time
import numpy as np


def run():
    started = time.monotonic()
    parents = {}
    for n, d in [(2000000, 2), (2000000, 3), (4000000, 2)]:
        key = f'oa-{n}-N{d}-common-v3'
        fp = RANK/'correction'/key/'fit_receipt.json'
        rp = RANK/'reports'/f'{key}-review.json'
        fit, review = read(fp), read(rp)
        assert fit['status'] == 'complete' and review['status'] == 'passed'
        assert sha(fit['model_path']) == fit['model_sha256']
        recipe = fit['binding']['recipe']
        assert recipe['recipe_id'] == 'parametric-umap-image-map-champion-bs16k-v1'
        assert recipe['dose_multiplier'] == 4
        assert fit['realized_positive_lr_updates'] == recipe['horizon_updates']
        prior = None
        if n == 2000000:
            pp = PRIOR/'fits'/f'openalex-denseon-{n}-N{d}-s42-parent/fit_receipt.json'
            p = read(pp)
            assert p['binding']['parent_fit'] == bind(fp)
            assert p['model_sha256'] == fit['model_sha256']
            prior = bind(pp)
        parents[key] = dict(fit=bind(fp), review=bind(rp), model=bind(fit['model_path']),
                            recipe=recipe, previous_tiling_parent=prior)
    a = dict(parents['oa-2000000-N2-common-v3']['recipe']['kwargs'])
    b = dict(parents['oa-2000000-N3-common-v3']['recipe']['kwargs'])
    a.pop('n_components'); b.pop('n_components'); assert a == b
    data = ROOT/'data'/'legacy255k'; data.mkdir()
    raw = np.load(LEGACY/'candidate-pool/embeddings.f16.npy', mmap_mode='r')[:255000]
    ids = np.load(LEGACY/'candidate-pool/source_rows.u32.npy', mmap_mode='r')[:255000]
    assert raw.shape == (255000, 768) and len(np.unique(ids)) == 255000
    x = raw.astype(np.float32); x /= np.linalg.norm(x, axis=1, keepdims=True)
    assert np.isfinite(x).all()
    np.save(data/'vectors.f32.npy', x)
    np.save(data/'stable_ids.u32.npy', ids)
    # Identity families use both exact source-vector and text identity. No final rows are read.
    text = np.asarray(np.load(LEGACY/'candidate-pool/text_hash.v16.npy', mmap_mode='r')[250000:255000])
    embed = np.asarray(np.load(LEGACY/'candidate-pool/embedding_hash.v16.npy', mmap_mode='r')[250000:255000])
    parent = np.arange(5000)
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = int(parent[i])
        return i
    for identity in (text, embed):
        seen = {}
        for i, v in enumerate(identity):
            key = bytes(v)
            if key in seen: parent[root(i)] = root(seen[key])
            else: seen[key] = i
    groups = np.array([root(i) for i in range(5000)], np.int64)
    np.save(data/'query_families.i64.npy', groups)
    meta = read(LEGACY/'validation/query-metadata.json')
    assert len(meta) == 5000 and [m['store_row'] for m in meta] == list(range(250000,255000))
    write(data/'cohorts.json', meta)
    truth = {name: bind(LEGACY/'validation/source-truth'/name) for name in
             ['offsets.u64.npy','reference_indices.u32.npy','mass.f64.npy']}
    old = Path('/data/latent-basemap/sandbox/hier-relayout-20261017')
    historical = {p.name: dict(binding=bind(p), values=read(p)) for p in
                  [old/'res_ws_t_base_k64_m12000.json', old/'res_global_tsne2d.json',
                   old/'res_stitch_ws_u_nsr60_k128_m6000.json']}
    write(data/'manifest.json', dict(status='complete', rows=255000, reference_rows=250000,
        query_rows=5000, mode='transductive exposed development only',
        original_source_prefix=dict(path=str(LEGACY/'candidate-pool/embeddings.f16.npy'),
            rows=[0,255000], sha256=hashlib.sha256(memoryview(np.ascontiguousarray(raw)).cast('B')).hexdigest()),
        vectors=bind(data/'vectors.f32.npy'), ids=bind(data/'stable_ids.u32.npy'),
        families=bind(data/'query_families.i64.npy'), family_count=len(np.unique(groups)),
        truth=truth, cohorts=bind(data/'cohorts.json'), sealed_rows_read=False))
    write(ROOT/'reports/recipe-and-target-audit-v1.json', dict(status='passed',
        parents=parents, prior_tiling_used_latest_common_recipe=True,
        matching_2d_3d_recipe_except_output_dimension=True,
        historical_window_probe_used_older_parent=True,
        historical=historical, target_panel=bind(data/'manifest.json'),
        interpretation='27.408% was 2581 selected queries in 32 local windows; new target uses all5000 queries and global250K references. Both are transductive.',
        elapsed_seconds=time.monotonic()-started, completed_utc=now()))
    print('recipe audit and authorized 255K prefix prepared', flush=True)


if __name__ == '__main__': run()
