"""Reproducible training-only draws for geometry and common-recipe fits."""
import hashlib
import mmap
import os
from pathlib import Path
import time
import numpy as np
import pyarrow.parquet as pq
from common import H, OA, PRIOR, guard, now, read, write, sha, array_sha

N = 262144
KEYTYPE = np.dtype([('prefix', '<u2'), ('value', '<u8')])


def contains(values, keys):
    if not len(keys): return np.zeros(len(values), bool)
    indices = np.searchsorted(keys, values)
    return (indices < len(keys)) & (keys[np.minimum(indices, len(keys)-1)] == values)


def gather(spec, rows):
    shards = spec['shards']; ends = np.cumsum([r['shape'][0] for r in shards]); starts = ends - [r['shape'][0] for r in shards]
    group = np.searchsorted(ends, rows, side='right')
    result = np.empty((len(rows), shards[0]['shape'][1]), np.float32)
    for k in np.unique(group):
        guard(); h = shards[k]; path = Path(h['path']); st = path.stat()
        assert (st.st_size, st.st_ino, st.st_mtime_ns) == (h['bytes'], h['inode'], h['mtime_ns'])
        raw = np.memmap(path, mode='r', offset=h['offset'], shape=tuple(h['shape']), dtype=h['dtype'], order='F' if h['fortran'] else 'C')
        positions = np.flatnonzero(group == k)
        for begin in range(0, len(positions), 8192):
            select = positions[begin:begin+8192]; result[select] = raw[rows[select]-starts[k]]
        raw._mmap.madvise(mmap.MADV_DONTNEED); del raw
    lengths = np.linalg.norm(result, axis=1, keepdims=True)
    assert np.isfinite(result).all() and np.all(lengths > 0)
    norm_stats = np.quantile(lengths[:, 0], [0, .01, .5, .99, 1]).tolist()
    result /= lengths
    return result, group.astype(np.uint16), norm_stats


def monet_rows(out):
    meta = PRIOR / 'monet-identity-metadata-v1'; roles = PRIOR / 'monet-regional-roles-v1'
    cluster = np.load(meta / 'cluster.u64.npy', mmap_mode='r')
    valid = np.load(meta / 'cluster-valid.bool.npy', mmap_mode='r')
    idvalid = np.load(meta / 'id-valid.bool.npy', mmap_mode='r')
    source = np.load(meta / 'source.u8.npy', mmap_mode='r')
    prefix = np.load(meta / 'id-prefix.u16.npy', mmap_mode='r'); value = np.load(meta / 'id-value.u64.npy', mmap_mode='r')
    def keys(ids):
        z = np.empty(len(ids), KEYTYPE); z['prefix'] = prefix[ids]; z['value'] = value[ids]; return z
    protected = np.load(roles / 'protected-rows.u32.npy')
    previous_queries = np.concatenate([np.load(p) for p in roles.glob('*d-w*/development-fullpos.u32.npy')] +
                                     [np.load(p) for p in roles.glob('*d-w*/confirmation-fullpos.u32.npy')])
    excluded = np.unique(np.concatenate([protected, previous_queries]))
    excluded_families = np.unique(cluster[excluded][valid[excluded]])
    excluded_keys = np.unique(keys(excluded)[idvalid[excluded]])
    rng = np.random.default_rng(202610181401); candidates = rng.choice(len(cluster), size=N*4, replace=False).astype(np.uint32)
    allowed = valid[candidates] & idvalid[candidates] & (source[candidates] < 9)
    allowed &= ~contains(candidates, excluded) & ~contains(cluster[candidates], excluded_families) & ~contains(keys(candidates), excluded_keys)
    rows = candidates[allowed][:N]; assert len(rows) == N
    np.save(out / 'monet-protected-rows.u32.npy', excluded)
    np.save(out / 'monet-protected-families.u64.npy', excluded_families)
    np.save(out / 'monet-protected-identities.npy', excluded_keys)
    return rows, {'protected_rows': len(excluded), 'protected_families': len(excluded_families),
        'excluded_all_previous_hierarchy_queries': len(previous_queries),
        'metadata_receipt_sha256': sha(meta / 'summary.json'), 'roles_receipt_sha256': sha(roles / 'summary.json')}


def text_families(spec, rows, chunk_root):
    shards = spec['shards']; ends = np.cumsum([r['shape'][0] for r in shards]); starts = ends - [r['shape'][0] for r in shards]
    group = np.searchsorted(ends, rows, side='right'); families = np.empty(len(rows), 'V16'); receipts = []
    for k in np.unique(group):
        guard(); h = shards[k]; p = Path(chunk_root) / (Path(h['path']).stem + '.parquet'); f = pq.ParquetFile(p)
        assert f.metadata.num_rows >= h['shape'][0]
        select = np.flatnonzero(group == k); local = rows[select]-starts[k]
        if 'url' in f.schema_arrow.names and 'fineweb' in chunk_root:
            field = 'url'; values = f.read(columns=[field]).column(field).take(local).to_pylist()
        elif 'id' in f.schema_arrow.names:
            field = 'id'; values = f.read(columns=[field]).column(field).take(local).to_pylist()
        else:
            field = 'derived_document_run_from_chunk_index'
            ci = np.asarray(f.read(columns=['chunk_index']).column('chunk_index'))
            assert ci[0] == 0 and np.all((ci[1:] == 0) | (ci[1:] == ci[:-1]+1)), str(p)
            doc = np.cumsum(ci == 0); values = [f'{k}:{x}' for x in doc[local]]
        assert all(v is not None and str(v) for v in values)
        families[select] = np.frombuffer(b''.join(hashlib.blake2b(str(v).encode(), digest_size=16).digest() for v in values), dtype='V16')
        st = p.stat(); receipts.append({'path': str(p), 'rows': f.metadata.num_rows, 'bytes': st.st_size,
            'mtime_ns': st.st_mtime_ns, 'family_field': field})
    return families, receipts


def save_case(out, name, spec, rows, family=None, metadata=None, chunk_root=None):
    guard(); tick = time.monotonic(); folder = out / name; folder.mkdir()
    x, labels, raw_norms = gather(spec, rows)
    if chunk_root:
        family, family_inputs = text_families(spec, rows, chunk_root)
    else: family_inputs = []
    np.save(folder / 'source-rows.u32.npy', rows)
    np.save(folder / 'vectors.f32.npy', x)
    np.save(folder / 'source-shard.u16.npy', labels)
    if family is not None: np.save(folder / 'family.npy', family)
    # Exact duplicate frequency is measured; removal is a separately declared intervention.
    digest = np.frombuffer(b''.join(hashlib.blake2b(memoryview(row).cast('B'), digest_size=16).digest() for row in x), dtype='V16')
    np.save(folder / 'vector-digest.v16.npy', digest)
    duplicate_rows = len(digest)-len(np.unique(digest))
    witness = np.unique(np.linspace(0, len(rows)-1, 32).astype(int)); replay, _, _ = gather(spec, rows[witness])
    np.testing.assert_array_equal(x[witness], replay)
    result = {'status': 'complete', 'utc': now(), 'name': name, 'rows': len(rows), 'dim': x.shape[1],
        'source': spec, 'raw_norm_quantiles_0_1_50_99_100': raw_norms, 'normalization': 'source castFP32 then rowL2; retainedFP32 without extraFP16 rounding',
        'vector_sha256': array_sha(x), 'duplicate_vector_rows': duplicate_rows,
        'family_metadata': family_inputs, 'metadata': metadata, 'witness_rows_replayed': len(witness),
        'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
        'scope': 'Training-only reservoir; no heldout query coordinates or quality.'}
    write(folder / 'complete.json', result); print({'completed': name, 'seconds': result['seconds']}, flush=True)
    return result


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); intent = read(H / 'training-panels-intent-v1.json')
    assert sha(H / 'inventory-v2/datasets.json') == intent['inventory_sha256']
    write(out / 'intent.json', intent)
    inventory = {x['name']: x for x in read(H / 'inventory-v2/datasets.json')}; records = []
    monet, policy = monet_rows(out)
    meta = PRIOR / 'monet-identity-metadata-v1'; families = np.load(meta / 'cluster.u64.npy', mmap_mode='r')[monet]
    for model in ['clip512', 'dino1536']:
        records.append(save_case(out, 'monet-' + model, inventory['monet-' + model], monet, families, policy))
    a = np.load(OA / 'qualified-selection/pool_store_rows.u32.npy', mmap_mode='r')
    rows = np.random.default_rng(202610181402).choice(a[:12000000], size=N, replace=False)
    assert rows.min() >= 260000
    records.append(save_case(out, 'openalex', inventory['openalex-denseon-candidate-pool'], rows,
        metadata={'qualified_selection_sha256': sha(OA / 'qualified-selection/complete.json'),
            'selection': 'Uniform training-only262K from first12M qualified reservoir; all original query/reference roles excluded.'}))
    for i, (name, slug, chunks) in enumerate([
        ('jina-fineweb', 'fineweb-edu-sample-10BT-chunked-500-jina-v5-nano', 'fineweb-edu-sample-10BT-chunked-500'),
        ('jina-pile', 'pile-uncopyrighted-chunked-500-jina-v5-nano', 'pile-uncopyrighted-chunked-500'),
        ('minilm-wikipedia', 'wikipedia-en-chunked-120-all-MiniLM-L6-v2', 'wikipedia-en-chunked-120')]):
        spec = inventory[slug]; rows = np.random.default_rng(202610181403+i).choice(spec['rows'], size=N, replace=False).astype(np.uint32)
        records.append(save_case(out, name, spec, rows, chunk_root='/data/chunks/' + chunks + '/train'))
    # Qwen producer takes a prefix per input parquet; Jina has the complete matching shards.
    qwen = inventory['fineweb-edu-sample-10BT-chunked-500-qwen3-0.6b']; jina = inventory['fineweb-edu-sample-10BT-chunked-500-jina-v5-nano']
    jstarts = np.cumsum([0]+[r['shape'][0] for r in jina['shards']]); qends = np.cumsum([r['shape'][0] for r in qwen['shards']]); qstarts = np.r_[0, qends[:-1]]
    shared = np.random.default_rng(202610181406).choice(qwen['rows'], size=N, replace=False).astype(np.uint32)
    groups = np.searchsorted(qends, shared, side='right'); joined = np.empty(N, np.uint32)
    for i, qh in enumerate(qwen['shards']):
        j = next(k for k, h in enumerate(jina['shards']) if Path(h['path']).name == Path(qh['path']).name)
        assert qh['shape'][0] <= jina['shards'][j]['shape'][0]
        take = groups == i; joined[take] = jstarts[j] + shared[take]-qstarts[i]
    join = {'kind': 'matching source parquet and prefix row, attested by producer and manifests',
        'independent_dataset_replication': False, 'universe_rows': qwen['rows'],
        'qwen_metadata_sha256': sha(Path(qwen['root'])/'train/embedding_meta.json'),
        'qwen_producer_sha256': sha(Path('/home/enjalot/code/latent-sae/experiments/embed_chunks_qwen3.py')),
        'jina_manifest_sha256': sha(Path(jina['root'])/'manifest.json'),
        'scope': 'Representation bundles differ in model, prompting and numerical computation; not isolated architecture causality.'}
    root = '/data/chunks/fineweb-edu-sample-10BT-chunked-500/train'
    records.append(save_case(out, 'jina-fineweb-paired', jina, joined, metadata=join, chunk_root=root))
    records.append(save_case(out, 'qwen-fineweb-paired', qwen, shared, metadata=join, chunk_root=root))
    np.testing.assert_array_equal(np.load(out/'jina-fineweb-paired/family.npy'), np.load(out/'qwen-fineweb-paired/family.npy'))
    write(out / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'panels': [{'name': r['name'], 'rows': r['rows'], 'dim': r['dim'], 'duplicate_vector_rows': r['duplicate_vector_rows'],
            'receipt_sha256': sha(out/r['name']/'complete.json')} for r in records],
        'monet_shared_row_identity': True, 'fineweb_shared_document_identity': True,
        'comparison_quality_computed': False, 'heldout_queries_selected': False,
        'scope': 'Eight training-only representations spanning five corpus families; paired models are not independent datasets.'})


if __name__ == '__main__': run()
