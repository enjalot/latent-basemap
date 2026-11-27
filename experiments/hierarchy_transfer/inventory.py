"""Header/metadata-only inventory; does not open protected query outcomes."""
from pathlib import Path
import os
import time
import numpy as np
from common import H, OA, PRIOR, now, read, write, sha, guard


def header(path, fallback=None):
    path = Path(path)
    st = path.stat()
    with path.open('rb') as f:
        magic = f.read(6)
    if magic == b'\x93NUMPY':
        with path.open('rb') as f:
            version = np.lib.format.read_magic(f)
            assert version in [(1, 0), (2, 0)], f'unsupported header version {version}'
            reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            shape, fortran, dtype = reader(f)
            offset = f.tell()
        encoding = 'npy'
    else:
        assert fallback and fallback.get('dim') and fallback.get('dtype'), str(path)
        dtype = np.dtype(fallback['dtype']); dim = fallback['dim']
        assert st.st_size % (dtype.itemsize * dim) == 0
        shape = (st.st_size // (dtype.itemsize * dim), dim)
        offset = 0; fortran = False; encoding = 'raw_catalog_declared'
    if not dtype.hasobject:
        assert offset + int(np.prod(shape)) * dtype.itemsize == st.st_size, str(path)
    return {'path': str(path), 'shape': list(shape), 'dtype': str(dtype), 'offset': offset,
            'encoding': encoding, 'fortran': fortran, 'bytes': st.st_size,
            'inode': st.st_ino, 'mtime_ns': st.st_mtime_ns, 'object_payload_not_loaded': dtype.hasobject}


def run():
    start = time.monotonic(); out = Path(os.environ['TRANSFER_OUT'])
    catalog_path = Path('/data/catalog.json'); catalog = read(catalog_path)
    declared = {e['path']: e for c in catalog['corpora'].values() for e in c.get('embeddings', [])}
    datasets = []; errors = []
    for root in sorted(Path('/data/embeddings').iterdir()):
        guard()
        if not root.is_dir(): continue
        meta = declared.get(str(root), {})
        paths = sorted((root / 'train').glob('data-*.npy'))
        if root.name == 'jina30m-multilingual-v1': paths = sorted((root / 'train').glob('*.npy'))
        if not paths: continue
        records = []
        try:
            for p in paths: records.append(header(p, meta))
        except (AssertionError, ValueError, OSError) as exc:
            errors.append({'dataset': str(root), 'error': str(exc)}); continue
        dimensions = sorted(set(r['shape'][1] for r in records if len(r['shape']) == 2))
        per_token = meta.get('per_token')
        if per_token is None:
            per_token = any((root / 'train' / n).exists() for n in ['chunk_offsets.npy', 'chunk_tokens.npy'])
        datasets.append({'name': root.name, 'kind': 'local_text_embeddings', 'root': str(root),
            'rows': sum(r['shape'][0] for r in records), 'dimensions': dimensions,
            'bytes': sum(r['bytes'] for r in records), 'per_token': per_token,
            'catalog_declared_model': meta.get('model'), 'catalog_chunk_tokens': meta.get('chunk_tokens'),
            'row_join_verified': False, 'shards': records,
            'metadata': [{'path': str(p), 'sha256': sha(p)} for p in sorted(root.glob('*.json'))
                         if p.stat().st_size < 2**20]})
    for model, dim, filename in [('clip512', 512, 'clip512.f32.npy'), ('dino1536', 1536, 'dino1536.f16.npy')]:
        shards = [header(Path('/data2/monet') / part / filename)
                  for part in ['pool-20m', 'pool-complement-88m']]
        assert all(r['shape'][1] == dim for r in shards)
        datasets.append({'name': 'monet-' + model, 'kind': 'image', 'rows': sum(r['shape'][0] for r in shards),
            'dimensions': [dim], 'per_token': False, 'shards': shards,
            'paired_row_order': 'pool-20m then pool-complement-88m; source manifests need binding',
            'row_join_verified': False})
    datasets.append({'name': 'openalex-denseon-candidate-pool', 'kind': 'scientific_text',
        'shards': [header(OA / 'candidate-pool/embeddings.f16.npy')],
        'eligible_selection_path': str(OA / 'qualified-selection/pool_store_rows.u32.npy'),
        'eligible_selection_header': header(OA / 'qualified-selection/pool_store_rows.u32.npy'),
        'eligible_selection_receipt': read(OA / 'qualified-selection/complete.json'),
        'corpus_projection_population': 125130657,
        'scope': 'Candidate reservoir, not all125M embeddings; use qualified training universe only.'})
    write(out / 'datasets.json', datasets)
    write(out / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
        'datasets': len(datasets), 'catalog_sha256': sha(catalog_path),
        'datasets_sha256': sha(out / 'datasets.json'), 'header_failures': errors,
        'numeric_payloads_read': False, 'quality_outcomes_read': False,
        'warning': 'Headers establish shape and storage only. Model identity, joins, roles and eligibility require qualification.'})
    print({'datasets': len(datasets), 'header_failures': errors}, flush=True)


if __name__ == '__main__': run()
