"""P0 probe (lance env): what a default IVF_PQ index exposes, on a small Wikipedia MiniLM slice.

Writes a float16 Lance dataset of the first N population rows, builds IVF_PQ cosine with defaults, and records:
index_statistics keys, the IVF model's attributes, the files under _indices/, what those files hold (partition row
lists, PQ codes), and whether float16 vectors are indexed. Output: <OUT>/p0/probe-<N>/probe.json.
"""
import json, os, sys, time, shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import lance

OUT = Path('/data2/latent-basemap-research/lance-maps-20261119')
L2 = Path('/data2/latent-basemap-research/ruler-20261109/l/l2/wiki-minilm')
SRC = Path('/data/embeddings/wikipedia-en-chunked-120-all-MiniLM-L6-v2/train')


def wiki_rows(a, b):
    """Population positions a..b of the wiki-minilm space as float16 (raw rows, unnormalized as stored)."""
    files = sorted(SRC.glob('*.npy')); arr = [np.load(f, mmap_mode='r') for f in files]
    start = np.r_[0, np.cumsum([len(x) for x in arr])]; rows = np.load(L2 / 'rows.npy', mmap_mode='r')[a:b]
    out = np.empty((len(rows), arr[0].shape[1]), np.float16)
    fi = np.searchsorted(start, rows, side='right') - 1
    for f in np.unique(fi):
        m = fi == f; out[m] = arr[f][rows[m] - start[f]]
    return out


def main(n=262144):
    n = int(n); d = OUT / 'p0' / f'probe-{n}'
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True); rec = dict(lance=lance.__version__, rows=n)
    X = wiki_rows(0, n); rec['dtype'] = str(X.dtype)
    vec = pa.FixedSizeListArray.from_arrays(pa.array(X.reshape(-1)), X.shape[1])
    tbl = pa.table({'row': pa.array(np.arange(n, dtype=np.int64)), 'vector': vec})
    import lancedb
    db = lancedb.connect(str(d)); t = time.monotonic(); tb = db.create_table('tbl', tbl); rec['write_s'] = time.monotonic() - t
    t = time.monotonic(); tb.create_index(metric='cosine', vector_column_name='vector'); rec['index_s'] = time.monotonic() - t
    rec['lancedb'] = lancedb.__version__; rec['how'] = "lancedb.connect(dir).create_table('tbl', arrow).create_index(metric='cosine', vector_column_name='vector'), everything else default"
    ds = lance.dataset(str(d / 'tbl.lance')); rec['schema'] = str(ds.schema)
    ds = lance.dataset(str(d / 'tbl.lance'))
    idx = ds.describe_indices(); rec['describe'] = [str(x) for x in idx]; name = idx[0].name; rec['index_name'] = name
    st = ds.index_statistics(name); rec['index_statistics'] = st
    ivf = ds.get_ivf_model(name); rec['ivf_attrs'] = [a for a in dir(ivf) if not a.startswith('_')]
    C = ds.centroids(index_name=name); rec['centroids_type'] = str(type(C))
    C = np.asarray(C.to_numpy(zero_copy_only=False).tolist() if hasattr(C, 'to_numpy') else C)
    rec['centroids_shape'] = list(C.shape); rec['centroid_norms'] = [float(x) for x in np.linalg.norm(C, axis=1)[:5]]
    for a in rec['ivf_attrs']:
        try:
            v = getattr(ivf, a); rec[f'ivf.{a}'] = (str(type(v)) + ' ' + str(v)[:300]) if not callable(v) else 'callable'
        except Exception as e:
            rec[f'ivf.{a}'] = f'ERR {e}'
    files = []
    for p in sorted((d / 'tbl.lance' / '_indices').rglob('*')):
        if p.is_file():
            files.append(dict(path=str(p.relative_to(d)), bytes=p.stat().st_size))
    rec['index_files'] = files
    from lance.file import LanceFileReader
    for f in files:
        p = d / f['path']
        try:
            r = LanceFileReader(str(p)); md = r.metadata(); f['schema'] = str(md.schema); f['num_rows'] = md.num_rows
            f['schema_metadata'] = {k.decode()[:60]: v.decode()[:400] for k, v in (md.schema.metadata or {}).items()}
            t0 = r.read_all(batch_size=1 << 16).to_table(); f['columns'] = t0.column_names; f['head'] = {c: str(t0[c][:3]) [:200] for c in t0.column_names}
        except Exception as e:
            f['read_error'] = repr(e)[:300]
    (d / 'probe.json').write_text(json.dumps(rec, indent=1, default=str)); print(json.dumps(rec, indent=1, default=str)[:12000])


if __name__ == '__main__':
    main(*sys.argv[1:])
