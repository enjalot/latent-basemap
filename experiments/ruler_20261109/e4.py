"""Part E4: one OpenAlex dataset for the 3D viewer (latent-craft text-map path), from E1's named 3D arm.

The viewer's text builder (pipeline/scripts/build_text_map.py) takes paired 2D/3D coordinates, an
embedding manifest with 100K-row float16 units, and chunk parquets with `chunk_text`, in contiguous
named blocks. Here a block is an OpenAlex field (block id `en-<field-slug>`, label = field), so the
viewer's source mode and composition charts show fields. Rows are the first 4M clean references
(proj_8m prefix), reordered stably by field; `order.npy` maps viewer row -> reference index.

  prep <arm3> <arm2>   write coords, embeddings, chunk parquets and manifests under e/e4-input/
  levels <arm3>        D3 bottom-up tree statistics per cell at 512 / 8,192 / 262K under e/e4-levels/
"""
import glob, json, re, sys, time
from pathlib import Path

import numpy as np

ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
E = ROOT / 'e'
INP = E / 'e4-input'
N = 4000000
META = '/data/openalex-denseon/20261012T073823Z/candidate-pool/metadata/*.parquet'
ROLES = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/openalex-denseon/roles-rowwise-v1')
TREE = Path('/data/latent-basemap/ruler-20261109-overflow/d/d3-bottom-up/tree.npz')


def slug(s):
    return re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')[:60]


def metadata():
    """title, doi, year, field, subfield, topic for the first 4M proj_8m rows, joined on store_row."""
    p = INP / 'meta.parquet'
    import pyarrow as pa, pyarrow.parquet as pq
    if p.exists():
        return pq.read_table(p)
    rows = np.load(ROLES / 'proj_8m.source_rows.i64.npy')[:N]
    prot = np.load('/data2/latent-basemap-research/benchmark-20261019/datasets/openalex-denseon/identity/protected_store_rows.v3.u32.npy').astype(np.int64)
    assert not np.isin(rows, prot).any()
    order = np.argsort(rows); srt = rows[order]
    cols = {c: [None] * N for c in ('title', 'doi', 'field', 'subfield', 'topic')}; year = np.zeros(N, np.int16); work = np.zeros(N, np.int64); hit = np.zeros(N, bool)
    for f in sorted(glob.glob(META)):
        t = pq.read_table(f, columns=['row', 'title', 'doi', 'year', 'field', 'subfield', 'topic', 'store_row'])
        r = t.column('store_row').to_numpy().astype(np.int64); pos = np.searchsorted(srt, r); pos[pos >= N] = 0
        m = srt[pos] == r
        if not m.any():
            continue
        idx = order[pos[m]]; take = np.flatnonzero(m)
        for c in cols:
            vals = t.column(c).take(take).to_pylist()
            for i, v in zip(idx, vals):
                cols[c][i] = v
        year[idx] = t.column('year').take(take).to_numpy(zero_copy_only=False).astype(np.int16)
        work[idx] = t.column('row').take(take).to_numpy(); hit[idx] = True
    assert hit.all(), f'{(~hit).sum()} references without metadata'
    tab = pa.table(dict(reference=np.arange(N, dtype=np.int64), store_row=rows, work_row=work, year=year, **{c: pa.array(v, pa.string()) for c, v in cols.items()}))
    INP.mkdir(parents=True, exist_ok=True); pq.write_table(tab, p); return tab


def prep(arm3, arm2):
    import pyarrow as pa, pyarrow.parquet as pq
    t0 = time.monotonic(); INP.mkdir(parents=True, exist_ok=True)
    tab = metadata(); field = np.array([f or 'Unknown' for f in tab.column('field').to_pylist()])
    names = sorted(set(field)); order = np.concatenate([np.flatnonzero(field == f) for f in names])  # stable within field
    np.save(INP / 'order.npy', order.astype(np.int64))
    blocks, offsets, start = [], [], 0
    for f in names:
        n = int((field == f).sum()); b = 'en-' + slug(f); blocks.append(dict(name=b, rows=n, chunks_dir=b, label=f)); offsets.append(dict(block=b, global_start=start, rows=n)); start += n
    assert start == N
    # coordinates (float32, viewer row order) with the manifests the builder audits
    for arm, dim in ((arm3, 3), (arm2, 2)):
        r = np.load(E / arm / 'reference.npy', mmap_mode='r')
        out = INP / f'coords{dim}'; out.mkdir(exist_ok=True)
        np.save(out / 'coords.npy', np.asarray(r[:N], np.float32)[order])
        ck = E / arm / 'cell.json'
        from hashlib import sha256
        (out / 'manifest.json').write_text(json.dumps(dict(dim=dim, n_rows=N, block_offsets=offsets, checkpoint=str(ck), checkpoint_sha256_16=sha256(ck.read_bytes()).hexdigest()[:16],
                                                           source=f'ruler E1 cell {arm}', note='checkpoint is the cell record; the positions come from the centroid layer, not one network')))
    # embeddings: the DenseOn reference vectors (float16 scratch copy), 100K-row units per block
    emb = INP / 'embeddings'; emb.mkdir(exist_ok=True); x = np.load(ROOT / 'scratch/proj8m.f16.npy', mmap_mode='r'); pos = 0
    for b in blocks:
        ix = order[pos:pos + b['rows']]; pos += b['rows']
        for i, a in enumerate(range(0, b['rows'], 100000)):
            p = emb / f"{b['name']}-{i:03d}.npy"
            if not p.with_suffix('.done').exists():
                sel = ix[a:a + 100000]; so = np.argsort(sel); v = np.empty((len(sel), 768), np.float16); v[so] = x[sel[so]]
                np.save(p, v); p.with_suffix('.done').write_text('')
    (emb / 'manifest.json').write_text(json.dumps(dict(rows=N, dim=768, model='lightonai/DenseOn (OpenAlex title + abstract)', prompt='document: ',
                                                       blocks=[dict(name=b['name'], rows=b['rows'], chunks_dir=b['chunks_dir']) for b in blocks])))
    # chunk parquets: the item view shows title, then field / subfield / topic / year
    for b in blocks:
        d = INP / 'chunks' / b['chunks_dir'] / 'train'; d.mkdir(parents=True, exist_ok=True)
        if (d / '000.parquet').exists():
            continue
        sub = tab.take(pa.array(order[[o['global_start'] for o in offsets if o['block'] == b['name']][0]:][:b['rows']]))
        text = [f"{ti or '(untitled)'}\n\n{fi} · {sf} · {tp} · {yr}" for ti, fi, sf, tp, yr in zip(*(sub.column(c).to_pylist() for c in ('title', 'field', 'subfield', 'topic', 'year')))]
        url = [f'https://doi.org/{v[16:] if v.startswith("https://doi.org/") else v}' if v else None for v in sub.column('doi').to_pylist()]
        pq.write_table(pa.table(dict(chunk_text=text, chunk_index=np.zeros(len(text), np.int64), id=[f'openalex-store-row:{r}' for r in sub.column('store_row').to_pylist()], url=url)), d / '000.parquet')
    (INP / 'prep.json').write_text(json.dumps(dict(arm3=arm3, arm2=arm2, rows=N, blocks=[(b['name'], b['label'], b['rows']) for b in blocks], seconds=time.monotonic() - t0), indent=1))
    print('prep', len(blocks), 'blocks', round(time.monotonic() - t0), 's', flush=True)


def levels(arm3):
    """Per D3 bottom-up cell at each level: mass-weighted mean 3D position of its references, mass,
    majority field and subfield with purity, three most common topics. A reference's leaf is the
    centroid it is placed against (its pq32 nearest)."""
    from collections import Counter
    tab = metadata(); out = E / 'e4-levels'; out.mkdir(exist_ok=True)
    z = np.load(TREE); kept = np.load(ROOT / 'c/d1-emeans-5-k262144/kept.npz')['vectors'].astype(np.float32)
    leaf_of = {v.tobytes(): i for i, v in enumerate(z['l3'].astype(np.float32))}
    k2l = np.array([leaf_of[v.tobytes()] for v in kept]); assert len(set(k2l)) == len(kept)
    top1 = np.load(E / 'e1-k262144' / f'top15-reference-8000000.npy', mmap_mode='r')[:N, 0]
    leaf = k2l[top1]; l2 = z['p3'][leaf]; l1 = z['p2'][l2]
    P = np.load(E / arm3 / 'reference.npy', mmap_mode='r')[:N].astype(np.float64)
    cols = {c: np.array([v or '' for v in tab.column(c).to_pylist()], dtype=object) for c in ('field', 'subfield', 'topic')}
    res = {}
    for name, lab, K in (('l1', l1, 512), ('l2', l2, 8192), ('l3', leaf, len(z['l3']))):
        mass = np.bincount(lab, minlength=K); pos = np.zeros((K, 3)); np.add.at(pos, lab, P); pos /= np.maximum(mass, 1)[:, None]
        np.save(out / f'{name}-position.npy', pos.astype(np.float32)); np.save(out / f'{name}-mass.npy', mass)
        if name == 'l3':
            res[name] = dict(cells=K, occupied=int((mass > 0).sum())); continue
        cells = []
        o = np.argsort(lab, kind='stable'); b = np.r_[0, np.cumsum(mass)]
        for c in range(K):
            ix = o[b[c]:b[c + 1]]
            if not len(ix):
                cells.append(dict(cell=c, mass=0)); continue
            rec = dict(cell=c, mass=int(len(ix)), position=pos[c].round(4).tolist())
            for lv in ('field', 'subfield'):
                (top, n), = Counter(cols[lv][ix]).most_common(1); rec[lv] = top; rec[lv + '_purity'] = round(n / len(ix), 4)
            rec['topics'] = [t for t, _ in Counter(cols['topic'][ix]).most_common(3)]
            cells.append(rec)
        (out / f'{name}-cells.json').write_text(json.dumps(cells))
        lv = 'field' if name == 'l1' else 'subfield'
        shown = [c for c in cells if c['mass'] and c[lv + '_purity'] >= .5]
        res[name] = dict(cells=K, occupied=int((mass > 0).sum()), labelled_at_50pct=len(shown), label_level=lv,
                         median_purity=float(np.median([c[lv + '_purity'] for c in cells if c['mass']])))
    (out / 'levels.json').write_text(json.dumps(dict(arm=arm3, **res), indent=1)); print('levels', res, flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
