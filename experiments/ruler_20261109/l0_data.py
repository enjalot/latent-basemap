"""L0 data on the October 19 benchmark's OpenAlex roles: dev queries and proj_8m references.

Reads only admitted public roles (dev_queries, proj_8m) through the October Source, checks
rows against the benchmark's protected-row registry, and never opens test_queries.
"""
import glob, json, sys, time
from pathlib import Path

import numpy as np

from basemap.ruler import score as S

OUT = Path('/data2/latent-basemap-research/ruler-20261109/l0')
SCR = Path('/data2/latent-basemap-research/ruler-20261109/scratch')
BENCH = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/openalex-denseon')
ROLES = BENCH / 'roles-rowwise-v1'
PROTECTED = BENCH / 'identity/protected_store_rows.v3.u32.npy'
META = '/data/openalex-denseon/20261012T073823Z/candidate-pool/metadata/*.parquet'
TRUTH = Path('/data2/latent-basemap-research/tile-zoom-20261022/truth/openalex-denseon')
TIERS = (1000000, 2000000, 4000000, 8000000)  # contexts: 4M/8M from context(), 1M/2M from context_small()
NREF = 8000000


def rows(role):
    assert role in ('dev_queries', 'proj_8m')
    r = np.load(ROLES / f'{role}.source_rows.i64.npy'); ids = np.load(ROLES / f'{role}.stable_ids.npy').astype(np.int64)
    return r, ids


def guard():
    prot = np.load(PROTECTED).astype(np.int64)
    for role in ('dev_queries', 'proj_8m'):
        r, _ = rows(role)
        assert not np.isin(r, prot).any(), role
    print('no protected rows in dev_queries or proj_8m', flush=True)


def vectors():
    """Dev-query vectors (float32, unit) and proj_8m raw store rows (float16) in scratch."""
    from experiments.openalex_scale48_20261024.public_source import Source
    guard()
    src = Source('openalex-denseon')
    q = src.vectors('dev_queries', normalize=True).astype(np.float32)
    np.save(OUT / 'queries.f32.npy', q)
    dest = np.lib.format.open_memmap(SCR / 'proj8m.f16.npy', mode='w+', dtype=np.float16, shape=(NREF, 768))
    t = time.monotonic()
    for a in range(0, NREF, 500000):
        dest[a:a + 500000] = src.vectors('proj_8m', slice(a, a + 500000), normalize=False)
        print('proj_8m', a + 500000, round(time.monotonic() - t), flush=True)
    dest.flush(); del dest
    # same normalization as Source(normalize=True) on a sample
    x = np.load(SCR / 'proj8m.f16.npy', mmap_mode='r')
    pick = np.sort(np.random.default_rng(0).choice(NREF, 4096, replace=False))
    a = np.asarray(x[pick], np.float32); a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = src.vectors('proj_8m', pick, normalize=True)
    assert np.array_equal(a, b), 'normalization differs'
    src.close()
    print('vectors done', flush=True)


def unit_refs(n=NREF):
    x = np.load(SCR / 'proj8m.f16.npy', mmap_mode='r')
    out = np.empty((n, 768), np.float32)
    for a in range(0, n, 500000):
        v = np.asarray(x[a:a + 500000], np.float32); v /= np.linalg.norm(v, axis=1, keepdims=True); out[a:a + 500000] = v
    return out


def labels():
    """Label codes for dev queries and proj_8m references (store_row join), -1 when missing."""
    import pyarrow.parquet as pq
    p = OUT / 'labels.npz'
    if p.exists():
        return
    qr, _ = rows('dev_queries'); rr, _ = rows('proj_8m')
    want = np.unique(np.r_[qr, rr])
    code = {lv: {} for lv in S.LEVELS}
    lab = {lv: np.full(len(want), -1, np.int32) for lv in S.LEVELS}
    lo = int(want.min())
    for f in sorted(glob.glob(META)):
        t = pq.read_table(f, columns=['store_row', *S.LEVELS], filters=[('store_row', '>=', lo)])
        sr = t.column('store_row').to_numpy().astype(np.int64)
        pos = np.searchsorted(want, sr); ok = (pos < len(want)) & (want[np.minimum(pos, len(want) - 1)] == sr)
        for lv in S.LEVELS:
            vals = t.column(lv).to_pylist()
            c = code[lv]
            v = np.array([c.setdefault(s, len(c)) if s is not None else -1 for s in vals], np.int32)
            lab[lv][pos[ok]] = v[ok]
    out = {}
    for name, r in (('q', qr), ('r', rr)):
        pos = np.searchsorted(want, r)
        for lv in S.LEVELS:
            out[f'{name}_{lv}'] = lab[lv][pos]
    np.savez_compressed(p, **out)
    print({k: float((v >= 0).mean()) for k, v in out.items()}, flush=True)


def project_uc():
    """UC_W2048_D3 coordinates for the benchmark dev queries and 8M proj_8m references (CPU)."""
    import torch
    torch.set_num_threads(8)
    from basemap.coarse.models import global_checkpoint, forward_global
    roster = json.loads(Path('/home/enjalot/code/latent-labs/research/campaigns/basemap-coarse-20261109/registrations/measurement-roster-v1.json').read_text())
    item = next(m for m in roster['maps'] if m['dataset'] == 'openalex' and m['arm'] == 'UC_W2048_D3')
    from basemap.coarse.io import sha
    assert sha(item['model']['path']) == item['model']['sha256']
    net, meta = global_checkpoint(item['model']['path'], 'cpu')
    d = OUT / 'coords/UC_W2048_D3'; d.mkdir(parents=True, exist_ok=True)
    q = np.load(OUT / 'queries.f32.npy')
    np.save(d / 'query.npy', forward_global(net, q, input_policy=item['input_policy']))
    x = np.load(SCR / 'proj8m.f16.npy', mmap_mode='r')
    z = np.lib.format.open_memmap(d / 'reference.npy', mode='w+', dtype=np.float32, shape=(NREF, meta['dimension']))
    t = time.monotonic()
    for a in range(0, NREF, 65536):
        v = np.asarray(x[a:a + 65536], np.float32); v /= np.linalg.norm(v, axis=1, keepdims=True)
        z[a:a + 65536] = forward_global(net, v, input_policy=item['input_policy'])
        if a % 1048576 == 0:
            print('uc', a, round(time.monotonic() - t), flush=True)
    z.flush()
    print('uc done', round(time.monotonic() - t), flush=True)


def context():
    q = np.load(OUT / 'queries.f32.npy')
    _, ids = rows('proj_8m')
    R = unit_refs()
    S.build_context(q, R, ids, (4000000, 8000000), OUT / "context")  # as run on Nov 10
    for N in TIERS:
        ctx = np.load(OUT / 'context' / f'context-{N}.npz')
        m, d = S.check_context_against_truth(ctx, S.load_truth_dir(TRUTH / f'projection-{N}'))
        print(N, 'CPU context reproduces saved truth id fraction', m, 'max mass diff', d, flush=True)


def context_small():
    """Part C: contexts at 1M and 2M references (prefixes of proj_8m), checked against the saved truth."""
    q = np.load(OUT / 'queries.f32.npy')
    _, ids = rows('proj_8m')
    R = unit_refs(2000000)
    S.build_context(q, R, ids[:2000000], (1000000, 2000000), OUT / 'context')
    for N in (1000000, 2000000):
        ctx = np.load(OUT / 'context' / f'context-{N}.npz')
        m, d = S.check_context_against_truth(ctx, S.load_truth_dir(TRUTH / f'projection-{N}'))
        print(N, 'CPU context reproduces saved truth id fraction', m, 'max mass diff', d, flush=True)


if __name__ == '__main__':
    for step in sys.argv[1:]:
        globals()[step]()
