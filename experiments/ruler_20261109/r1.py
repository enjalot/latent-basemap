"""R1: label and tolerance scores at 1M/2M/4M/full references, from saved coordinates."""
import csv, glob, json, sys, time
from pathlib import Path

import numpy as np

from basemap.coarse.protocol import array_sha256
from basemap.ruler import score as S

OUT = Path('/data2/latent-basemap-research/ruler-20261109/r1')
SCR = Path('/data2/latent-basemap-research/ruler-20261109/scratch')
UC = Path('/data2/latent-basemap-research/universality-capacity-20261028/data')
NEXT = Path('/data2/latent-basemap-research/next-20261105')
COARSE = Path('/data2/latent-basemap-research/coarse-20261109/coordinates')
ROSTER = json.load(open('/home/enjalot/code/latent-labs/research/campaigns/basemap-coarse-20261109/registrations/measurement-roster-v1.json'))
META = '/data/openalex-denseon/20261012T073823Z/candidate-pool/metadata/*.parquet'
FULL = 6275644
MIN_ROW = 2260008  # below this are predecessor reserves and the 255K panel; never read
TIERS = {'openalex': (1000000, 2000000, 4000000, FULL), 'monet': (1000000, 2000000, 4000000)}
MAPS = {'openalex': ['UC_W2048_D3', 'UC_W2048_D2', 'UC_W1024_D3', 'UC_W1024_D2', 'EXISTING_W1024_D3__none', 'BENCH_D2', 'BENCH_D3', 'DENSE_L16', 'DENSE_L64', 'W14_SELF_ANCHOR_U458752__none', 'W4_W4096_D3'],
        'monet': ['UC_W2048_D3', 'UC_W2048_D2', 'UC_W1024_D3', 'UC_W1024_D2', 'EXISTING_W1024_D3__none', 'BENCH_D2', 'DENSE_L16', 'DENSE_L64', 'W14_SELF_ANCHOR_U458752__none']}
FULL_MAPS = ('UC_W2048_D3', 'UC_W2048_D2', 'W4_W4096_D3')
W4FIT = Path('/data2/latent-basemap-research/ruler-20261109/w4/fits/openalex-A4000000-w4096-d3-s42')  # C4 width-4096 fit


def truth_dir(ds, n):
    if n == 2000000:
        return NEXT / 'truth' / ds / 'retained/2000000'
    return UC / ds / 'truth-clean-v1' / str(n)


def queries(ds):
    q = np.load(UC / ds / 'evaluation-v1/queries.npz')
    return q['vectors'][:S.DEV], q['ids'][:S.DEV].astype(np.int64), q['source_rows'][:S.DEV].astype(np.int64), q['families'][:S.DEV]


def reference_ids(ds):
    ids = np.load(UC / ds / 'roles/reference_clean.ids.npy', mmap_mode='r')
    prefix = np.load(NEXT / 'shared' / f'{ds}-reference/retained/ids.npy', mmap_mode='r')
    assert np.array_equal(np.asarray(prefix), np.asarray(ids[:len(prefix)]).astype(prefix.dtype)), 'canonical references differ from the role order'
    return ids


def reference_vectors(ds):
    """4M canonical memmap plus, for OpenAlex, the scratch tail; returned in role order."""
    head = np.load(NEXT / 'shared' / f'{ds}-reference/scratch/canonical.npy', mmap_mode='r')
    if ds != 'openalex':
        return head
    tail = np.load(SCR / 'openalex-reference-tail.npy', mmap_mode='r')
    return np.concatenate([np.asarray(head), np.asarray(tail)]).astype(np.float32)


def make_tail():
    """Canonical FP32 for clean reference rows 4M..6.28M, read through the verified store."""
    from experiments.structured_basemap_20261031 import sources
    src = sources.Source('openalex')
    role = src.role('reference_clean')
    assert len(role) == FULL
    rows = np.asarray(role.rows)[4000000:]
    assert rows.min() >= MIN_ROW
    SCR.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(SCR / 'openalex-reference-tail.npy', mode='w+', dtype=np.float32, shape=(FULL - 4000000, 768))
    order = np.argsort(rows, kind='stable')
    t0 = time.monotonic()
    for b in range(0, len(order), 20000):
        pos = order[b:b + 20000]
        out[pos] = role[4000000 + pos]
        if b % 400000 == 0:
            print('tail', b, time.monotonic() - t0, flush=True)
    out.flush()
    src.close()
    print('tail done', time.monotonic() - t0)


def project_tail(*arms):
    """Project the 2.28M tail through the wide global networks; CPU, same path as the roster."""
    import torch
    torch.set_num_threads(6)
    from basemap.coarse.models import global_checkpoint, forward_global
    tail = np.load(SCR / 'openalex-reference-tail.npy', mmap_mode='r')
    for arm in arms or FULL_MAPS:
        if arm == 'W4_W4096_D3':
            fit = json.loads((W4FIT / 'fit.json').read_text())
            item = dict(model=dict(path=fit['model']['path']), input_policy='canonical_float32')  # fit_w4 projects with the default policy
        else:
            item = next(m for m in ROSTER['maps'] if m['dataset'] == 'openalex' and m['arm'] == arm)
        net, meta = global_checkpoint(item['model']['path'], 'cpu')
        out = OUT / 'coords/openalex' / arm
        if (out / 'reference-tail.npy').exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        z = np.empty((len(tail), meta['dimension']), np.float32)
        t0 = time.monotonic()
        for a in range(0, len(tail), 65536):
            z[a:a + 65536] = forward_global(net, tail[a:a + 65536], input_policy=item['input_policy'])
        np.save(out / 'reference-tail.npy', z)
        print(arm, 'projected', time.monotonic() - t0, flush=True)


def labels(ds):
    """OpenAlex label codes for reference rows and queries; None for MONET."""
    p = OUT / 'labels-openalex.npz'
    if ds != 'openalex':
        return None
    if not p.exists():
        import pyarrow.parquet as pq
        rows = np.load(UC / 'openalex/roles/reference_clean.rows.u32.npy').astype(np.int64)
        qrows = queries('openalex')[2]
        assert rows.min() >= MIN_ROW and qrows.min() >= MIN_ROW
        want = np.unique(np.r_[rows, qrows])
        code = {lv: {} for lv in S.LEVELS}
        lab = {lv: np.full(len(want), -1, np.int32) for lv in S.LEVELS}
        for f in sorted(glob.glob(META)):
            t = pq.read_table(f, columns=['store_row', *S.LEVELS], filters=[('store_row', '>=', MIN_ROW)])
            r = t.column('store_row').to_numpy().astype(np.int64)
            pos = np.searchsorted(want, r); pos[pos >= len(want)] = 0
            hit = want[pos] == r
            for lv in S.LEVELS:
                col = t.column(lv).take(np.flatnonzero(hit)).to_pylist()
                d = code[lv]
                lab[lv][pos[hit]] = [(-1 if v is None else d.setdefault(v, len(d))) for v in col]
        out = dict(want=want)
        for lv in S.LEVELS:
            out[lv] = lab[lv]; out[lv + '_names'] = np.array(list(code[lv]))
        np.savez(p, **out)
    z = np.load(p, allow_pickle=False)
    want = z['want']; rows = np.load(UC / 'openalex/roles/reference_clean.rows.u32.npy').astype(np.int64); qrows = queries('openalex')[2]
    rp = np.searchsorted(want, rows); qp = np.searchsorted(want, qrows)
    assert np.array_equal(want[rp], rows) and np.array_equal(want[qp], qrows)
    ql = {lv: z[lv][qp] for lv in S.LEVELS}; rl = {lv: z[lv][rp] for lv in S.LEVELS}
    return ql, rl


def context(ds):
    Qv, qi, _, _ = queries(ds)
    ids = np.asarray(reference_ids(ds)).astype(np.int64)
    R = reference_vectors(ds)
    S.build_context(Qv, R, ids[:len(R)], TIERS[ds], OUT / 'context' / ds)
    for N in TIERS[ds]:
        if truth_dir(ds, N).exists():
            ctx = np.load(OUT / 'context' / ds / f'context-{N}.npz')
            m, d = S.check_context_against_truth(ctx, S.load_truth_dir(truth_dir(ds, N)))
            print(ds, N, 'CPU context reproduces saved truth id fraction', m, 'max mass diff', d, flush=True)
            assert m > .9995


def truth_for(ds, N, ctx):
    t = truth_dir(ds, N)
    if t.exists():
        return S.load_truth_dir(t)
    o = ctx['truth_offsets']
    return dict(offsets=o, ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(S.DEV, N, np.int64), cutoff=ctx['cutoff'], meta=dict(metric='cosine', tie_policy='cpu-fp32 exact equality, fractional boundary mass', k=15))


def coordinates(ds, arm, N):
    if arm.startswith('C_'):
        d = Path('/data2/latent-basemap-research/ruler-20261109/c') / arm[2:]
        q, r = np.load(d / 'query.npy', mmap_mode='r'), np.load(d / 'reference.npy', mmap_mode='r')
    elif arm.startswith('E_'):  # Part E cells
        d = Path('/data2/latent-basemap-research/ruler-20261109/e') / arm[2:]
        q, r = np.load(d / 'query.npy', mmap_mode='r'), np.load(d / 'reference.npy', mmap_mode='r')
    elif arm.startswith('F_'):  # Part F cells
        d = Path('/data2/latent-basemap-research/ruler-20261109/f') / arm[2:]
        q, r = np.load(d / 'query.npy', mmap_mode='r'), np.load(d / 'reference.npy', mmap_mode='r')
    elif arm == 'W4_W4096_D3':
        q, r = np.load(W4FIT / 'query.npy', mmap_mode='r'), np.load(W4FIT / 'reference.npy', mmap_mode='r')
    elif arm.startswith('DENSE') or arm.startswith('P'):
        item = next(m for m in ROSTER['maps'] if m['dataset'] == ds and m['arm'] == arm)
        q, r = (np.load(item['coordinates'][k]['path'], mmap_mode='r') for k in ('query', 'reference'))
    else:
        q, r = (np.load(COARSE / ds / arm / f'{k}.npy', mmap_mode='r') for k in ('query', 'reference'))
    assert q.shape[0] >= S.DEV and r.shape[0] == 4000000
    q = np.array(q[:S.DEV], np.float32)
    if N <= 4000000:
        return q, np.array(r[:N], np.float32)
    assert ds == 'openalex' and N == FULL and arm in FULL_MAPS
    tail = np.load(OUT / 'coords/openalex' / arm / 'reference-tail.npy')
    return q, np.concatenate([np.asarray(r), tail]).astype(np.float32)


def score(ds, arm, N):
    N = int(N)
    target = OUT / 'per-query' / ds / arm / f'{N}.npz'
    if target.exists():
        return
    t0 = time.monotonic()
    Qv, qi, _, _ = queries(ds)
    ids = np.asarray(reference_ids(ds))[:N].astype(np.int64)
    R = reference_vectors(ds) if N > 4000000 else np.load(NEXT / 'shared' / f'{ds}-reference/scratch/canonical.npy', mmap_mode='r')
    ctx = dict(np.load(OUT / 'context' / ds / f'context-{N}.npz'))
    lab = labels(ds)
    ql, rl = lab if lab else ({}, {})
    rl = {k: v[:N] for k, v in rl.items()}
    qm, rm = coordinates(ds, arm, N)
    truth = truth_for(ds, N, ctx)
    res, I = S.score_map(qm, rm, ids, qi, truth, ctx, Qv, R, ql, rl)
    res['top15'] = I[:, :15].astype(np.int32)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **res)
    print(ds, arm, N, 'scored', round(time.monotonic() - t0), 's', flush=True)


def score_all(ds):
    for N in TIERS[ds]:
        arms = MAPS[ds] if N <= 4000000 else FULL_MAPS
        for arm in arms:
            score(ds, arm, N)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
