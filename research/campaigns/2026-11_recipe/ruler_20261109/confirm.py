"""Sealed confirmation of the 84.7M MiniLM builds (G7's frozen N6 maps and J1's chain), run once.

Self-contained on purpose: it reads frozen build files and query vectors and computes every score itself on the GPU, so
the same code can first be proven on the development queries against the published numbers and then run once on the
sealed test queries.

  freeze           hash the build files and this script into k/confirm/manifest.json (before anything sealed is opened)
  run dev          validation: must reproduce J1's and T1's development numbers
  run test         the confirmation; refuses without the manifest, a matching script hash, the owner's approval token,
                   or if it has already run

Maps (all N6): network, flat21 (d50 and exact lookup), flat18 (d50), chain c21-18-15 (d50).
Scores per query, in the full population (84,674,573 rows):
  wide@k   share of the k nearest map rows that are in the query's true top 0.1% (84,674 rows), k = 15 .. 10,000
  B15      share of the true 15 nearest among the 15 nearest on the map
  R0.1%    share of the true top 0.1% among the nearest 0.1% on the map
Truth and map neighbors are exact float32 GPU passes. Groups: outside (query row not among D2's 100M rows) is primary.
"""
import hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); G = ROOT / 'g'; T1 = G / 't1-n6'; JM = ROOT / 'j' / 'minilm'
OUT = ROOT / 'k' / 'confirm'
ROLES = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix/roles-v5')
N = 100000000; D = 384; CH = 1 << 20; KS = (15, 100, 400, 2000, 10000)
TOKEN = 'owner-approved-2026-11-17'
FILES = {
    'population': T1 / 'population-d2.u32.npy', 'd2-global': T1 / 'd2-global.i64.npy', 'pq32': T1 / 'pq32.faiss',
    'world-k21': T1 / 'world-k21.npy', 'world-k18': T1 / 'world-k18.npy', 'world-chain': JM / 'worlds' / 'c21-18-15.npz',
    'layer-network': T1 / 'network.f32.npy', 'layer-flat21': T1 / 'layer-k21.f32.npy', 'layer-flat18': T1 / 'layer-k18.f32.npy',
    'layer-chain': JM / 'maps' / 'c21-18-15' / 'layer.f32.npy',
    'centroids-k21': Path('/data/latent-basemap/ruler-20261109-overflow/d/d2-k2097152/centroids.npy'),
    'centroids-k18': Path('/data/latent-basemap/ruler-20261109-overflow/d/d2-k262144/centroids.npy'),
    'model': G / 't2/minilm/fits/minilm-n6000000-w2048-d3-s42/model-u650874.pt',
}
MAPS = {  # name: (level, lookup, world key, layer key)
    'network': (None, None, None, 'layer-network'), 'flat21-d50': (21, 'd50', 'world-k21', 'layer-flat21'), 'flat21-exact': (21, 'exact', 'world-k21', 'layer-flat21'),
    'flat18-d50': (18, 'd50', 'world-k18', 'layer-flat18'), 'chain-d50': (21, 'd50', 'world-chain', 'layer-chain'),
}
LINES = [
    'G7: flat21-d50 minus network on wide@15, outside group, paired 95% interval above zero',
    'G7: flat21-d50 keeps at least 95% of flat21-exact\'s gain over the network on wide@15, outside group',
    'J1: chain-d50 within 1.5 points of flat21-d50 on wide@15 and on B15, outside group',
    'J1: chain-d50 within 5 points of flat18-d50 on wide@100 and wide@400, outside group',
    'J1: chain-d50 not below flat21-d50 or flat18-d50 on wide@2000, outside group',
]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def freeze():
    OUT.mkdir(parents=True, exist_ok=True); m = OUT / 'manifest.json'
    assert not m.exists(), 'already frozen'
    g7 = json.loads((G / 'g7-confirmation-manifest.json').read_text())['files']
    g7sha = {v['path']: v['sha256'] for v in g7.values() if 'path' in v}
    rec = dict(schema='ruler-k-sealed-confirmation-v1', frozen=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), script_sha256=sha(__file__), maps={k: list(map(str, v)) for k, v in MAPS.items()},
               lines=LINES, primary_group='outside', ks=list(KS), bootstrap='paired over queries, 2,000 resamples, seed 20261117',
               sealed_role=str(ROLES / 'test_queries.source_rows.i64.npy'), files={})
    for k, p in FILES.items():
        h = sha(p); rec['files'][k] = dict(path=str(p), bytes=p.stat().st_size, sha256=h)
        if str(p) in g7sha:
            assert g7sha[str(p)] == h, f'{k} changed since the G7 freeze'; rec['files'][k]['matches_g7_freeze'] = True
        print('hashed', k, h[:12], flush=True)
    m.write_text(json.dumps(rec, indent=1)); print('frozen', m)


def check_frozen(role):
    m = json.loads((OUT / 'manifest.json').read_text())
    assert m['script_sha256'] == sha(__file__), 'script changed since the freeze'
    if role == 'test':
        assert os.environ.get('CONFIRM_OPEN_SEALED') == TOKEN, 'no owner approval token'
        assert not (OUT / 'test' / 'OPENED').exists(), 'the sealed role has already been opened'
        assert (OUT / 'dev' / 'result.json').exists(), 'run the development validation first'
        for k, p in FILES.items():  # the big layers were hashed at freeze; re-check sizes and the small files' hashes
            assert p.stat().st_size == m['files'][k]['bytes'], k
            if p.stat().st_size < 1 << 28:
                assert sha(p) == m['files'][k]['sha256'], k
    return m


def query_vectors(role, out):
    from experiments.ruler_20261109 import f5
    rows = np.load(ROLES / f'{role}_queries.source_rows.i64.npy').astype(np.int64)
    if role == 'dev':
        Qv = f5.gather(rows); ref = np.load(ROOT / 'f/f5/queries.f32.npy'); assert np.abs(Qv - ref).max() < 1e-6, 'gather does not reproduce the dev vectors'
    else:
        (out / 'OPENED').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())); Qv = f5.gather(rows)
    d2g = np.load(T1 / 'd2-global.i64.npy'); inside = np.isin(rows, d2g)
    if role == 'dev':
        assert np.array_equal(inside, np.load(G / 't1' / 'dev-inside-d2.npy'))
    return rows, np.ascontiguousarray(Qv, np.float32), inside


def truth(Qv, out):
    """Exact true top 0.1% (ids as population positions, by descending cosine) of every query: one float32 GPU pass."""
    import torch
    from experiments.ruler_20261109 import d2, t1
    p = out / 'true-top.i32.npy'
    if p.exists():
        return np.load(p, mmap_mode='r')
    pop = np.load(T1 / 'population-d2.u32.npy'); npop = len(pop); ntop = npop // 1000; pidx = np.full(N, -1, np.int32); pidx[pop] = np.arange(npop, dtype=np.int32)
    rows = d2.Rows(); nq = len(Qv); torch.backends.cuda.matmul.allow_tf32 = False
    Qt = torch.from_numpy(Qv).cuda(); tv = torch.full((nq, ntop), -9.0, device='cuda'); ti = torch.zeros((nq, ntop), dtype=torch.int32, device='cuda'); t0 = time.monotonic()
    for a, xh in t1._prefetch(rows, [(a, min(a + CH, N)) for a in range(0, N, CH)]):
        k = pidx[a:a + len(xh)]; m = k >= 0
        if not m.any():
            continue
        x = torch.from_numpy(xh[m]).cuda(); x /= x.norm(dim=1, keepdim=True); ids = torch.from_numpy(k[m]).cuda()
        for q0 in range(0, nq, 256):
            s = Qt[q0:q0 + 256] @ x.T; v, i = torch.topk(torch.cat([tv[q0:q0 + 256], s], 1), ntop, dim=1); del s
            old = torch.gather(ti[q0:q0 + 256], 1, i.clamp(max=ntop - 1)); new = ids[(i - ntop).clamp(min=0)]
            ti[q0:q0 + 256] = torch.where(i < ntop, old, new); tv[q0:q0 + 256] = v
        if (a // CH) % 10 == 0:
            print('truth', a + len(xh), round(time.monotonic() - t0), 's', flush=True)
    np.save(out / 'true-sim32.npy', tv[:, :32].cpu().numpy()); np.save(out / 'true-thr.npy', tv[:, -1].cpu().numpy()); np.save(p, ti.cpu().numpy())
    del tv, ti, Qt; torch.cuda.empty_cache(); return np.load(p, mmap_mode='r')


def lookups(Qv, out):
    """Each query's 15 nearest centroids at 2^21 and 2^18: exact, and d50 (pq32 shortlist of 50, float16 rerank)."""
    import faiss
    from experiments.ruler_20261109 import c_layer as CL, f1 as F1, j as J
    os.environ['RULER_TOPK_DEVICE'] = 'cuda'; ix = faiss.read_index(str(FILES['pq32'])); res = {}
    for b in (21, 18):
        V = J.unit(np.load(FILES[f'centroids-k{b}'])); pe = out / f'q-exact-k{b}.npy'; pd = out / f'q-d50-k{b}.npy'
        if not pd.exists():
            np.save(pe, CL.topk(lambda s: Qv[s], len(Qv), V, k=15)); Dpq = ix.sa_decode(ix.sa_encode(V)).astype(np.float32)
            S = CL.topk(lambda s: Qv[s], len(Qv), Dpq, k=50); np.save(pd, F1.rerank(S, lambda s: Qv[s], F1.f16(V), len(Qv)))
        res[b] = (np.load(pe), np.load(pd), V)
    return res


def query_positions(Qv, lk, out):
    from experiments.ruler_20261109 import f1 as F1, t1, t3
    pos = {}
    for name, (b, how, wkey, _) in MAPS.items():
        p = out / f'query-{name}.npy'
        if not p.exists():
            if b is None:
                q = t1.net_cpu(Qv)
            else:
                W = np.load(FILES[wkey]); W = (W['W'] if wkey == 'world-chain' else W).astype(np.float64); ex, d50, V = lk[b]
                q = t3.place_all(ex if how == 'exact' else d50, lambda s: Qv[s], W, V if how == 'exact' else F1.f16(V), {})
            assert np.isfinite(q).all(); np.save(p, np.asarray(q, np.float32))
        pos[name] = np.load(p)
    return pos


def map_scores(name, q, true, out):
    """Exact nearest 0.1% of the population on the map for every query (GPU), then the per-query scores."""
    import torch
    p = out / f'score-{name}.npz'
    if p.exists():
        return dict(np.load(p))
    pop = np.load(T1 / 'population-d2.u32.npy'); R = torch.from_numpy(np.ascontiguousarray(np.load(FILES[MAPS[name][3]], mmap_mode='r')[pop], np.float32)).cuda()
    npop = len(pop); K = npop // 1000; nq = len(q); Q = torch.from_numpy(np.asarray(q, np.float32)).cuda(); t0 = time.monotonic()
    wide = np.zeros((nq, len(KS)), np.float32); r01 = np.zeros(nq, np.float32); b15 = np.zeros(nq, np.float32); top15 = np.zeros((nq, 15), np.int32)
    for q0 in range(0, nq, 256):
        qb = Q[q0:q0 + 256]; bd = torch.full((len(qb), K), float('inf'), device='cuda'); bi = torch.zeros((len(qb), K), dtype=torch.int32, device='cuda')
        for a in range(0, npop, CH):
            r = R[a:a + CH]; d = (qb[:, 0, None] - r[None, :, 0]) ** 2; d += (qb[:, 1, None] - r[None, :, 1]) ** 2; d += (qb[:, 2, None] - r[None, :, 2]) ** 2
            v, i = torch.topk(torch.cat([bd, d], 1), K, dim=1, largest=False); del d
            old = torch.gather(bi, 1, i.clamp(max=K - 1)); new = (i - K).clamp(min=0).to(torch.int32) + a
            bi = torch.where(i < K, old, new); bd = v
        tb = torch.from_numpy(np.asarray(true[q0:q0 + 256])).cuda()
        for j in range(len(qb)):
            hit = torch.isin(bi[j], tb[j]); c = torch.cumsum(hit.float(), 0)
            wide[q0 + j] = [float(c[k - 1]) / k for k in KS]; r01[q0 + j] = float(c[-1]) / K
            b15[q0 + j] = float(torch.isin(bi[j, :15], tb[j, :15]).float().mean())
        top15[q0:q0 + 256] = bi[:, :15].cpu().numpy()
        print('map', name, q0, round(time.monotonic() - t0), 's', flush=True)
    del R, Q; torch.cuda.empty_cache()
    res = dict(wide=wide, r01=r01, b15=b15, top15=top15); np.savez(p, **res); return res


def boot(x, seed=20261117, n=2000):
    rng = np.random.default_rng(seed); m = x[rng.integers(0, len(x), (n, len(x)))].mean(1); return [float(x.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def run(role):
    from experiments.ruler_20261109 import j as J
    assert role in ('dev', 'test'); check_frozen(role); out = OUT / role; out.mkdir(parents=True, exist_ok=True)
    rows, Qv, inside = query_vectors(role, out); np.save(out / 'inside.npy', inside)
    g = J.lease(f'k-confirm-{role}'); t0 = time.monotonic()
    try:
        true = truth(Qv, out); lk = lookups(Qv, out)
    finally:
        g.release()
    pos = query_positions(Qv, lk, out); del lk
    g = J.lease(f'k-confirm-{role}-maps')
    try:
        S = {name: map_scores(name, pos[name], true, out) for name in MAPS}
    finally:
        g.release()
    res = dict(role=role, queries=int(len(rows)), inside=int(inside.sum()), outside=int((~inside).sum()), seconds=time.monotonic() - t0, groups={}, lines={})
    for gname, m in (('outside', ~inside), ('inside', inside), ('all', np.ones(len(rows), bool))):
        res['groups'][gname] = {name: dict(**{f'wide@{k}': 100 * float(s['wide'][m, i].mean()) for i, k in enumerate(KS)}, B15=100 * float(s['b15'][m].mean()), **{'R0.1%': 100 * float(s['r01'][m].mean())})
                                for name, s in S.items()}
    o = ~inside; w = lambda name, k: 100 * S[name]['wide'][o, KS.index(k)]; b = lambda name: 100 * S[name]['b15'][o]
    L = res['lines']
    L['flat21-d50 - network, wide@15'] = boot(w('flat21-d50', 15) - w('network', 15))
    gain_e = float((w('flat21-exact', 15) - w('network', 15)).mean()); L['share of exact gain kept by d50, wide@15'] = float((w('flat21-d50', 15) - w('network', 15)).mean()) / gain_e
    L['chain - flat21, wide@15'] = boot(w('chain-d50', 15) - w('flat21-d50', 15)); L['chain - flat21, B15'] = boot(b('chain-d50') - b('flat21-d50'))
    for k in (100, 400):
        L[f'chain - flat18, wide@{k}'] = boot(w('chain-d50', k) - w('flat18-d50', k))
    L['chain - flat21, wide@2000'] = boot(w('chain-d50', 2000) - w('flat21-d50', 2000)); L['chain - flat18, wide@2000'] = boot(w('chain-d50', 2000) - w('flat18-d50', 2000))
    L['chain - network, wide@15'] = boot(w('chain-d50', 15) - w('network', 15))
    res['pass'] = {
        'G7 d50 beats network': L['flat21-d50 - network, wide@15'][1] > 0, 'G7 d50 keeps 95% of exact gain': L['share of exact gain kept by d50, wide@15'] >= .95,
        'J1 chain within 1.5 at 15 and on B15': L['chain - flat21, wide@15'][0] >= -1.5 and L['chain - flat21, B15'][0] >= -1.5,
        'J1 chain within 5 of flat18 at 100 and 400': L['chain - flat18, wide@100'][0] >= -5 and L['chain - flat18, wide@400'][0] >= -5,
        'J1 chain not below either flat at 2000': L['chain - flat21, wide@2000'][0] >= 0 and L['chain - flat18, wide@2000'][0] >= 0,
    }
    (out / 'result.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1), flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
