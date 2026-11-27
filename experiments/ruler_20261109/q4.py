"""Queue Q4: E3's full-population MONET check with F1's named lookup (d50).

All 69,722,800 universality MONET clean references, frozen-PCA DINO 768-d. The first 19M are read from Q3's
float16 copy (checked against the frozen PCA when it was written); the rest through the byte-verified frozen PCA by
reader processes. Nothing else is staged: each 1M chunk is used on the GPU and the CPU and dropped.

Per chunk:
  - exact top-15 among E3's 262K centroids (GPU, float32) and micro_source10 placement at net3 positions (CPU pool);
  - UC_W2048_D3 positions (the network-alone map, GPU);
  - for the 4,096 R1 dev queries: running exact top 32 (truth, mass-15 tie rule), running exact top 0.1% similarity
    threshold (69,723rd), and similarity histograms (65,536 bins on [-1, 1]) for the 1% and 10% thresholds; the mean
    similarity to 2,000 fixed random references.
Then the R1 measures at 69.7M for: the network, the layer with exact references and d50 queries (F2's query
placement), and the layer with exact queries (E3's exact query placement). Outputs in f/q4/.
"""
import json, os, sys, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); OUT = ROOT / 'f' / 'q4'
NTOT = 69722800; HEAD = 19000000; CH = 1 << 20; NBINS = 65536
Q3 = ROOT / 'f/q3/monet-ref19m.f16.npy'

_SRC = {}


def _reader_init():
    from threadpoolctl import threadpool_limits
    from experiments.universality_capacity_20261028 import sources
    _SRC['role'] = sources.Source('monet').role('reference_clean'); _SRC['lim'] = threadpool_limits(limits=4)


def _read(ab):
    a, b = ab
    if b <= HEAD:
        x = np.load(Q3, mmap_mode='r'); return a, np.asarray(x[a:b])
    return a, _SRC['role'][np.arange(a, b)].astype(np.float16)


_P = {}


def _place(args):
    from threadpoolctl import threadpool_limits
    from experiments.ruler_20261109 import e1 as E1
    I, x = args
    with threadpool_limits(limits=1):
        return E1.place_global(I, lambda s: x[s], _P['W'], _P['D'], _P['tree'])


def stream():
    import torch
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import e3 as E3, f4 as F4
    from basemap.coarse.models import forward_global
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'stream.json').exists():
        print('done'); return
    V, _ = E3.live(262144); V = V.astype(np.float32); W = np.load(ROOT / 'e/e3-net3-k262144-exact/centroid-world.npy')
    _P.update(W=W, D=V, tree=cKDTree(np.unique(W, axis=0)))
    Q = E3.queries(); nq = len(Q); ntop = int(NTOT * 0.001) ; rnd = np.sort(np.random.default_rng(0).choice(NTOT, 2000, replace=False))
    net, item = E3.network('UC_W2048_D3')
    ref_net = np.lib.format.open_memmap(OUT / 'reference-network.npy', mode='w+', dtype=np.float32, shape=(NTOT, 3))
    ref_lay = np.lib.format.open_memmap(OUT / 'reference-layer.npy', mode='w+', dtype=np.float32, shape=(NTOT, 3))
    tasks = [(a, min(a + CH, NTOT)) for a in range(0, NTOT, CH)]
    placer = get_context('fork').Pool(10)
    readers = get_context('spawn').Pool(5, initializer=_reader_init)
    g = F4.lease('q4'); t0 = time.monotonic(); rec = dict(chunks=len(tasks))
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        from basemap.coarse.models import global_checkpoint
        Vt = torch.from_numpy(V).cuda(); Qt = torch.from_numpy(Q).cuda(); net, _ = global_checkpoint(item['model']['path'], 'cuda')
        top_v = torch.full((nq, 32), -9.0, device='cuda'); top_i = torch.zeros((nq, 32), dtype=torch.int64, device='cuda')
        thr_v = torch.full((nq, ntop), -9.0, device='cuda')
        hist = torch.zeros((nq, NBINS), dtype=torch.int64, device='cuda'); rsum = torch.zeros(nq, dtype=torch.float64, device='cuda')
        pending = None; gpu_s = 0.
        inflight = [readers.apply_async(_read, (t,)) for t in tasks[:6]]; nxt = 6
        while inflight:
            a, xh = inflight.pop(0).get()
            if nxt < len(tasks):
                inflight.append(readers.apply_async(_read, (tasks[nxt],))); nxt += 1
            b = a + len(xh); tg = time.monotonic()
            x = torch.from_numpy(xh.astype(np.float32)).cuda(); x /= x.norm(dim=1, keepdim=True)
            I = torch.cat([torch.topk(x[c:c + 4096] @ Vt.T, 15, dim=1).indices for c in range(0, len(x), 4096)]).int().cpu().numpy()
            sel = (rnd >= a) & (rnd < b); rcols = torch.from_numpy(rnd[sel] - a).cuda() if sel.any() else None
            for q0 in range(0, nq, 256):  # 256 x 1M scores = 1 GB; bins and ones 2 GB each
                q1 = q0 + 256; s = Qt[q0:q1] @ x.T
                v, i = torch.topk(torch.cat([top_v[q0:q1], s], 1), 32, dim=1)
                old = torch.gather(top_i[q0:q1], 1, i.clamp(max=31)); top_i[q0:q1] = torch.where(i < 32, old, a + (i - 32)); top_v[q0:q1] = v
                thr_v[q0:q1] = torch.topk(torch.cat([thr_v[q0:q1], s], 1), ntop, dim=1).values
                bins = ((s.clamp(-1, 1 - 1e-7) + 1) * (NBINS / 2)).long(); hist[q0:q1].scatter_add_(1, bins, torch.ones_like(bins)); del bins
                if rcols is not None:
                    rsum[q0:q1] += s[:, rcols].double().sum(1)
                del s
            xc = x.cpu().numpy(); gpu_s += time.monotonic() - tg
            ref_net[a:b] = net_forward(net, xc, item)
            if pending is not None:  # finish the previous chunk's placement while this one was on the GPU
                pa, pb, res = pending; ref_lay[pa:pb] = np.concatenate(res.get()).astype(np.float32)
            blocks = [(I[c:c + 65536], xc[c:c + 65536]) for c in range(0, len(xc), 65536)]
            pending = (a, b, placer.map_async(_place, blocks))
            if (a // CH) % 4 == 0:
                print('q4 streamed', b, NTOT, round(time.monotonic() - t0), 's', flush=True)
        pa, pb, res = pending; ref_lay[pa:pb] = np.concatenate(res.get()).astype(np.float32)
        np.savez(OUT / 'truth-stream.npz', top_v=top_v.cpu().numpy(), top_i=top_i.cpu().numpy(), thr01=thr_v[:, -1].cpu().numpy(),
                 hist=hist.cpu().numpy(), rand=(rsum / len(rnd)).cpu().numpy(), random_rows=rnd)
        rec.update(gpu_busy_seconds=gpu_s, wall_seconds=time.monotonic() - t0)
    finally:
        g.release(); readers.terminate(); placer.terminate()
    ref_net.flush(); ref_lay.flush()
    assert np.isfinite(np.load(OUT / 'reference-layer.npy', mmap_mode='r')[::1000]).all()
    (OUT / 'stream.json').write_text(json.dumps(rec, indent=1)); print('stream', rec, flush=True)


def net_forward(net, x, item):
    from basemap.coarse.models import forward_global
    return np.concatenate([forward_global(net, x[c:c + 131072], input_policy=item['input_policy']) for c in range(0, len(x), 131072)])


def context():
    """R1-shaped context and truth at 69.7M from the stream."""
    from basemap.ruler import score as S
    z = np.load(OUT / 'truth-stream.npz'); ids = np.load('/data2/latent-basemap-research/universality-capacity-20261028/data/monet/roles/reference_clean.ids.npy', mmap_mode='r')
    ids = np.asarray(ids).astype(np.int64); hist = z['hist']; nq = len(hist); cum = np.cumsum(hist[:, ::-1], 1)  # counts at or above each bin, from the top
    thr = np.empty((nq, 3), np.float32); thr[:, 0] = z['thr01']
    for j, f in ((1, .01), (2, .1)):
        k = int(NTOT * f); b = np.argmax(cum >= k, axis=1); thr[:, j] = 1 - (b + 1) * (2 / NBINS)  # lower edge of the bin holding the k-th
    tru = dict(offsets=[0], ids=[], weights=[]); cut = np.empty(nq, np.float32)
    for i in range(nq):
        ti, tw, c = S.mass_truth_from_sims(z['top_v'][i], ids[z['top_i'][i]]); tru['ids'].append(ti); tru['weights'].append(tw); tru['offsets'].append(tru['offsets'][-1] + len(ti)); cut[i] = c
    np.savez_compressed(OUT / 'context.npz', top_sim=z['top_v'], top_idx=z['top_i'], thr=thr, rand=z['rand'], truth_offsets=np.array(tru['offsets'], np.int64),
                        truth_ids=np.concatenate(tru['ids']), truth_weights=np.concatenate(tru['weights']), cutoff=cut, random_rows=z['random_rows'],
                        note=np.array('thr[:,0] exact (top 0.1% = 69,722nd); thr[:,1:] from 65,536-bin histograms, lower bin edge'))


class Rows:
    """Unit reference vectors by role position (for the map's 15 nearest)."""
    def __init__(self):
        from experiments.universality_capacity_20261028 import sources
        self.role = sources.Source('monet').role('reference_clean'); self.head = np.load(Q3, mmap_mode='r')
    def __getitem__(self, idx):
        idx = np.asarray(idx); out = np.empty((len(idx), 768), np.float32); h = idx < HEAD
        if h.any():
            v = np.asarray(self.head[np.sort(idx[h])], np.float32); o = np.argsort(np.argsort(idx[h])); out[h] = v[o]
        if (~h).any():
            out[~h] = self.role[idx[~h]]
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def score(m):
    from basemap.ruler import score as S
    from experiments.ruler_20261109 import e3 as E3, r1
    target = OUT / 'per-query' / f'{m}.npz'
    if target.exists():
        return
    ctx = dict(np.load(OUT / 'context.npz')); Qv, qi, _, _ = r1.queries('monet')
    ids = np.asarray(np.load(r1.UC / 'monet/roles/reference_clean.ids.npy', mmap_mode='r')).astype(np.int64)
    truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(len(qi), NTOT, np.int64), cutoff=ctx['cutoff'],
                 meta=dict(metric='cosine', tie_policy='cpu-fp32 exact equality, fractional boundary mass', k=15))
    if m == 'network':
        qm = np.load('/data2/latent-basemap-research/coarse-20261109/coordinates/monet/UC_W2048_D3/query.npy')[:4096]; rm = np.load(OUT / 'reference-network.npy', mmap_mode='r')
    else:
        qm = np.load(ROOT / ('f/f2-d50/query.npy' if m == 'layer-d50' else 'e/e3-net3-k262144-exact/query.npy')); rm = np.load(OUT / 'reference-layer.npy', mmap_mode='r')
    t = time.monotonic(); res, I = S.score_map(np.asarray(qm, np.float64), np.asarray(rm, np.float64), ids, qi, truth, ctx, Qv, Rows())
    res['top15'] = I[:, :15].astype(np.int32); target.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(target, **res)
    print('scored', m, {k: float(np.nanmean(res[k])) for k in ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')}, round(time.monotonic() - t), 's', flush=True)



def clip():
    """R1's CLIP second opinion at 69.7M for the three Q4 maps (paired against the network)."""
    import csv, importlib.util
    from experiments.ruler_20261109 import r1
    spec = importlib.util.spec_from_file_location('mc', '/home/enjalot/code/latent-basemap/experiments/ruler_20261109/monet_clip.py')
    src = open(spec.origin).read().replace('\nmain()\n', '\n'); ns = {'__name__': 'mc'}; sys.argv = sys.argv[:1]; exec(compile(src, spec.origin, 'exec'), ns)
    ctx = np.load(OUT / 'context.npz'); rrows = np.load(r1.UC / 'monet/roles/reference_clean.rows.u32.npy', mmap_mode='r'); qrows = r1.queries('monet')[2]
    tops = {m: np.load(OUT / 'per-query' / f'{m}.npz')['top15'] for m in ('network', 'layer-d50', 'layer-exact')}
    need = np.unique(np.concatenate([ctx['top_idx'][:, :15].ravel(), ctx['random_rows']] + [t.ravel() for t in tops.values()]))
    Cr = ns['read'](np.asarray(rrows[need]).astype(np.int64)); Cq = ns['read'](qrows); pos = {int(p): i for i, p in enumerate(need)}
    look = lambda idx: Cr[np.vectorize(pos.get)(idx)]
    rand = (Cq @ look(ctx['random_rows']).T).mean(1); mc = lambda top: np.einsum('qd,qkd->qk', Cq, look(top)).mean(1)
    truth = mc(ctx['top_idx'][:, :15]); b = mc(tops['network']); rows = []
    for m, t in tops.items():
        v = mc(t); ix = np.random.Generator(np.random.PCG64(20261111)).integers(0, len(v), size=(2000, len(v))); g = (v - b)[ix].mean(1) / (truth - rand)[ix].mean(1)
        rows.append(dict(map=m, references=NTOT, clip_retention=float((v - rand).mean() / (truth - rand).mean()), gain_vs_network=float((v - b).mean() / (truth - rand).mean()),
                         gain_lo=float(np.quantile(g, .025)), gain_hi=float(np.quantile(g, .975)))); print(rows[-1], flush=True)
    with open(OUT / 'clip.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
