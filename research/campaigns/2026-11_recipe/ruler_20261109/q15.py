"""Queue Q15: T2's N2 on MONET (the first 2M of H2's 6M training rows, same recipe) beside H2's 6M network (N6) and
UC_W2048_D3, each alone and under E3's 262K layer, at 4M on R1's MONET instrument (T3's monet cell: exact references,
d50 queries, micro_source10 at the network's centroid positions).

  graph / fit     T2's, via h2 (GPU)
  cell <net>      net in n2 | n6 | uc: network coordinates for the queries and the 4M references, centroid positions,
                  placement (CPU)
  score <net>     network alone and the layer, T3's scorer
  report          paired differences against the three-seed rule's single-seed caveat
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); OUT = ROOT / 'h' / 'q15'
FITS = ROOT / 'h' / 'h2' / 'monet' / 'fits'
NETS = dict(n2=FITS / 'monet-n2000000-w2048-d3-s42', n6=FITS / 'monet-n6000000-w2048-d3-s42')
N = 4000000


def graph():
    from experiments.ruler_20261109 import h2
    h2.graph(2000000)


def fit():
    from experiments.ruler_20261109 import h2
    h2.fit(2000000)


def project(net, X):
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    if net == 'uc':
        from experiments.ruler_20261109 import e3 as E3
        return E3.project('UC_W2048_D3', X)
    torch.set_num_threads(int(os.environ.get('RULER_THREADS', '8'))); m = global_checkpoint(next(NETS[net].glob('model-u*.pt')), 'cpu')[0]
    return np.concatenate([forward_global(m, np.asarray(X[a:a + 65536], np.float32)) for a in range(0, len(X), 65536)])


def cell(net):
    from experiments.ruler_20261109 import t3, f1 as F1
    out = OUT / net / 'monet'; out.mkdir(parents=True, exist_ok=True)
    if (out / 'cell.json').exists():
        print('done'); return
    s = t3.space('monet'); t = time.monotonic(); d = out / 'network'; d.mkdir(exist_ok=True); lay = out / 'layer'; lay.mkdir(exist_ok=True)
    if net == 'uc':
        nq, nr = s['net']; np.save(d / 'query.npy', np.asarray(nq[:4096], np.float32)); np.save(d / 'reference.npy', np.asarray(nr[:N], np.float32))
    else:
        np.save(d / 'query.npy', project(net, s['Q']).astype(np.float32))
        R = np.lib.format.open_memmap(d / 'reference.npy', mode='w+', dtype=np.float32, shape=(N, 3))
        for a in range(0, N, 262144):
            R[a:a + 262144] = project(net, s['R'](np.arange(a, min(a + 262144, N))))
        R.flush(); del R
    W = project(net, s['V']).astype(np.float64); np.save(out / 'world.npy', W); Vx = F1.f16(s['V']); Iq = t3.rerank(s['S50'], s['Q'], Vx)
    np.save(lay / 'reference.npy', t3.place_all(s['I15'], s['R'], W, s['V'], {}).astype(np.float32)); np.save(lay / 'query.npy', t3.place_all(Iq, lambda x: s['Q'][x], W, Vx, {}).astype(np.float32))
    (out / 'cell.json').write_text(json.dumps(dict(net=net, seconds=time.monotonic() - t), indent=1))


def score(net):
    from experiments.ruler_20261109 import t3
    t3.OUT = OUT / net
    for v in ('network', 'layer'):
        t3.score('monet', v)


def report():
    rng = np.random.default_rng(20261115); K = ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%'); rep = {}
    z = {(n, v): np.load(OUT / n / 'monet' / 'per-query' / f'{v}.npz') for n in ('n2', 'n6', 'uc') for v in ('network', 'layer') if (OUT / n / 'monet' / 'per-query' / f'{v}.npz').exists()}
    for (n, v), r in z.items():
        rep[f'{n}|{v}'] = {k: 100 * float(np.nanmean(r[k])) for k in K}
        o = OUT / n / 'monet' / 'per-query' / f'{v}.occupancy.json'
        if o.exists():
            rep[f'{n}|{v}']['occupancy'] = json.loads(o.read_text())
    for a, b in (('n6', 'n2'), ('n6', 'uc'), ('n2', 'uc')):
        for v in ('network', 'layer'):
            if (a, v) in z and (b, v) in z:
                out = {}
                for k in K:
                    dd = 100 * (z[a, v][k] - z[b, v][k]); dd = dd[~np.isnan(dd)]; ix = rng.integers(0, len(dd), size=(2000, len(dd)))
                    out[k] = [float(dd.mean()), *map(float, np.quantile(dd[ix].mean(1), [.025, .975]))]
                rep[f'{a}-{b}|{v}'] = out
    (OUT / 'report.json').write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
