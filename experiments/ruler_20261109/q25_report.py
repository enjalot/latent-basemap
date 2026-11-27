"""Q25 tables: per-query scores (l1.score npz) paired against the comparators, outside group on MiniLM (L1's rule)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); KS = (15, 100, 400, 2000, 10000)
COL = [f'w{k}' for k in KS] + ['R01', 'R1', 'B15']


def load(p):
    z = np.load(p); o = z['outside'].astype(bool); v = {f'w{k}': 100 * z['wide'][:, i] for i, k in enumerate(KS)}; v.update(R01=100 * z['r01'], R1=100 * z['r1'], B15=100 * z['b15']); return v, o


def boot(x, n=2000):
    rng = np.random.default_rng(20261117); m = x[rng.integers(0, len(x), (n, len(x)))].mean(1); lo, hi = np.quantile(m, [.025, .975]); return float(x.mean()), float((hi - lo) / 2)


def table(s, arms):
    rows = []; out = {}
    ref = {a: load(ROOT / 'l' / 'l1' / s / 'scores' / f'{a}.npz') for a in ('net-rows', 'flat', 'network')}
    for name, p in [('working chain', ref['net-rows']), ('flat finest under the row network', ref['flat']), ('network alone', ref['network'])] + [(a, load(ROOT / 'q25' / s / 'scores' / f'{a}.npz')) for a in arms.split(',')]:
        v, o = p; out[name] = {c: float(v[c][o].mean()) for c in COL}
        rows.append(f'| {name} | ' + ' | '.join(f'{out[name][c]:.1f}' for c in COL) + ' |')
        if name not in ('working chain', 'flat finest under the row network', 'network alone'):
            for rn in ('net-rows', 'flat', 'network'):
                r, _ = ref[rn]; d = {c: boot(v[c][o] - r[c][o]) for c in COL}; out[f'{name} - {rn}'] = d
                rows.append(f'| &nbsp; − {rn} | ' + ' | '.join(f'{d[c][0]:+.1f} ± {d[c][1]:.1f}' for c in COL) + ' |')
    print('\n'.join(rows)); (ROOT / 'q25' / s / 'table.json').write_text(json.dumps(out, indent=1))


OA = {'chain c20-18-15 (N6 top)': 'openalex-chain', 'flat 2^20 under the row network (Q19)': 'openalex-q19', 'network alone (Q19)': 'openalex-q19:network',
      'Q25: flat 2^20 under the 2^20-centroid network': 'openalex'}
OCOL = [f'w{k}' for k in KS] + ['R0.1%', 'R1%', 'B15'] + [f'agree_{lv}_{k}' for lv in ('field', 'subfield', 'topic') for k in (15, 250, 2000)]


def oa_load(d):
    d, m = (d.split(':') + ['d50'])[:2]; D = ROOT / 'q25' / d
    z = np.load((ROOT / 'i' / 'q19' if d == 'openalex-q19' else D) / 'per-query' / m / 'full.npz')   # Q19's own per-query scores
    w = np.load(D / f'wide-{m}.npz'); v = {f'w{k}': 100 * w[f'top01_k{k}'] for k in KS}; v.update({c: 100 * z[c] for c in OCOL[5:]}); return v


def _pboot(a, b):   # topic agreement is NaN on the 15 queries without labels
    x = a - b; return boot(x[np.isfinite(x)])


def oa():
    """OpenAlex 18.27M: wider score (top 0.1% share at k), shares R0.1% / R1%, B15, topic agreement at 15 / 250 / 2,000 per
    level; Q25 paired against the chain, the flat file and the network (4,096 dev queries, 2,000 resamples)."""
    V = {n: oa_load(d) for n, d in OA.items()}; out = {}; q = V['Q25: flat 2^20 under the 2^20-centroid network']
    hdr = ['15', '100', '400', '2,000', '10,000', 'share 0.1%', 'share 1%', 'B15'] + [f'{lv[:3]} {k}' for lv in ('field', 'subfield', 'topic') for k in (15, 250, 2000)]
    rows = ['| Map | ' + ' | '.join(hdr) + ' |', '| --- |' + ' ---: |' * len(hdr)]
    for n, v in V.items():
        out[n] = {c: float(np.nanmean(v[c])) for c in OCOL}; rows.append(f'| {n} | ' + ' | '.join(f'{out[n][c]:.1f}' for c in OCOL) + ' |')
    for n in list(OA)[:3]:
        d = {c: _pboot(q[c], V[n][c]) for c in OCOL}; out[f'Q25 - {n}'] = d
        rows.append(f'| &nbsp; Q25 − {n.split(" (")[0]} | ' + ' | '.join(f'{d[c][0]:+.1f} ± {d[c][1]:.1f}' for c in OCOL) + ' |')
    d = {c: _pboot(V['chain c20-18-15 (N6 top)'][c], V['flat 2^20 under the row network (Q19)'][c]) for c in OCOL}; out['chain - flat'] = d
    rows.append('| &nbsp; chain − flat (Q19) | ' + ' | '.join(f'{d[c][0]:+.1f} ± {d[c][1]:.1f}' for c in OCOL) + ' |')
    print('\n'.join(rows)); (ROOT / 'q25' / 'openalex' / 'table.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
