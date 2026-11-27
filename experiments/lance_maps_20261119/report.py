"""Score tables with paired intervals against the reference (any env with numpy).

  table <space> <map,map,...>    markdown rows: wider score at 15 / 100 / 400 / 2,000 / 10,000, share 0.1% / 1%, B15, and the
                                 paired difference to `ref` (mean and 95% bootstrap half-width over the 4,096 queries)
  seeds <space> <prefix> <suffix,..>  mean and spread over seed maps
"""
import json, sys
from pathlib import Path

import numpy as np

OUT = Path('/data2/latent-basemap-research/lance-maps-20261119')
KS = (15, 100, 400, 2000, 10000)
COLS = [f'w{k}' for k in KS] + ['R01', 'R1', 'B15']


def per_query(s, m):
    z = np.load(OUT / 'maps' / s / m / 'score.npz'); v = {f'w{k}': 100 * z['wide'][:, i] for i, k in enumerate(KS)}
    v.update(R01=100 * z['r01'], R1=100 * z['r1'], B15=100 * z['b15']); return v


def boot(x, seed=20261117, n=2000):
    rng = np.random.default_rng(seed); m = x[rng.integers(0, len(x), (n, len(x)))].mean(1); lo, hi = np.quantile(m, [.025, .975]); return float(x.mean()), float((hi - lo) / 2)


def summary(s, m, ref='ref'):
    v = per_query(s, m); r = per_query(s, ref) if m != ref else None
    out = {c: float(v[c].mean()) for c in COLS}
    if r is not None:
        out['diff'] = {c: boot(v[c] - r[c]) for c in COLS}
    return out


def table(s, maps, ref='ref'):
    rows = ['| map | ' + ' | '.join(['15', '100', '400', '2,000', '10,000', 'share 0.1%', 'share 1%', 'B15']) + ' |', '| --- |' + ' ---: |' * 8]
    res = {}
    for m in maps.split(','):
        sm = summary(s, m, ref); res[m] = sm
        rows.append(f'| {m} | ' + ' | '.join(f'{sm[c]:.1f}' for c in COLS) + ' |')
        if 'diff' in sm:
            rows.append('| &nbsp; − ref | ' + ' | '.join(f'{sm["diff"][c][0]:+.1f} ± {sm["diff"][c][1]:.1f}' for c in COLS) + ' |')
    print('\n'.join(rows)); return res


def seeds(s, prefix, suffixes, ref='ref'):
    ms = [prefix.replace('{}', x) for x in suffixes.split(',')]; S = [summary(s, m, ref) for m in ms]
    mean = {c: float(np.mean([x[c] for x in S])) for c in COLS}; spread = {c: float(np.ptp([x[c] for x in S])) for c in COLS}
    print(json.dumps(dict(maps=ms, mean=mean, spread=spread), indent=1)); return mean, spread


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
