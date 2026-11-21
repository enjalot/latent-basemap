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


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
