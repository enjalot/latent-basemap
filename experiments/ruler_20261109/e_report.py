"""Part E tables from saved L0 per-query scores: retention (bootstrap interval) and paired gain against a base map."""
import json, sys
from pathlib import Path

import numpy as np

from basemap.ruler import score as S
from experiments.ruler_20261109 import l0_score as L0S

P = L0S.L0 / 'per-query'
OUT = Path('/data2/latent-basemap-research/ruler-20261109/e')
METRICS = ('vote_topic', 'vote_field', 'in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%', 'sim_retention')


def row(m, N, base=None):
    p = P / m / f'{N}.npz'
    if not p.exists():
        return None
    z = np.load(p); e = L0S.embedding(N); out = dict(map=m, references=N)
    b = np.load(P / base / f'{N}.npz') if base and (P / base / f'{N}.npz').exists() else None
    for k in METRICS:
        if k not in z.files:
            continue
        v = z[k].astype(float)
        if k in e:
            _, _, ret, lo, hi, _ = S.bootstrap_ratio(v, e[k].astype(float)); out[k] = [ret * 100, lo * 100, hi * 100]
            if b is not None:
                out[k + '_gain'] = [x * 100 for x in L0S.paired_gain(v, b[k].astype(float), e[k].astype(float))]
        else:
            out[k] = [float(np.nanmean(v)) * 100]
            if b is not None:
                d = v - b[k].astype(float); d = d[~np.isnan(d)]
                ix = np.random.Generator(np.random.PCG64(20261111)).integers(0, len(d), size=(2000, len(d)))
                out[k + '_gain'] = [float(d.mean()) * 100, *(float(x) * 100 for x in np.quantile(d[ix].mean(1), [.025, .975]))]
    return out


def fmt(r, keys=('vote_topic', 'in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R1%')):
    s = []
    for k in keys:
        if k in r:
            v = r[k]; s.append(f'{v[0]:.1f}' + (f' [{v[1]:.1f}, {v[2]:.1f}]' if k == 'vote_topic' and len(v) == 3 else ''))
            if k + '_gain' in r and k in ('vote_topic', 'R1%', 'in_top_0.1%'):
                g = r[k + '_gain']; s[-1] += f' ({g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}])'
        else:
            s.append('')
    return ' | '.join(s)


def table(maps, tiers=(1000000, 2000000, 4000000, 8000000), base=None, tag='e-table'):
    rows = []
    for m in maps:
        for N in tiers:
            r = row(m, N, base)
            if r:
                rows.append(r); print(f'| {m} | {N // 1000000}M | {fmt(r)} |')
    (OUT / f'{tag}.json').write_text(json.dumps(rows, indent=1))
    return rows


if __name__ == '__main__':
    base = None; args = sys.argv[2:]
    if args and args[0].startswith('base='):
        base = args[0][5:]; args = args[1:]
    tiers = tuple(int(t) for t in sys.argv[1].split(','))
    table(args, tiers, base, tag=f'e-table-{len(args)}-{tiers[-1]}')
