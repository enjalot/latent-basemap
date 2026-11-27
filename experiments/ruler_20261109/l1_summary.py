"""Part L, L1 summary (CPU, reads saved files only): every top's wider score, B15 and shares at 0.1% / 1% on both spaces
(paired against the working chain, net-rows, with 95% intervals over queries), the yardstick table, per-level error with
three-seed means, and the pass line. Writes l/l1/summary.json and prints markdown tables.

  python -m experiments.ruler_20261109.l1_summary
"""
import json
from pathlib import Path

import numpy as np

L1 = Path('/data2/latent-basemap-research/ruler-20261109/l/l1')
KS = (15, 100, 400, 2000, 10000)
ARMS = ['flat', 'network', 'net-rows', 'umap-fresh-s0', 'umap-net-s0', 'disp', 'umap-w50-s0', 'umap-w200-s0', 'net-c650', 'net-c100', 'umap-netc-s0']
FINE = {'minilm': 21, 'monet': 20}
# J1 (Part J) full-size references, same queries and truth: flat fine file and the network alone
REF = {'minilm': dict(flat_r1=78.9, net_10000=35.9, flat_name='flat 21'), 'monet': dict(flat_r1=92.0, net_10000=71.2, flat_name='flat 20')}


def ci(d):
    d = d[np.isfinite(d)]; return float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))


def scores(s):
    out = {}; base = None
    for a in ARMS:
        p = L1 / s / 'scores' / f'{a}.npz'
        if not p.exists():
            out[a] = None; continue
        z = np.load(p); m = z['outside']; w = 100 * z['wide'][m]; r = dict(wide=[float(x) for x in w.mean(0)], b15=float(100 * z['b15'][m].mean()),
                                                                           r01=float(100 * z['r01'][m].mean()), r1=float(100 * z['r1'][m].mean()), queries=int(m.sum()))
        assert np.isfinite(w).all() and w.shape[1] == len(KS)
        cur = np.c_[w, 100 * z['r01'][m], 100 * z['r1'][m], 100 * z['b15'][m]]
        if a == 'net-rows':
            base = cur
        elif base is not None:
            r['vs_working'] = {n: ci(cur[:, i] - base[:, i]) for i, n in enumerate([*map(str, KS), 'r01', 'r1', 'b15'])}
        out[a] = r
    return out


def passline(s, sc):
    """L1's pass: within 1 point of the working chain at 15..2,000; recovers >= half the chain's R1% loss against the flat
    fine file; not below the network alone at 10,000. Seed-0 full maps (three seeds exist only for per-level error)."""
    w = sc['net-rows']; ref = dict(REF[s]); src = 'J1 (ruler R1%, not the same measure)'
    if sc.get('flat') and sc.get('network'):  # the same strict shares, scored by l1.score on J1's layers
        ref.update(flat_r1=sc['flat']['r1'], net_10000=sc['network']['wide'][4]); src = 'l1.score on J1 flat / network layers'
    need_r1 = w['r1'] + (ref['flat_r1'] - w['r1']) / 2; res = {}
    for a, r in sc.items():
        if a in ('net-rows', 'flat', 'network') or r is None:
            continue
        near = all(r['wide'][i] >= w['wide'][i] - 1 for i in range(4)); rec1 = r['r1'] >= need_r1; far = r['wide'][4] >= ref['net_10000']
        res[a] = dict(within_1_to_2000=near, r1_half_recovered=rec1, not_below_network_10000=far, passes=near and rec1 and far,
                      worst_gap_to_2000=round(min(r['wide'][i] - w['wide'][i] for i in range(4)), 2))
    return dict(reference_source=src, flat_r1=round(ref['flat_r1'], 2), working_r1=round(w['r1'], 2), r1_needed=round(need_r1, 2), net_10000=round(ref['net_10000'], 2), arms=res)


def levels(s):
    out = {}
    for d in sorted((L1 / s / 'maps').iterdir()):
        p = d / 'levels.json'
        if p.exists() and 'top=' in d.name:
            out[d.name.split('top=')[1]] = json.loads(p.read_text())
    fam = {}
    for a, r in out.items():
        f = a.rsplit('-s', 1)[0] if a.rsplit('-s', 1)[-1].isdigit() else a; fam.setdefault(f, []).append(r)
    mean = {}
    for f, rs in fam.items():
        mean[f] = {b: {k: (float(np.mean([r[b][k] for r in rs])), float(np.std([r[b][k] for r in rs]))) for k in rs[0][b] if k != 'centroids'} for b in ('15', '18')}
        mean[f]['seeds'] = len(rs)
    return out, mean


def yard():
    out = {}
    for d in sorted((L1 / 'yard').iterdir()):
        p = d / 'yard.json'; out[d.name] = json.loads(p.read_text()) if p.exists() else None
    return out


def main():
    res = {}
    for s in ('minilm', 'monet'):
        sc = scores(s); lv, lm = levels(s); res[s] = dict(scores=sc, levels=lv, levels_mean=lm)
        if sc.get('net-rows'):
            res[s]['pass'] = passline(s, sc)
    res['yard'] = yard()
    (L1 / 'summary.json').write_text(json.dumps(res, indent=1))
    for s in ('minilm', 'monet'):
        print(f'\n### {s}\n\n| top | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 | pass |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |')
        for a, r in res[s]['scores'].items():
            if r is None:
                print(f'| {a} | not scored |'); continue
            p = res[s].get('pass', {}).get('arms', {}).get(a); tag = '' if p is None else ('pass' if p['passes'] else 'fail: ' + ', '.join(k for k in ('within_1_to_2000', 'r1_half_recovered', 'not_below_network_10000') if not p[k]))
            print(f"| {a} | " + ' | '.join(f'{x:.1f}' for x in r['wide']) + f" | {r['r01']:.1f} | {r['r1']:.1f} | {r['b15']:.1f} | {tag} |")
        if res[s].get('pass'):
            print('\npass line:', {k: v for k, v in res[s]['pass'].items() if k != 'arms'})
        print('\nper-level error (share of k nearest on the map inside the true top 0.1% / 1% of that level), mean (sd) over seeds')
        for f, m in res[s]['levels_mean'].items():
            print(f, m['seeds'], {b: {k: f'{v[0]:.1f}({v[1]:.1f})' for k, v in m[b].items() if k in ('top01_k15', 'top01_k100', 'top1_k400', 'top1_k2000')} for b in ('15', '18')})
    print('\n### yardstick')
    for n, y in res['yard'].items():
        if not y:
            print(n, 'not run'); continue
        for m, v in y['maps'].items():
            print(n, m, 'scaled', v['scaled'], 'plain', v['plain'], 'r01', v['r01'], 'r1', v['r1'], 'b15', v['b15'])


if __name__ == '__main__':
    main()
