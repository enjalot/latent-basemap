"""R3 report: seed spread per score/dataset/dimension and headline contrasts from series parts 5-8 against it."""
import csv, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path('/data2/latent-basemap-research/ruler-20261109')
R3 = R / 'r3'
TIERS = (2000000, 4000000)
SHARE = {'B15', 'B250', 'B2000', 'R0.01%', 'R0.1%', 'R1%', 'R10%'}  # recovery, reported in points


def seed_means():
    """(ds, dim, N, metric) -> {seed: mean per-query value}, in percent; plus embedding means."""
    out = defaultdict(dict)
    emb = {}
    for path in sorted((R3 / 'per-query').glob('*/d*-s*/*.npz')):
        ds, cell, N = path.parts[-3], path.parts[-2], int(path.stem)
        dim, seed = (int(v[1:]) for v in cell.split('-'))
        z = np.load(path)
        for m in z.files:
            if m == 'top2000' or not np.isfinite(z[m]).any():
                continue
            out[ds, dim, N, m][seed] = float(np.nanmean(z[m].astype(float))) * 100
        if (ds, N) not in emb:
            e = np.load(R / 'r1/per-query' / ds / '_embedding' / f'{N}.npz')
            emb[ds, N] = {k: float(np.nanmean(e[k].astype(float))) * 100 for k in e.files if np.isfinite(e[k]).any()}
    return out, emb


def spread():
    means, emb = seed_means()
    rows = []
    for (ds, dim, N, m), by in sorted(means.items()):
        if N not in TIERS:
            continue
        s = np.array([by[k] for k in sorted(by)])
        new = np.array([by[k] for k in sorted(by) if not (dim == 2 and k == 42)])
        ret = {}
        if m in emb.get((ds, N), {}):
            r = s / emb[ds, N][m] * 100
            ret = dict(embedding=emb[ds, N][m], retention_mean=r.mean(), retention_sd=r.std(ddof=1) if len(r) > 1 else float('nan'))
        rows.append(dict(dataset=ds, dimension=dim, references=N, metric=m, seeds=','.join(map(str, sorted(by))), n=len(s), mean=s.mean(),
                         sd=s.std(ddof=1) if len(s) > 1 else float('nan'), minimum=s.min(), maximum=s.max(),
                         sd_same_library_seeds=new.std(ddof=1) if len(new) > 1 else float('nan'), **ret))
    fields = ['dataset', 'dimension', 'references', 'metric', 'seeds', 'n', 'mean', 'sd', 'minimum', 'maximum', 'sd_same_library_seeds', 'embedding', 'retention_mean', 'retention_sd']
    with open(R3 / 'r3-spread.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval='')
        w.writeheader(); w.writerows(rows)
    return {(r['dataset'], r['dimension'], r['references'], r['metric']): r for r in rows}


# part, contrast, dataset, dim (2, 3 or 'both'), metric, ref tier for spread, low magnitude, high magnitude, directly_comparable
C = [
    (5, 'width 1024 to 2048, 4M rows', 'openalex', 2, 'B15', 2000000, .75, .75, 1),
    (5, 'width 1024 to 2048, 4M rows', 'monet', 2, 'B15', 2000000, 1.59, 1.59, 1),
    (5, 'width 1024 to 2048, 4M rows, B250', 'openalex', 2, 'B250', 2000000, 3.8, 3.8, 1),
    (5, 'width 1024 to 2048, 4M rows, B250', 'monet', 2, 'B250', 2000000, 3.0, 3.0, 1),
    (5, 'rows 1M to 2M, width 2048', 'openalex', 2, 'B15', 2000000, .49, .49, 1),
    (5, 'rows 1M to 2M, width 2048', 'monet', 2, 'B15', 2000000, .45, .45, 1),
    (5, 'rows 2M to 4M, width 2048', 'openalex', 2, 'B15', 2000000, .13, .13, 1),
    (5, 'rows 2M to 4M, width 2048', 'monet', 2, 'B15', 2000000, .04, .04, 1),
    (5, '3D over 2D, width 1024', 'openalex', 'both', 'B15', 2000000, 2.1, 2.1, 1),
    (5, '3D over 2D, width 2048', 'openalex', 'both', 'B15', 2000000, 2.7, 2.7, 1),
    (5, '3D over 2D, width 1024', 'monet', 'both', 'B15', 2000000, 3.2, 3.2, 1),
    (5, '3D over 2D, width 2048', 'monet', 'both', 'B15', 2000000, 3.5, 3.5, 1),
    (5, '3D over 2D at full population', 'openalex', 'both', 'B15', 4000000, 1.0, 1.0, 1),
    (5, '3D over 2D at full population', 'monet', 'both', 'B15', 4000000, .9, .9, 1),
    (5, 'width within 3D at full population', 'openalex', 3, 'B15', 4000000, .4, .4, 1),
    (5, 'width within 3D at full population', 'monet', 3, 'B15', 4000000, .3, .3, 1),
    (5, '16 windows over global at full population', 'openalex', 2, 'B15', 4000000, .82, .82, 0),
    (5, '16 windows over global at full population', 'monet', 2, 'B15', 4000000, .86, .86, 0),
    (6, 'R4 32D routing, displayed change', 'openalex', 2, 'B15', 2000000, .03, .03, 0),
    (6, 'R4 32D routing, displayed change', 'monet', 2, 'B15', 2000000, .3, .3, 0),
    (6, 'M1 log chart vs tangent chart', 'monet', 3, 'B15', 2000000, .11, .11, 0),
    (6, 'P3 static decoder over field', 'openalex', 2, 'B15', 2000000, .078, .078, 0),
    (6, 'P3 static decoder over field', 'monet', 2, 'B15', 2000000, .078, .078, 0),
    (6, 'P4 full-input residual control', 'monet', 2, 'B15', 2000000, .64, .64, 0),
    (6, 'P1 window-conditioned head', 'openalex', 2, 'B15', 2000000, .12, .12, 0),
    (6, 'P1 window-conditioned head, B250', 'openalex', 2, 'B250', 2000000, 1.63, 1.63, 0),
    (6, 'P1 window-conditioned head, B2000', 'openalex', 2, 'B2000', 2000000, 4.2, 4.2, 0),
    (6, 'P1 local heads below overview', 'openalex', 2, 'B15', 2000000, 2.4, 2.4, 0),
    (6, 'M2 compositional code head', 'openalex', 2, 'B15', 2000000, .06, .06, 0),
    (6, 'M2 facet rule over restricted overview', 'openalex', 2, 'B15', 2000000, .30, .30, 0),
    (6, 'M3 operator over MLP', 'monet', 3, 'B15', 2000000, .97, .97, 0),
    (6, 'M3 operator over MLP, B250', 'monet', 3, 'B250', 2000000, 3.9, 3.9, 0),
    (6, 'M3 operator over attention', 'monet', 3, 'B15', 2000000, .20, .20, 0),
    (6, 'M3 operator over MLP', 'openalex', 3, 'B15', 2000000, .02, .02, 0),
    (6, 'M3 frozen trunk, operator over MLP', 'monet', 3, 'B15', 2000000, 1.0, 1.0, 0),
    (6, 'M3 frozen trunk, operator over MLP', 'openalex', 3, 'B15', 2000000, .37, .37, 0),
    (6, 'decoder width 128, operator over MLP', 'openalex', 3, 'B15', 2000000, .40, .40, 0),
    (6, 'decoder width 128, operator over MLP', 'monet', 3, 'B15', 2000000, .61, .61, 0),
    (6, 'decoder width 765, operator over MLP', 'openalex', 3, 'B15', 2000000, .01, .01, 0),
    (6, 'decoder width 765, operator over MLP', 'monet', 3, 'B15', 2000000, .24, .24, 0),
    (7, 'local 3D fuzzy head over overview', 'openalex', 3, 'B15', 2000000, 1.9, 1.9, 0),
    (7, 'local 3D fuzzy head over overview', 'monet', 3, 'B15', 2000000, 5.2, 5.2, 0),
    (7, 'local 2D ranking head below overview', 'openalex', 2, 'B15', 2000000, .9, .9, 0),
    (7, 'local 2D ranking head below overview', 'monet', 2, 'B15', 2000000, 2.5, 2.5, 0),
    (7, '3D ranking below fuzzy', 'openalex', 3, 'B15', 2000000, 1.6, 1.6, 0),
    (7, '3D ranking below fuzzy', 'monet', 3, 'B15', 2000000, 3.7, 3.7, 0),
    (7, '3D ranking over fuzzy, 1% budget', 'openalex', 3, 'R1%', 2000000, 4.1, 4.1, 0),
    (7, '3D ranking over fuzzy, 1% budget', 'monet', 3, 'R1%', 2000000, 2.4, 2.4, 0),
    (7, 'cross-window continuation loss, 2D', 'openalex', 2, 'B15', 2000000, .38, .38, 0),
    (7, 'cross-window continuation loss, 3D', 'openalex', 3, 'B15', 2000000, 1.11, 1.11, 0),
    (7, 'cross-window continuation loss, 2D', 'monet', 2, 'B15', 2000000, 3.05, 3.05, 0),
    (7, 'cross-window continuation loss, 3D', 'monet', 3, 'B15', 2000000, 4.60, 4.60, 0),
    (7, 'layout support 262K to 2M, 16 windows 2D', 'openalex', 2, 'B15', 2000000, 2.4, 3.3, 0),
    (7, 'layout support 262K to 2M, 64 windows 2D', 'monet', 2, 'B15', 2000000, 2.6, 4.1, 0),
    (7, '64 windows over 16, 2D', 'openalex', 2, 'B15', 2000000, .45, .50, 0),
    (7, '64 windows over 16, 2D', 'monet', 2, 'B15', 2000000, .45, .50, 0),
    (7, 'fine 2D below coarse, B2000', 'openalex', 2, 'B2000', 2000000, 6.8, 9.6, 0),
    (7, 'layout over student told its parent, 4M refs', 'openalex', 2, 'B15', 4000000, 4.76, 4.76, 0),
    (7, 'layout over student told its parent, 4M refs', 'monet', 2, 'B15', 4000000, 8.99, 8.99, 0),
    (7, 'told fine window over told parent, B2000', 'openalex', 2, 'B2000', 2000000, 4, 7, 0),
    (8, 'learned router over lookup, B2000', 'openalex', 2, 'B2000', 2000000, .7, 1.7, 0),
    (8, 'learned router over lookup, 1% budget', 'openalex', 2, 'R1%', 2000000, 3.1, 5.8, 0),
    (8, 'largest student over smallest', 'monet', 2, 'B15', 2000000, 1.44, 1.44, 0),
    (8, 'largest student over smallest, B2000', 'openalex', 2, 'B2000', 2000000, 7.9, 7.9, 0),
    (8, 'largest student over smallest, B2000', 'monet', 2, 'B2000', 2000000, 16.5, 16.5, 0),
    (8, 'density-weighted coordinate loss, B2000', 'openalex', 2, 'B2000', 2000000, 2.9, 5.5, 0),
    (8, 'neighborhood pair term, B2000', 'openalex', 2, 'B2000', 2000000, .13, .24, 0),
    (8, 'sibling continuation loss against its layout', 'openalex', 2, 'B15', 2000000, .8, 1.8, 0),
    (8, '16 over 64 windows, student 1% budget', 'openalex', 2, 'R1%', 2000000, 7.3, 7.3, 0),
    (8, '16 over 64 windows, student 1% budget', 'monet', 2, 'R1%', 2000000, 3.8, 3.8, 0),
]


def contrasts(sp):
    rows = []
    for part, name, ds, dim, m, N, lo, hi, direct in C:
        ds_dims = (2, 3) if dim == 'both' else (dim,)
        found = [sp.get((ds, d, N, m)) for d in ds_dims]
        if any(f is None for f in found):
            rows.append(dict(part=part, contrast=name, dataset=ds, dimension=dim, metric=m, spread_references=N, magnitude_low=lo, magnitude_high=hi, verdict='seed spread not available', comparable='yes' if direct else 'proxy'))
            continue
        sd = max(float(f['sd']) for f in found)
        verdict = 'clears' if lo > 2 * sd else 'partly' if hi > 2 * sd else 'within'
        strict = 'clears' if lo > 2 * math.sqrt(2) * sd else 'partly' if hi > 2 * math.sqrt(2) * sd else 'within'
        sd_same = max(float(f['sd_same_library_seeds']) for f in found)
        same = 'clears' if lo > 2 * sd_same else 'partly' if hi > 2 * sd_same else 'within'
        rows.append(dict(part=part, contrast=name, dataset=ds, dimension=dim, metric=m, spread_references=N, magnitude_low=lo, magnitude_high=hi, seed_sd=sd,
                         two_sd=2 * sd, verdict=verdict, verdict_two_independent_fits=strict, verdict_without_october_controls=same, comparable='yes' if direct else 'proxy'))
    fields = ['part', 'contrast', 'dataset', 'dimension', 'metric', 'spread_references', 'magnitude_low', 'magnitude_high', 'seed_sd', 'two_sd', 'verdict', 'verdict_two_independent_fits', 'verdict_without_october_controls', 'comparable']
    with open(R3 / 'r3-contrasts.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval='')
        w.writeheader(); w.writerows(rows)
    return rows


def pairs():
    rows = json.loads((R3 / 'pairwise.json').read_text())
    keep = defaultdict(list)
    for r in rows:
        keep[r['dataset'], r['dimension'], r['references']].append(r)
    out = {}
    for k, v in sorted(keep.items()):
        out[k] = {m: float(np.mean([x[m] for x in v])) * 100 for m in ('map_overlap@15', 'map_overlap@250', 'map_overlap@2000', 'recovered_a', 'recovered_by_both')} | {'pairs': len(v)}
    return out


if __name__ == '__main__':
    sp = spread()
    c = contrasts(sp)
    for ds in ('openalex', 'monet'):
        for dim in (2, 3):
            for N in TIERS:
                row = [f'{ds} {dim}D {N//1000000}M']
                for m in ('B15', 'B250', 'B2000', 'R1%', 'in_top_1%', 'vote_field', 'vote_subfield', 'vote_topic'):
                    r = sp.get((ds, dim, N, m))
                    if r:
                        row.append(f"{m} {r['mean']:.2f}+-{float(r['sd']):.3f}" + (f" (ret {r['retention_mean']:.1f})" if 'retention_mean' in r else ''))
                print(' | '.join(row))
    from collections import Counter
    print(Counter((r['part'], r['verdict']) for r in c))
    print(Counter(r['verdict_two_independent_fits'] for r in c if 'verdict_two_independent_fits' in r))
    for k, v in pairs().items():
        print(k, {a: round(b, 2) for a, b in v.items()})
