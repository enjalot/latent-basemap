"""L2 curve: each measure against request bytes, from l0-scores.csv (run l0_score report first)."""
import csv, json
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

R = Path('/data2/latent-basemap-research/ruler-20261109'); OUT = R / 'l2/curve'; OUT.mkdir(parents=True, exist_ok=True)
rows = [r for r in csv.DictReader(open(R / 'l0/l0-scores.csv')) if r['references'] == '4000000']
val = {}
for r in rows:
    v = float(r['retention']) if r['metric'].startswith('vote_') else float(r['value'])
    val[(r['map'], r['metric'])] = v
def bytes_(m):
    if m.startswith('L2_'):
        return json.loads((R / 'l2' / m[3:] / 'cell.json').read_text())['request_bytes']['total']
    return {'UC_W2048_D3': 50.4e6, 'TILE_pq32': 200.8e6}[m]
METRICS = [('vote_topic', 'Topic retention (%)'), ('in_top_0.1%', 'Inside true top 0.1% (%)'), ('in_top_1%', 'Inside true top 1% (%)'), ('B15', 'B15 (%)'), ('B2000', 'B2000 (%)'), ('R1%', 'R1% (%)')]
SER = [('uniform', '#2a78d6', 'o'), ('fps', '#eb6834', 's'), ('kmeans', '#1baf7a', '^')]
SIZES = (65536, 262144, 1000000, 2000000)
table = []
for sel, _, _ in SER:
    for k in SIZES:
        m = f'L2_{sel}-{k}'; table.append(dict(map=m, selection=sel, kept=k, request_bytes=bytes_(m), **{mt: val.get((m, mt)) for mt, _ in METRICS}))
for m in ('L2_all-4000000', 'TILE_pq32', 'UC_W2048_D3') + tuple(f'L2_uniform-2000000-j{s}' for s in (42, 1042, 2042)):
    if (m, 'B15') in val:
        table.append(dict(map=m, selection='reference', kept=None, request_bytes=bytes_(m), **{mt: val.get((m, mt)) for mt, _ in METRICS}))
with open(OUT / 'l2-curve.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .6})
fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
for ax, (mt, label) in zip(axes.ravel(), METRICS):
    for sel, c, mk in SER:
        xs = [bytes_(f'L2_{sel}-{k}') / 1e6 for k in SIZES]; ys = [val[(f'L2_{sel}-{k}', mt)] for k in SIZES]
        ax.plot(xs, ys, color=c, lw=2, marker=mk, ms=6, label=f'{sel} kept points')
    js = [val[(f'L2_uniform-2000000-j{s}', mt)] for s in (42, 1042, 2042) if (f'L2_uniform-2000000-j{s}', mt) in val]
    if js:
        ax.plot([bytes_('L2_uniform-2000000') / 1e6] * len(js), js, ls='none', marker='o', ms=8, mfc='none', mec='#2a78d6', label='uniform 2M, 3 layout seeds')
    ax.plot(bytes_('L2_all-4000000') / 1e6, val[('L2_all-4000000', mt)], marker='D', ms=7, color='#555', ls='none', label='all 4M fitted (micro_source10)')
    ax.plot(200.8, val[('TILE_pq32', mt)], marker='*', ms=11, color='#222', ls='none', label='all 4M, eight-start race (L1 pq32)')
    ax.plot(50.4, val[('UC_W2048_D3', mt)], marker='X', ms=8, color='#888', ls='none', label='UC_W2048_D3 network (50 MB)')
    ax.axvline(548, color='#bbb', lw=1, ls=':'); ax.set_xscale('log'); ax.set_xlabel('Request bytes (MB, log)'); ax.set_title(label, loc='left', fontsize=10)
axes[1, 2].legend(fontsize=7, frameon=False, loc='center right')
fig.suptitle('L2: pq32 reference layer, detail against bytes (OpenAlex, 4,096 dev queries, 4M references). Dotted line: 548 MB student (scored on a different instrument, see page).', fontsize=9, x=0.01, ha='left')
fig.savefig(OUT / 'l2-curve.png', dpi=130); print(OUT / 'l2-curve.png')
