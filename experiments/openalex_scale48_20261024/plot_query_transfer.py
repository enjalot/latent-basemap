"""Paired query-placement gains, with reference populations kept explicit."""
from .common import *
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    specs = [
        ('1M heldout', 'round04-query-lines-comparison-v1.json',
         'reference1m-N2-fixed512-cold1000-fermi-u65536-s42'),
        ('4M projection', 'round04-query-lines-4m-comparison-v1.json',
         'reference4m-N2-fixed512-cold1000-fermi-u65536-s42'),
        ('8M projection', 'round04-query-lines-8m-comparison-v1.json',
         'reference8m-N2-fixed512-cold1000-fermi-u65536-s42')]
    records = []; bindings = []; costs = []
    for population, filename, name in specs:
        path = ROOT/'reports'/filename; report = read(path)
        assert report['status'] == 'complete' and report['all_six_budget_arithmetic_recomputed']
        bindings.append(bind(path))
        for rec in report['records']:
            pp = ROOT/'placements'/name/rec['name']/'dev_queries.00000000-4096.json'
            p = read(pp); assert p['status'] == 'complete'
            costs.append(dict(population=population, checkpoint=rec['name'],
                incremental_wall_seconds=p['elapsed_seconds'], worker_seconds=p['worker_seconds'],
                placement=bind(pp)))
            for j, label in enumerate(report['budget_labels']):
                records.append(dict(population=population, checkpoint=rec['name'], budget=label,
                    recall=rec['means'][j], delta=rec['differences'][j],
                    ci95_low=rec['ci95'][j][0], ci95_high=rec['ci95'][j][1],
                    selection_gate=rec['selection_gate']))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=False)
    labels = ['B15', 'B250', 'B2000', 'FFR 0.01%', 'FFR 0.1%', 'FFR 1%']
    budgets = read(ROOT/'reports'/specs[0][1])['budget_labels']
    colors = ['#4078ad', '#d16b32']
    for j, ax in enumerate(axes.ravel()):
        for k, method in enumerate(['querylines8_s1', 'querylines8_s2']):
            rows = [next(r for r in records if r['population'] == pop and r['checkpoint'] == method
                         and r['budget'] == budgets[j]) for pop, _, _ in specs]
            y = np.array([r['delta'] for r in rows])*100
            low = np.array([r['ci95_low'] for r in rows])*100
            high = np.array([r['ci95_high'] for r in rows])*100
            ax.errorbar(np.arange(3)+(k-.5)*.16, y, yerr=np.vstack([y-low, high-y]),
                        fmt='o', color=colors[k], capsize=3, label=f'{k+1} sweep'+('s' if k else ''))
        ax.axhline(0, color='#999999', linewidth=.8)
        ax.set_title(labels[j]); ax.set_xticks(np.arange(3), [s[0] for s in specs], rotation=15)
        ax.set_ylabel('Recall change (percentage points)'); ax.grid(axis='y', alpha=.15)
        if j == 0:
            ax.legend(frameon=False, loc='upper left')
    fig.suptitle('Query-line refinement improves fine-neighbor recall across reference populations',
                 x=.055, ha='left', fontsize=15, y=.98)
    fig.text(.055, .915, 'Same fixed reference maps; each point is paired against its own geometric-insertion control.\n'
             '1M heldout is a separate population. The 4M and 8M projection references are nested.', fontsize=10)
    fig.text(.055, .035, 'Intervals: 2,000 public identity-family bootstrap draws; exploratory, pointwise, without selection adjustment.\n'
             'Two-sweep wall time for 4,096 queries: '+', '.join(
                 f"{c['population']}: {c['incremental_wall_seconds']:.1f}s" for c in costs
                 if c['checkpoint'] == 'querylines8_s2')+'. These times exclude geometric initialization and reference fitting.', fontsize=9)
    fig.subplots_adjust(left=.065, right=.985, top=.83, bottom=.16, hspace=.55, wspace=.32)
    base = ROOT/'delivery/query-placement-transfer'
    for ext in ['png', 'svg']:
        fig.savefig(base.with_suffix('.'+ext), dpi=180)
    plt.close(fig)
    with base.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    write(ROOT/'reports/query-placement-transfer-figure-v1.json', dict(status='complete',
        inputs=bindings, costs=costs, outputs=[bind(base.with_suffix('.'+ext)) for ext in ['png', 'svg', 'csv']],
        source=bind(Path(__file__)), completed_utc=now()))
    print(str(base.with_suffix('.png')), flush=True)


if __name__ == '__main__':
    run()
