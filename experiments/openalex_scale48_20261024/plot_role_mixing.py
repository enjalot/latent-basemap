"""Bound, descriptive snapshots of source-conditioned Fineweb role composition."""
from .common import *
import csv
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    reg = ROOT/'registrations/fineweb-role-mixing-audit-v1.json'
    roster = read(reg); records = []; inputs = []; pending = []
    for c in roster['conditions']:
        p = ROOT/'reports/role-mixing'/(c['key']+'.json')
        if not p.exists(): pending.append(c['key']); continue
        r = read(p); assert r['status'] == 'complete' and r['condition'] == c
        assert read(r['registration']['path'])['roster'] == bind(reg)
        assert bind(r['per_query']['path']) == r['per_query']
        values = np.load(r['per_query']['path']); summary = r['family_summary']
        np.testing.assert_allclose(values.mean(0), summary['mean'], rtol=0, atol=2e-14)
        inputs.append(bind(p))
        records.append(dict(method=c['method'], training_rows=c['training_rows'],
            reference_rows=r['reference_count'], query_count=r['query_count'],
            means=summary['mean'], ci95=summary['ci95'],
            source_or_map_pure_fraction=np.mean((values[:,:2] == 0) | (values[:,:2] == 1), axis=0).tolist()))
    assert records
    tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    stem = ROOT/'delivery'/('fineweb-role-mixing-'+tag)
    colors = {'N2':'#356bb5', 'U2-d':'#d65a3c', 'U2-n60':'#288b6c'}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), constrained_layout=True)
    source = {}
    for r in records: source[r['training_rows']] = r['means'][0]
    axes[0].plot(list(source), np.asarray(list(source.values()))*100, color='#252a34',
                 marker='s', linestyle='--', label='Exact source neighbors')
    axes[0].axhline(100/3, color='#999999', linewidth=1, linestyle=':', label='Population share (1/3)')
    for method, color in colors.items():
        rows = sorted([r for r in records if r['method'] == method], key=lambda r:r['training_rows'])
        for ax, column in zip(axes, [1,2,3]):
            x = [r['training_rows'] for r in rows]
            means = np.asarray([r['means'][column] for r in rows])*100
            ci = np.asarray([[r['ci95'][0][column],r['ci95'][1][column]] for r in rows]).T*100
            ax.errorbar(x, means, yerr=np.array([means-ci[0],ci[1]-means]), label=method,
                        color=color, marker='o', linewidth=1.5, capsize=3)
    for ax, title, ylabel in zip(axes,
        ['Fitted share among 15 neighbors', 'Signed composition mismatch', 'Absolute composition mismatch'],
        ['Fitted reference share (%)', 'Map minus source (percentage points)', 'Mean absolute error (percentage points)']):
        ax.set_xscale('log', base=2); ax.set_xticks([524288,2000000,4000000],['512K','2M','4M'])
        ax.set_title(title, fontsize=11); ax.set_xlabel('Training rows; reference universe is 3×N')
        ax.set_ylabel(ylabel); ax.grid(alpha=.18)
    axes[0].legend(fontsize=8, loc='best'); axes[1].axhline(0, color='#999999', linewidth=1)
    fig.suptitle('Fineweb: fitted and inserted points remain mixed, with a growing U2-d mismatch\n'
                 '4,096 public dev queries · fractional source/map ties · family bootstrap intervals', fontsize=12)
    fig.savefig(stem.with_suffix('.png'), dpi=160); fig.savefig(stem.with_suffix('.svg')); plt.close(fig)
    stream = io.StringIO(); fields = ['method','training_rows','reference_rows','metric','mean','ci95_low','ci95_high']
    writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
    for row in records:
        for j, column in enumerate(roster['columns']):
            writer.writerow(dict(method=row['method'],training_rows=row['training_rows'],reference_rows=row['reference_rows'],
                metric=column,mean=row['means'][j],ci95_low=row['ci95'][0][j],ci95_high=row['ci95'][1][j]))
    stem.with_suffix('.csv').write_text(stream.getvalue())
    output = ROOT/'reports'/('fineweb-role-mixing-figure-'+tag+'.json')
    immutable(output, dict(status='complete', registration=bind(reg), inputs=inputs, records=records,
        pending_conditions=pending, missing_results_not_imputed=True, source=bind(Path(__file__)),
        artifacts=[bind(stem.with_suffix(s)) for s in ['.png','.svg','.csv']],
        limitations='Post-outcome diagnostic. Reference populations expand with training size. All source targets are recomputed for the matching union. Intervals condition on one fit per scale and do not establish causation. A mean mixture near the global share can hide local segregation; absolute error, diversity and pure-neighborhood fractions are retained. Pure fractions are descriptive and have no additional bootstrap interval here.',
        completed_utc=now()))
    print(json.dumps(dict(report=str(output), figure=str(stem.with_suffix('.png')), complete=len(records), pending=len(pending))))


if __name__ == '__main__': run()
