"""Delivery-only progress and full metrics for all ten registered R19 maps."""
from .common import *
from . import query_multistart_composition as experiment
from . import query_multistart as original
import csv


def run():
    master = read(experiment.MASTER); records = []; cases = []; support_effects=[]; support_bindings=[]
    for case in master['cases']:
        path = experiment.case_paths(case['key'])[3]
        row = dict(case, status='pending')
        if path.exists():
            gate = read(path)
            assert gate['status'] == 'complete' and gate['composition_registration'] == bind(experiment.MASTER)
            assert gate['composition_case'] == case and gate['individual_gate_does_not_select_other_maps']
            assert gate['loading_and_coverage_identical'] and gate['reference_density_metrics_unchanged']
            comparison = read(gate['comparison']['path'])
            assert bind(gate['comparison']['path']) == gate['comparison']
            assert comparison['status'] == 'complete'
            control = read(comparison['control']['path']); assert bind(comparison['control']['path']) == comparison['control']
            fit_path = ROOT/'fits'/case['name']/'fit.json'; fit = read(fit_path)
            assert fit['reference_count'] == 4000000 and fit['panel'] == 'projection-4000000'
            conditions = []
            for result in comparison['records']:
                score = read(result['score']['path']); assert bind(result['score']['path']) == result['score']
                assert score['source_support_rows'] == case['source_support_rows']
                assert score['global_recall'] == result['means']
                conditions.append(dict(method=result['name'], means=result['means'],
                    differences=result['differences'], ci95=result['ci95'], score=result['score']))
                for j, label in enumerate(comparison['budget_labels']):
                    records.append(dict(case=case['key'], source_support_rows=case['source_support_rows'],
                        fitted_reference_count=4000000, root_recipe=case['root_recipe'], map_kind=case['map_kind'],
                        method=result['name'], metric=label, baseline=control['global_recall'][j],
                        candidate=result['means'][j], candidate_minus_control=result['differences'][j],
                        ci_low=result['ci95'][j][0], ci_high=result['ci95'][j][1],
                        evidence=result['score']['path']))
            primary = next(x for x in conditions if x['method'] == original.PRIMARY)
            assert primary['means'] == gate['primary_global']['means']
            row.update(status='complete', gate=bind(path), passed=gate['composition_gate_passed'],
                conditions=conditions, primary=primary, baseline=control['global_recall'], fit=bind(fit_path),
                query_loading=fit.get('query_loaded_references'),
                tile_differences=gate['tile_differences'], tile_ci95=gate['tile_ci95'])
            density = ROOT/'reports/density'/(case['name']+'.json')
            if density.exists():
                d = read(density); assert d['status'] == 'complete' and d['reference_count'] == 4000000
                row['density'] = dict(report=bind(density), spearman=d['density']['0.001']['spearman'])
        cases.append(row)
    table = ROOT/'delivery/round19-query-multistart-compositions.csv'
    fields = ['case', 'source_support_rows', 'fitted_reference_count', 'root_recipe', 'map_kind',
              'method', 'metric', 'baseline', 'candidate', 'candidate_minus_control', 'ci_low', 'ci_high', 'evidence']
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(records)
    complete = [r for r in cases if r['status'] == 'complete']
    for kind in ['cold','occupancy','b0005','b0010']:
        p=experiment.BASE/('support-'+kind+'.json')
        if not p.exists():continue
        r=read(p);assert r['status']=='complete' and len(r['records'])==1
        support_bindings.append(bind(p));candidate=r['records'][0]
        a,b=[next(c for c in cases if c['key']=='support'+str(n)+'m-'+kind) for n in [2,4]]
        assert candidate['score']==b['primary']['score'] and r['control']==a['primary']['score']
        for metric,delta,ci in zip(r['budget_labels'],candidate['differences'],candidate['ci95']):
            support_effects.append(dict(map_kind=kind,control_support_rows=2000000,candidate_support_rows=4000000,
                reference_rows=4000000,metric=metric,difference=delta,ci95_low=ci[0],ci95_high=ci[1],report=str(p)))
    support_table=ROOT/'delivery/round19-query-multistart-support-effects.csv'
    with support_table.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(support_effects[0]) if support_effects else ['status'])
        writer.writeheader();writer.writerows(support_effects)
    lines = ['# Four-start insertion across the registered map compositions', '',
        f"{len(complete)} of ten map comparisons are complete as of {now()}. Every registered map remains in scope.", '',
        'All cases use the same 4M projection references and 4,096 public development queries. Each gate compares four starts against '
        'the two-sweep line inserter on that exact frozen map. The first two maps inherit the nested 256-to-512 owner recipe; '
        'the other eight use direct 512-owner partitions with matched actual 2M or 4M support. Those root recipes are kept separate.', '',
        '| Map | Actual support | B15 | B2000 | FFR 0.1% | FFR 1% | Within-map gate |',
        '|---|---:|---:|---:|---:|---:|---|']
    for row in cases:
        cells = ['Pending']*4
        if row['status'] == 'complete':
            cells = [f"{100*row['primary']['means'][j]:.4f}%" for j in [0, 2, 4, 5]]
        lines.append(f"| {row['key']} | {row['source_support_rows']:,} | "+' | '.join(cells)+
                     f" | {('Pass' if row['passed'] else 'Fail') if row['status'] == 'complete' else 'Pending'} |")
    lines += ['', '| Completed map | B15 gain over its own line baseline | Paired 95% interval | Source/map radius Spearman |',
              '|---|---:|---|---:|']
    for row in complete:
        p = row['primary']; d = row.get('density', {}).get('spearman')
        lines.append(f"| {row['key']} | {100*p['differences'][0]:.4f} pp | "
            f"[{100*p['ci95'][0][0]:.4f}, {100*p['ci95'][0][1]:.4f}] pp | {f'{d:.4f}' if d is not None else 'Pending'} |")
    nested = [r for r in complete if r['key'].startswith('r7-')]
    if nested:
        lines += ['', 'The nested R7 maps retain their previous loading savings. Query placement changes no reference coordinates, '
            'tile memberships or source-neighbor coverage. Their loading ratios relative to the original unsplit parent are:', '']
        for row in nested:
            loading = row['query_loading']; assert loading is not None
            lines.append(f"- {row['key']}: {loading['ratio']:.6f}; mean {loading['mean']:.2f} references loaded per query.")
        fixed = read(original.paths(4000000)[3])
        fixed_b15 = fixed['primary_global']['means'][0]
        lines += ['', f'The original fixed-owner four-start result is {100*fixed_b15:.4f}% B15 on this same reference population. '
            'The table shows the adaptive map means alongside it; the within-map gates do not establish an adaptive-versus-fixed interaction.']
    if support_effects:
        lines+=['','Matched support doubling keeps the4M projection population, query identities, four-start insertion and map kind fixed. '
            'Each support size supplies its own fitted teacher and direct512 partition. These are two-point support effects, not universal scaling laws.', '',
            '| Map kind | Measure | 4M minus 2M support | Pointwise 95% interval |','|---|---|---:|---|']
        display={'fraction_0.01pct':'FFR0.01%','fraction_0.1pct':'FFR0.1%','fraction_1pct':'FFR1%'}
        for r in support_effects:
            lines.append(f"| {r['map_kind']} | {display.get(r['metric'],r['metric'])} | {100*r['difference']:+.4f} pp | "
                f"[{100*r['ci95_low']:+.4f}, {100*r['ci95_high']:+.4f}] pp |")
    lines += ['', 'Intervals use 2,000 paired identity-family draws and remain conditional on these maps and public development queries. '
        'They do not adjust for method selection, multiplicity or optimizer-seed variation. Both multistart checkpoints and all six budgets are in the CSV; '
        'cohorts, tile-restricted intervals and movement remain in the linked gate and placement artifacts. Density reuses each frozen reference map; '
        'query geometry and source-region diagnostics are tracked separately in the metric inventory.', '',
        '[All budget comparisons](round19-query-multistart-compositions.csv) · [Matched support effects](round19-query-multistart-support-effects.csv) · '
        '[Original scale replication](round19-query-multistart.md) · [Metric definitions](metric-card.md)', '']
    doc = ROOT/'delivery/round19-query-multistart-compositions.md'; doc.write_text('\n'.join(lines))
    write(ROOT/'reports/round19-query-multistart-composition-delivery-latest.json',
        dict(status='complete' if len(complete) == 10 else 'partial', registration=bind(experiment.MASTER),
            cases=cases, completed_cases=len(complete), document=bind(doc), csv=bind(table),
            support_effects=support_effects,support_comparisons=support_bindings,support_csv=bind(support_table),
            delivery_only=True, source=bind(Path(__file__)), observed_utc=now()))
    print(json.dumps(dict(complete=len(complete), cases=10, metric_rows=len(records), document=str(doc))))


if __name__ == '__main__':
    run()
