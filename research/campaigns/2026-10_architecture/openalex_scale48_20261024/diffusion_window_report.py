"""Readable R17 results; consumes completed receipts without choosing new arms."""
from .common import *
from . import diffusion_window_probe as probe
from . import diffusion_window_evaluation as evaluation
import csv


def run():
    source = read(probe.OUT)
    assert source['status'] == 'complete' and source['registration'] == bind(probe.REG)
    assert not source['query_truth_read'] and not source['query_coordinates_read']
    registration = read(probe.REG)
    rows = []
    for result in source['records']:
        rows.append(dict(
            policy=result['mode'], loss_budget=result['budget'],
            comparison='original METIS/PageRank portfolio' if result['mode'] == 'extended' else 'four-family union',
            additional_loading_reduction=result['additional_relative_loading_reduction'],
            reduction_vs_original_portfolio=result['relative_loading_reduction_vs_original_R7'],
            source_gate_passed=result['proxy_admission_passed']))
    directory = ROOT/'delivery'
    table = directory/'round17-window-screen.csv'
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    lines = ['# Four-family windows and a diffusion screen', '',
        'Combining the existing METIS, PageRank, triangle-weighted and flow-refined split families passes both nonzero source-loading gates. Adding diffusion cuts fails both gates. Independent-query evaluation is a separate step.', '',
        '| Policy | Positive recall-loss budget | Additional loading reduction | Compared with | Source gate |',
        '| --- | ---: | ---: | --- | --- |']
    for row in rows:
        lines.append(f"| {row['policy']} | {100*row['loss_budget']:.2f} pp | {100*row['additional_loading_reduction']:.3f}% | {row['comparison']} | {'Pass' if row['source_gate_passed'] else 'Fail'} |")
    lines += ['',
        f"The source screen took {source['elapsed_seconds']:.2f} seconds for all 512 original owners at 1M fitted references. It read no query coordinates or truth. The gate requires at least {100*registration['source_admission_minimum_relative_loading_reduction']:.0f}% additional reduction; the zero-budget rows are diagnostic only.", '',
        'The two admitted maps have 642 and 700 leaves. Their packing audits retain all 1M references inside their original owner bounds, with zero ownership violations. Their source-weighted loading is an allocation proxy; measured query loading and recall remain the transfer criteria.', '',
        'The unusual proposal uses deterministic random probes of a lazy normalized graph-diffusion operator at powers 4 and 32. Conductance sweeps feed the same depth-two split, source-retention and allocation rules. It is motivated by [graph spectral wavelets](https://arxiv.org/abs/0912.3848) and [spectral graph partitioning](https://epubs.siam.org/doi/10.1137/0611030). It does not implement either cited algorithm exactly. The extra diffusion gain of 0.233–0.266% does not meet the registered 1% gate, so diffusion receives no query evaluation or 4M transfer.', '',
        'Independent-query testing retains three fixed predictors, all six recall/FFR budgets, tile loading and coverage, source-distance excess, density, anchor sensitivity, shape and corrected diffuse-mass diagnostics. A 4M transfer requires the frozen query loading, coverage and paired B15/B2000 tolerances to pass. FFR and density tradeoffs stay visible even when those gates pass.', '']
    bindings = dict(source_screen=bind(probe.OUT), registration=bind(probe.REG),
                    evaluation=bind(evaluation.EVAL))
    if evaluation.OUT.exists():
        result = read(evaluation.OUT)
        assert result['status'] == 'complete' and result['registration'] == bind(evaluation.EVAL)
        bindings['query_results'] = bind(evaluation.OUT)
        lines += ['| Independent-query policy | Loading / fixed parent | Loading / original portfolio | Coverage change | 4M transfer gate |',
                  '| --- | ---: | ---: | ---: | --- |']
        for row in result['records']:
            lines.append(f"| {row['arm']} | {row['mean_loading_ratio_to_parent']:.6f} | {row['mean_loading_ratio_to_portfolio']:.6f} | {100*row['coverage_difference_from_parent']:.4f} pp | {'Pass' if row['four_million_transfer_gate'] else 'Fail'} |")
    else:
        lines += ['Independent-query results are pending. No query-quality or 4M result is inferred from the source screen.']
    transfer = ROOT/'reports/round17-union-4m-window-query-gate-v1.json'
    query_rows = []
    if transfer.exists():
        result = read(transfer)
        assert result['status'] == 'complete'
        bindings['four_million_query_results'] = bind(transfer)
        lines += ['', 'The 4M-reference replication uses the original frozen 2M support and nested roots. Its results are distinct from the subsequent matched actual-support transfer.', '',
                  '| 4M-reference policy | Loading / parent | Loading / original portfolio | Coverage change | Replication gate |',
                  '| --- | ---: | ---: | ---: | --- |']
        for row in result['records']:
            lines.append(f"| {row['arm']} | {row['mean_loading_ratio_to_parent']:.6f} | {row['mean_loading_ratio_to_portfolio']:.6f} | {100*row['coverage_difference_from_parent']:+.4f} pp | {'Pass' if row['four_million_replication_gate'] else 'Fail'} |")
        for row in result['records']:
            failed = [key for key, value in row['gate_components'].items() if not value]
            lines += ['', row['arm']+': '+('all original gate components pass.' if not failed else 'fails '+', '.join(failed)+'.'), '',
                      '| Budget | Change from parent | Paired 95% interval | Change from portfolio | Paired 95% interval |',
                      '| --- | ---: | --- | ---: | --- |']
            for index, budget in enumerate(['B15', 'B250', 'B2000', 'FFR 0.01%', 'FFR 0.1%', 'FFR 1%']):
                values=[]
                for comparator in ['parent', 'portfolio']:
                    pair=row['global_comparison_to_'+comparator]
                    value=pair['differences'][index]; low, high=pair['ci95'][index]
                    values += [f'{100*value:+.4f} pp', f'[{100*low:+.4f}, {100*high:+.4f}] pp']
                    query_rows.append(dict(reference_rows=4000000, arm=row['arm'], comparator=comparator,
                        budget=budget, difference=value, ci95_low=low, ci95_high=high,
                        gate_passed=row['four_million_replication_gate'], report=str(transfer)))
                lines.append('| '+budget+' | '+' | '.join(values)+' |')
        lines += ['', 'The gate tests loading, source coverage, B15 and B2000. A passing arm can still lose at another FFR budget; all six paired effects are retained above. Only the 0.1% arm passes this replication. The 0.05% arm reduces loading by less than the required 1% relative to the existing portfolio.', '']
    query_table=directory/'round17-window-query-effects.csv'
    with query_table.open('w', newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['reference_rows','arm','comparator','budget','difference','ci95_low','ci95_high','gate_passed','report'])
        writer.writeheader();writer.writerows(query_rows)
    lines += ['', f"Observed {now()}. [Source data](round17-window-screen.csv).", '']
    document = directory/'round17-window-screen.md'
    document.write_text('\n'.join(lines))
    output = ROOT/'reports/round17-window-delivery-latest.json'
    write(output, dict(status='complete', evidence=bindings, document=bind(document),
                       csv=bind(table), query_effects_csv=bind(query_table), producer=bind(Path(__file__)), observed_utc=now()))
    print(json.dumps(dict(report=str(document), rows=len(rows), query_results_complete=evaluation.OUT.exists())))


if __name__ == '__main__':
    run()
