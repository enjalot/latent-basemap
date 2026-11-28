"""Report candidate-budget distributions without dropping unreachable targets."""
from .common import *
from .recall_budget_audit import REG, BASE
import csv
import io


def run():
    records = []; pending = []; inputs = []; complete = []
    for p in sorted((ROOT/'registrations/recall-budgets').glob('*.json')):
        r = read(p); out = Path(r['output'])
        if not out.exists():
            pending.append(dict(input_registration=bind(p), input=r['input'])); continue
        result = read(out)
        assert result['status'] == 'complete' and result['input_registration'] == bind(p)
        assert result['registration'] == bind(REG) and result['input'] == r['input']
        assert result['original_budget_replay'] and result['minimal_budget_and_predecessor_verified']
        inputs.append(bind(out)); complete.append(result)
        for d in result['descriptions']:
            row = dict(result['input']['labels'], view=result['input']['view'],
                target_recall=d['target_recall'], queries=d['queries'],
                attainable_queries=d['attainable_queries'], unattainable_queries=d['unattainable_queries'],
                attainable_fraction=d['attainable_fraction'], score_path=result['input']['score']['path'])
            for family in ['unconditional', 'attainable_only']:
                for unit in ['budget', 'fraction']:
                    for q, value in zip(d['quantile_levels'], d[family+'_'+unit+'_quantiles']):
                        row[f'{family}_{unit}_p{round(100*q):02d}'] = value
            records.append(row)
    def count(value): return 'Unreachable' if value is None else f'{int(value):,}'
    lines = ['# Candidate budgets for a target recall', '',
        f'{len(complete)}/{len(complete)+len(pending)} registered public score views have completed inversion. Each view retains all four target levels; pending inputs remain listed in the machine-readable report.', '',
        'For each query, the diagnostic asks for the smallest integer map-candidate budget that recovers 25%, 50%, 75% or 90% of its exact source-top15 mass. It uses the original fractional-tie ranks and a fixed 1e-12 arithmetic tolerance. Both the chosen budget and the immediately smaller budget are checked. No map or query is refitted.', '',
        'A tile may exclude too many true neighbors to reach a target at any budget. Such queries remain unreachable. Unconditional percentiles place them after every finite budget; a percentile that reaches that part of the population is unavailable. The CSV also labels attained-only percentiles explicitly. A small conditional budget must be read together with its attainability fraction.', '',
        'Budget fractions divide by each query\'s full reference count after self exclusion, including for tile-restricted views. They are exact budget fractions, distinct from inverting a rounded FFR request. Candidate count is also distinct from total tile loading, source-anchor lookup work, search cost and query latency.', '',
        'These are descriptive query distributions, with no bootstrap intervals or new selection gate. Earlier quality outcomes were already available when this audit was registered. The original six budgets, FFR, density, geometry and cost remain separate outcomes.', '',
        'Canonical benchmarks against the fixed 1M heldout reference population:', '',
        '| Dataset | Method | Support | Median budget for 25% | For 50% | For 75% | For 90% | 95th-percentile budget for 50% |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    canonical = [r for r in complete if r['input']['view'] == 'global'
        and r['input']['labels']['family'] == 'canonical_benchmark'
        and r['input']['labels']['query_role'] == 'dev_queries'
        and r['input']['labels']['reference_count'] == 1000000
        and 'heldout' in str(r['input']['labels']['reference_panel'])]
    for r in sorted(canonical, key=lambda r: (r['input']['labels']['dataset'], r['input']['labels']['model'], r['input']['labels']['training_support_rows'])):
        i = r['input']['labels']; d = r['descriptions']
        lines.append(f"| {i['dataset']} | {i['model']} | {i['training_support_rows']:,} | "+
            ' | '.join(count(v['unconditional_budget_quantiles'][1]) for v in d)+
            f" | {count(d[1]['unconditional_budget_quantiles'][3])} |")
    from .support_reference_transfer import paths
    from .support_reference_evaluation import names
    matched = {n for s in [2, 4] for size in [1000000, 4000000] for n in names(paths(s, size))}
    tile = [r for r in complete if r['input']['view'] == 'tile'
        and r['input']['labels']['model'] in matched
        and r['input']['labels']['placement'] in ['querylines8_s2', 'querymultistart_ff4_s2']]
    lines += ['', 'Matched actual-support tile views, retaining the two-sweep and four-start query rules:', '',
        '| Map | Query rule | Queries able to reach 25% | 50% | 75% | 90% | Median budget for 50% |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in sorted(tile, key=lambda r: (r['input']['labels']['model'], r['input']['labels']['placement'])):
        i = r['input']['labels']; d = r['descriptions']
        lines.append(f"| {i['model']} | {i['placement']} | "+
            ' | '.join(f"{100*v['attainable_fraction']:.2f}%" for v in d)+
            f" | {count(d[1]['unconditional_budget_quantiles'][1])} |")
    lines += ['', 'Tables show completed inputs. The CSV includes every completed global and tile view, all target levels, unconditional and attained-only budget/fraction percentiles, support size, reference size and population, and query role. Blank unconditional quantiles mean the requested percentile reaches an unattainable target; blank attained-only quantiles mean no query attained that target. Independent queries and fitted-query diagnostics remain distinguishable. The R16 window refinement is a separate experimental family.', '',
        '[All candidate-budget distributions](recall-budgets.csv) · [Metric definitions](metric-card.md) · [Primary metric comparison](metric-comparison-v5-latest.csv)', '']
    doc = ROOT/'delivery/recall-budgets.md'; doc.write_text('\n'.join(lines))
    buffer = io.StringIO()
    if records:
        writer = csv.DictWriter(buffer, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader(); writer.writerows(records)
    cp = ROOT/'delivery/recall-budgets.csv'; cp.write_text(buffer.getvalue())
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report = ROOT/'reports/recall-budget-deliveries'/(stamp+'.json')
    immutable(report, dict(status='complete', source=bind(Path(__file__)), registration=bind(REG),
        completed_score_views=len(complete), registered_score_views=len(complete)+len(pending),
        records=records, pending=pending, input_reports=inputs,
        document=bind(doc), csv=bind(cp), observed_utc=now()))
    write(ROOT/'reports/recall-budget-delivery-latest.json', dict(report=bind(report), document=bind(doc), csv=bind(cp)))
    print('Recall-budget delivery:', len(complete), 'complete views,', len(pending), 'pending', flush=True)


if __name__ == '__main__': run()
