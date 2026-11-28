"""Keep loaded-window search fractions next to coverage and global-N FFR."""
from .common import *
from .tile_budget_audit import REG, BASE, FRACTIONS
import csv
import io


def run():
    records=[]; inputs=[]; pending=[]; results=[]
    for p in sorted((ROOT/'registrations/tile-budget-denominators').glob('*.json')):
        registration=read(p); out=Path(registration['output'])
        if not out.exists():pending.append(dict(registration=bind(p),output=str(out)));continue
        d=read(out);assert d['status']=='complete' and d['registration']==bind(REG)
        assert d['input_registration']==bind(p); inputs.append(bind(out));results.append(d)
        base=dict(d['input']['labels'],source_coverage_mean=d['source_coverage_mean'],
            zero_coverage_query_fraction=d['zero_coverage_query_fraction'],score_path=d['input']['score']['path'])
        for level,count in zip(d['quantile_levels'],d['loaded_owner_count_quantiles']):
            base[f'eligible_owner_count_p{round(level*100):02d}']=count
        for j,fraction in enumerate(FRACTIONS):
            records.append(dict(base,kind='forward_owner_fraction',fraction_of_eligible_owner=fraction,
                mean_global_source15_recall=d['mean_recall'][j],
                mean_coverage_normalized_recall_positive_coverage_only=d['mean_coverage_normalized_recall'][j]))
        for description in d['descriptions']:
            row=dict(base,kind='inverse_global_source15_target',target_recall=description['target_recall'],
                attainable_query_fraction=description['attainable_fraction'])
            for kind in ['unconditional','attainable_only']:
                for q,value in zip(d['quantile_levels'],description[kind+'_fraction_of_loaded_owner_quantiles']):
                    row[f'{kind}_fraction_of_loaded_owner_p{round(100*q):02d}']=value
            records.append(row)
    buffer=io.StringIO()
    if records:
        writer=csv.DictWriter(buffer,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader();writer.writerows(records)
    cp=ROOT/'delivery/tile-budget-denominators.csv';cp.write_text(buffer.getvalue())
    lines=['# Search within a loaded tile','',f'{len(results)}/{len(results)+len(pending)} registered tile views are complete.','',
        'The official FFR curves use fractions of the full reference population, even when retrieval is restricted to one tile. Large global fractions can exhaust a small tile. This supplemental view reports fractions of that query\'s eligible owner count, after self exclusion. It keeps the global source15 recall denominator, exact fractional ties and half-up rounding; a rounded zero budget remains zero.','',
        'Read three quantities together: the owner load, the source-neighbor coverage ceiling, and the recall obtained while searching part of that owner. Coverage-normalized recall describes recovery of available source mass only and is undefined when coverage is zero. Its conditional mean excludes those zero-coverage queries, whose frequency is reported separately. A smaller window can look efficient while excluding useful neighbors.','',
        'The inverse view reuses each verified minimum candidate count for 25%, 50%, 75% or 90% GLOBAL source15 recall and divides it by the query\'s eligible owner count. Unreachable targets stay unavailable; unconditional and attained-only percentiles remain separate. Quantiles are taken after query-wise division, rather than dividing aggregate quantiles.','',
        'These diagnostics do not replace global-N FFR, change an experiment gate, measure source-anchor lookup or establish end-to-end query latency. Reference density and shape remain separate properties.','',
        '| Map | Query rule | Median eligible owner | Source coverage | Recall at 1% of owner | At 10% | Queries reaching 50% recall |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    selected=[d for d in results if d['input']['labels']['query_role']=='dev_queries' and
        d['input']['labels']['placement'] in ['querylines8_s2','querymultistart_ff4_s2','queryndmultistart_ff4_s2']]
    for d in sorted(selected,key=lambda d:(d['input']['labels']['model'],d['input']['labels']['placement'])):
        i=d['input']['labels'];target=next(r for r in d['descriptions'] if r['target_recall']==.5)
        lines.append(f"| {i['model']} | {i['placement']} | {int(d['loaded_owner_count_quantiles'][1]):,} | "+
            ' | '.join(f'{100*v:.2f}%' for v in [d['source_coverage_mean'],d['mean_recall'][2],d['mean_recall'][3],target['attainable_fraction']])+' |')
    if not selected:lines+=['','The selected two-sweep/four-start rows are pending. No incomplete view is assigned a numerical value.']
    lines+=['','[All completed views and both normalizations](tile-budget-denominators.csv) · [Original inverse budgets](recall-budgets.md) · [Metric definitions](metric-card.md)','']
    doc=ROOT/'delivery/tile-budget-denominators.md';doc.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/tile-budget-deliveries'/(stamp+'.json')
    immutable(out,dict(status='complete',registration=bind(REG),source=bind(Path(__file__)),completed_views=len(results),
        registered_views=len(results)+len(pending),inputs=inputs,pending=pending,records=records,
        document=bind(doc),csv=bind(cp),observed_utc=now()))
    write(ROOT/'reports/tile-budget-delivery-latest.json',dict(report=bind(out),document=bind(doc),csv=bind(cp)))
    print('Within-owner budget delivery:',len(results),'complete,',len(pending),'pending.',flush=True)


if __name__=='__main__':run()
