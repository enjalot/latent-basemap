"""Join existing broad metrics for all four search arms at all matched cells."""
from .common import *
from .canonical_scaling_report import LABELS
import csv
import io


def run():
    rp=read(ROOT/'reports/query-racing-delivery-latest.json')['report'];assert bind(rp['path'])==rp
    racing=read(rp['path']);ip=read(ROOT/'reports/metric-inventory-v5-latest.json')['inventory'];assert bind(ip['path'])==ip
    inventory=read(ip['path']);index={r['summary']['path']:r for r in inventory['scores']}
    cp=ROOT/'delivery/metric-comparison-v5-latest.csv'
    with cp.open() as f:flat={r['score_path']:r for r in csv.DictReader(f)}
    rows=[];inputs=[rp,ip,bind(cp)]
    for metric in racing['metrics']:
        if metric['view']!='global':continue
        score=index[metric['score']];row=dict(flat[metric['score']])
        row.update(support_rows=metric['support_rows'],reference_rows=metric['reference_rows'],arm=metric['arm'])
        assert int(row['training_support_rows'])==metric['support_rows']
        assert int(row['reference_fitted_rows'])==metric['reference_rows']
        key=hashlib.sha256(metric['score'].encode()).hexdigest()[:24]
        p=ROOT/'reports/recall-budgets'/key/'summary.json';inv=read(p)
        assert inv['status']=='complete' and inv['input']['score']==score['summary']
        inputs.append(bind(p))
        for target in inv['descriptions']:
            tag=str(round(100*target['target_recall']))
            row['recall'+tag+'_attainable_fraction']=target['attainable_fraction']
            for q,label in [(.5,'p50'),(.95,'p95')]:
                row['recall'+tag+'_budget_'+label]=target['unconditional_budget_quantiles'][target['quantile_levels'].index(q)]
        rows.append(row)
    assert len(rows)==16
    for support in [2000000,4000000]:
        for references in [1000000,4000000]:
            cell=[r for r in rows if r['support_rows']==support and r['reference_rows']==references]
            assert len(cell)==4 and len({r['density_path'] for r in cell})==1
    p=ROOT/'delivery/query-racing-broad-metrics.csv';stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));writer.writeheader();writer.writerows(rows);p.write_text(stream.getvalue())
    lines=['# Query-search gains across the full metric set','',
        f'All four search allocations at all four matched support/reference cells are retained. Observed {now()}. Values below are existing measurements joined by exact score identity; no new gate or uncertainty estimate is introduced.','',
        '| Support | References | Search | B15 | FFR1% | Mean source excess | 50% recall: median candidates | 50% recall: 95th percentile |','|---:|---:|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['support_rows']//1000000}M | {row['reference_rows']//1000000}M | {row['arm']} | {100*float(row['B15']):.3f}% | {100*float(row['FFR_1pct']):.3f}% | {float(row['source_excess_mean']):.5f} | {row['recall50_budget_p50']:,.0f} | {row['recall50_budget_p95']:,.0f} |")
    lines+=['',
        'At actual 4M support and 4M fitted references, halving eight query starts to four raises B15 from 30.954% to 32.244%, reduces mean source-distance excess from 0.05775 to 0.05289, and reduces the median 50%-recall candidate requirement from 369 to 323. The difficult-query tail changes little: its 95th percentile is 635,163 versus 637,026. These descriptive tail and excess changes do not carry newly computed intervals. The original paired six-budget and tile-recall guards remain in the search report.','',
        'Reference coordinates, density, fog, collisions and reference geometry are identical across search arms within each cell. Query-to-reference geometry and region agreement can change; they are present in the CSV alongside all six recall budgets, zero-recall fractions and source-error tails. Candidate counts are exact rank requirements; they do not measure tile payload or end-to-end latency.','',
        'The 1M panel is heldout references and the 4M panel is a fitted projection-reference prefix. They provide matched support comparisons within each reference panel; subtracting these two panels does not estimate a nested-reference scaling law. The separately registered 1M/2M/4M/8M projection-reference ladder supplies that comparison.','',
        '[Full metric join](query-racing-broad-metrics.csv) · [Original search gates and costs](query-racing.md) · [Nested reference ladder](query-racing-reference-ladder.md) · [Three local seeds](query-racing-local-seeds.md) · [Metric definitions](metric-card.md)','']
    doc=ROOT/'delivery/query-racing-broad-metrics.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/query-racing-broad-metrics-latest.json',dict(status='complete',conditions=len(rows),
        source=bind(__file__),inputs=inputs,document=bind(doc),csv=bind(p),observed_utc=now()))
    print('Query-search broad metrics:',len(rows),'conditions',flush=True)


if __name__=='__main__':run()
