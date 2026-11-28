"""Readable fixed-heldout forecast ledger; preserve original and added model labels."""
from .common import *
import csv
import io


def run():
    registration=ROOT/'registrations/benchmark-bounded-odds-forecast-v1.json';reg=read(registration)
    records=[];sources=[];complete=0
    lines=['# Support-size forecasts on fixed heldout references','',
        'These forecasts vary fitted support from 524,288 to 2M and predict 4M, while keeping the same 4,096 public queries and 1M heldout references. They concern canonical training-support benchmarks. Reference-refitted tile maps belong to a separate comparison.',
        '', 'The original linear, power and no-change predictions remain primary. The added bounded model fits a straight line in log odds against log support. Its mathematical bounds are 0 and 1; it does not estimate a physical saturation ceiling or establish a scaling law. It was added after the Fineweb U2-d reversal: 22 targets remain prospective, while Fineweb U2-d and OpenAlex N2 are retrospective.',
        '', 'The table shows B15 recall as percentages. The CSV retains all six recall/FFR budgets and paired prediction-error intervals.',
        '', '| Dataset | Method | Added model status | Linear forecast | Power forecast | No change | Bounded odds | Observed 4M |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in reg['records']:
        assert bind(row['historical_forecast']['path'])==row['historical_forecast']
        old=read(row['historical_forecast']['path'])
        path=ROOT/'reports/benchmark-bounded-odds-checks'/(row['dataset']+'-'+row['method']+'.json')
        result=read(path) if path.exists() else None
        if result:
            assert result['status']=='complete' and result['registration']==bind(registration)
            assert result['prospective']==row['prospective'];sources.append(bind(path));complete+=1
        for j,budget in enumerate(row['budget_labels']):
            item=result['records'][j] if result else None
            if item:assert item['budget']==budget and item['prediction']==row['prediction'][j]
            rec=dict(dataset=row['dataset'],method=row['method'],budget=budget,
                added_model_prospective=row['prospective'],original_models_prospective=old['prospective'],
                status='complete' if result else 'pending',
                linear_prediction=old['models']['linear_prediction_bounded'][j],
                power_prediction=old['models']['power_prediction_bounded'][j],
                unchanged_prediction=old['models']['unchanged_prediction_bounded'][j],
                bounded_odds_prediction=row['prediction'][j],observed=item['observed'] if item else None,
                bounded_error=item['observed_minus_predicted'] if item else None,
                bounded_error_ci_low=item['error_ci95'][0] if item and item['error_ci95'] else None,
                bounded_error_ci_high=item['error_ci95'][1] if item and item['error_ci95'] else None,
                defined_bootstrap_draws=item['defined_bootstrap_draws'] if item else None)
            records.append(rec)
            if j==0:
                number=lambda v:'pending' if v is None else f'{100*v:.3f}%'
                lines.append(f"| {row['dataset']} | {row['method']} | {'prospective' if row['prospective'] else 'retrospective'} | {number(rec['linear_prediction'])} | {number(rec['power_prediction'])} | {number(rec['unchanged_prediction'])} | {number(rec['bounded_odds_prediction'])} | {number(rec['observed'])} |")
    lines+=['',f'Updated {now()}: {complete}/24 observed conditions have completed the added-model check.',
        '', 'Two historical support sizes are insufficient to estimate a free saturation floor or ceiling. Pointwise paired intervals reflect query-family sampling; they do not include optimizer seeds, adaptive model choice or model-form uncertainty. Canonical optimizer exposure also grows with training support. No model wins by being bounded alone.',
        '', '[All budget forecasts and errors](benchmark-forecast-ledger.csv). [Fit phase costs](benchmark-phase-costs.md). [Insertion costs](benchmark-projection-costs.md).','']
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report=ROOT/'reports/benchmark-forecast-ledgers'/(stamp+'.json')
    immutable(report,dict(status='complete',registration=bind(registration),checks=sources,records=records,
        source=bind(Path(__file__)),observed_utc=now()))
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    cp=ROOT/'delivery/benchmark-forecast-ledger.csv';cp.write_text(stream.getvalue())
    doc=ROOT/'delivery/benchmark-forecast-ledger.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/benchmark-forecast-ledger-latest.json',dict(report=bind(report),csv=bind(cp),document=bind(doc)))
    print(json.dumps(dict(conditions=24,complete=complete,prospective=22,rows=len(records))))


if __name__=='__main__':run()
