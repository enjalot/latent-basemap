"""Explain which prediction gains concern already mandatory references."""
from .common import *
from . import backoff_residual_diagnostics as study
import csv


def run():
    study.validate();d=read(study.OUT);assert d['status']=='complete' and d['registration']==bind(study.REG)
    records={r['arm']:r for r in d['records']};rows=[];effects=[]
    for arm,r in records.items():
        rows.append(dict(arm=arm,**r['means'],**{'eligible_'+k:v for k,v in r['eligible_queries'].items()}))
        for control,v in r['paired'].items():
            for j,field in enumerate(d['fields']):
                effects.append(dict(candidate=arm,control=control,metric=field,mean=v['mean'][j],
                    ci95_low=v['ci95'][0][j],ci95_high=v['ci95'][1][j],eligible_queries=v['eligible_queries'][j],
                    undefined_bootstrap_draws=v['undefined_bootstrap_draws'][j]))
    tables={}
    for key,data in [('metrics',rows),('effects',effects)]:
        p=ROOT/'delivery'/('backoff-residual-'+key+'.csv')
        with p.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
        tables[key]=bind(p)
    base=records['priced_fine075_replay']['means'];new=records['singleton_hierarchy']['means']
    total=base['full_Brier']-new['full_Brier'];inside=base['inside_owner_Brier_contribution']-new['inside_owner_Brier_contribution']
    share=inside/total
    lines=['# When a better prediction does not improve window selection','',
        f"Singleton hierarchy improves its full expected Brier score by{total:.8f} over fine075. Of that improvement,{100*share:.3f}% comes from cells inside the original owner. Those references are mandatory in every candidate window, so this part of the prediction gain cannot improve eligibility.",'',
        'This analysis was registered after the [R50 outcomes](hierarchical-backoff-routing.md). It is a descriptive decomposition of the same five frozen predictions and loaded unions. It changes no route, score, gate or transfer decision. Every original per-query Brier score and outside-owner predicted mass was replayed before publication.','',
        '| Policy | Brier: inside contribution | Brier: outside contribution | Conditional outside Brier | Outside true mass loaded | Unsupported outside true mass |',
        '|---|---:|---:|---:|---:|---:|']
    for arm,r in records.items():
        v=r['means'];lines.append(f'| {arm} | '+ ' | '.join(f'{v[k]:.8f}' for k in ['inside_owner_Brier_contribution','outside_owner_Brier_contribution','conditional_outside_Brier','loaded_outside_truth_mass','unsupported_outside_truth_mass'])+' |')
    lines+=['','The Brier contributions sum to the full proper categorical loss. An individual coordinate subset is a decomposition, not a separately normalized probability model. A second proper score collapses all mandatory-owner cells into one category. Binary outside-owner loss tests predicted owner mass separately from within-owner detail.','',
        'Conditional outside losses normalize true and predicted outside masses. They exclude queries with zero true or predicted outside mass, with eligibility counts retained in every export. Here3,555 of4,096 queries have both masses positive;3,556 have some true outside mass. One query with unsupported outside truth therefore has an undefined conditional score, while its loss remains in every unconditional metric. Conditional gains must be read alongside this missingness, total outside mass and captured global truth mass.','',
        '| Candidate versus flat tau2 | Outside Brier contribution difference | Query-family95% interval | Conditional outside Brier difference | Query-family95% interval |',
        '|---|---:|---|---:|---|']
    for arm in study.experiment.SOURCE_ARMS:
        p=records[arm]['paired']['posterior_tau2_replay'];values=[]
        for k in ['outside_owner_Brier_contribution','conditional_outside_Brier']:
            j=d['fields'].index(k);values.extend([f"{p['mean'][j]:+.8f}",f"[{p['ci95'][0][j]:+.8f},{p['ci95'][1][j]:+.8f}]"])
        lines.append('| '+arm+' | '+' | '.join(values)+' |')
    lines+=['','Positive loss differences are worse. Singleton hierarchy’s outside prediction is worse than flat tau2, despite its improved full Brier. Capped cross-entropy improves because hierarchy assigns mass to more previously unsupported cells; that improvement also does not establish a better ranking of the selectable regions. Both loss functions and actual outside-neighbor capture remain visible.','',
        '[All decomposed metrics and eligibility](backoff-residual-metrics.csv) · [All paired effects](backoff-residual-effects.csv) · [Registration](../registrations/backoff-residual-diagnostics-v1.json) · [Qualification](../reports/backoff-residual-diagnostics-qualification-v1.json)','',
        f"Reconstructing the predictions and computing this follow-up used{d['CPU_seconds']:.2f}CPU seconds and{d['elapsed_seconds']:.2f}wall seconds inside its measured job. It used no new fit or source-vector fetch. Pointwise public-query-family intervals do not correct adaptive selection, multiple comparisons, seed or dataset variation.",'']
    document=ROOT/'delivery/backoff-residual-diagnostics.md';document.write_text('\n'.join(lines))
    write(ROOT/'reports/backoff-residual-delivery-latest.json',dict(status='complete',source=bind(__file__),
        input=bind(study.OUT),registration=bind(study.REG),tables=tables,inside_share_of_Brier_improvement=share,
        document=bind(document),observed_utc=now()))
    print('Residual prediction report: inside-owner improvement share',share,flush=True)


if __name__=='__main__':run()
