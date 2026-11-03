"""Evaluate a frozen expected-incidence normalization rule without new gates."""
from .common import *
from . import anchor_pseudocount_routing as experiment
from .global_structure_core import family_summary
import csv
import io
import numpy as np

INTENT=ROOT/'registrations/anchor-pseudocount-scale-normalization-intent-v1.json'
LABELS=['B15','B250','B2000','FFR0.01pct','FFR0.1pct','FFR1pct','coverage','loaded_references','hierarchy_requests']


def run():
    experiment.validate();protocol=read(INTENT)
    assert protocol['parent']==bind(experiment.MASTER)
    assert protocol['changes_no_primary_gate_or_scale_admission']
    bindings=[bind(INTENT),bind(experiment.MASTER),bind(experiment.QUAL)]
    group_binding=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups']
    groups=experiment.inputs.array(group_binding);bindings.append(group_binding)
    rows=[];effects=[];states=[]
    for rule in protocol['mapping']:
        support=rule['support_rows']//1000000;n=rule['reference_rows'];c=experiment.case(support,n)
        tau=4*n/(support*1000000);assert rule['arm']=='posterior_tau'+str(int(tau)) and tau in [1,2,4,8]
        states.append(dict(case=c['key'],normalized_arm=rule['arm'],score_complete=c['scores'].exists(),gate_complete=c['gate'].exists()))
        if not c['gate'].exists():continue
        route=read(c['routes']);index=read(c['scores']);gate=read(c['gate'])
        assert gate['master']==route['master']==protocol['parent']
        assert gate['scores']==bind(c['scores']) and gate['routes']==index['routes']==bind(c['routes'])
        bindings.extend(bind(c[k]) for k in ['routes','scores','gate'])
        arms=list(dict.fromkeys([rule['arm'],*protocol['controls']]))
        values={};scores={};identity=None
        for arm in arms:
            bound=index['scores'][arm];assert bind(bound['path'])==bound;bindings.append(bound);s=read(bound['path']);scores[arm]=s
            this={k:s['identity'][k] for k in ['fit','query_ids_sha256','reference_ids_set_sha256','truth']}
            if identity is None:identity=this
            else:assert identity==this
            a={k:experiment.inputs.array(s['arrays'][k]) for k in ['recall','coverage','eligible_reference_count']}
            requests=experiment.inputs.array(route['arms'][arm]['request_count'])
            values[arm]=np.c_[a['recall'],a['coverage'],a['eligible_reference_count'],requests]
            assert values[arm].shape==(4096,9)
        for policy,arm in [('fixed_tau2','posterior_tau2'),('normalized_tau',rule['arm'])]:
            g=next(x for x in gate['records'] if x['arm']==arm)
            pair=g['paired_recall_differences']['priced_fine075_replay']
            w=experiment.inputs.array(route['solver'][arm]['mean_anchor_data_weight'])
            mean_degree=15*n/(support*1000000);chosen_tau=2 if policy=='fixed_tau2' else tau
            rows.append(dict(case=c['key'],support_rows=support*1000000,reference_rows=n,policy=policy,arm=arm,tau=chosen_tau,
                expected_incidence_per_training_anchor=mean_degree,data_weight_at_global_mean_degree=mean_degree/(mean_degree+chosen_tau),
                mean_query_anchor_data_weight=float(w.mean()),p05_query_mean_data_weight=float(np.quantile(w,.05)),
                p95_query_mean_data_weight=float(np.quantile(w,.95)),
                **dict(zip(LABELS,values[arm].mean(0))),FFR1_delta_to_fine075=pair['mean'][5],
                FFR1_ci95_low=pair['ci95'][0][5],FFR1_ci95_high=pair['ci95'][1][5],
                mean_loading_ratio_to_bulk12=g['mean_loading_ratio_to_bulk12'],
                mean_request_ratio_to_bulk12=g['mean_request_ratio_to_bulk12'],
                maximum_requests=g['maximum_requests'],maximum_per_query_loading_ratio=g['maximum_per_query_loading_ratio_to_bulk12'],
                original_cell_gate_passed=g['gate_passed'],failed_original_guards=';'.join(k for k,v in g['gate_checks'].items() if not v)))
        for control in protocol['controls']:
            paired=family_summary(values[rule['arm']]-values[control],groups)
            if control=='priced_fine075_replay':
                old=next(x for x in gate['records'] if x['arm']==rule['arm'])['paired_recall_differences'][control]
                for k in ['mean','ci95']:np.testing.assert_allclose(np.asarray(paired[k])[..., :6],old[k],rtol=0,atol=2e-14)
            for j,label in enumerate(LABELS):effects.append(dict(case=c['key'],candidate=rule['arm'],control=control,metric=label,
                difference=paired['mean'][j],ci95_low=paired['ci95'][0][j],ci95_high=paired['ci95'][1][j]))
    tables={}
    for name,records in [('cells',rows),('effects',effects)]:
        b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/('anchor-pseudocount-scaling-'+name+'.csv');p.write_text(b.getvalue());tables[name]=bind(p)
    figures=[]
    if len(rows)>2:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4.8));keys=[v['case'] for v in states]
        for policy,offset,color,label in [('fixed_tau2',-.09,'#777777','Fixed tau = 2'),('normalized_tau',.09,'#287b69','Expected-incidence rule')]:
            selected=[r for r in rows if r['policy']==policy]
            xs=np.array([keys.index(r['case'])+offset for r in selected]);ys=100*np.array([r['FFR1_delta_to_fine075'] for r in selected])
            axes[0].vlines(xs,100*np.array([r['FFR1_ci95_low'] for r in selected]),100*np.array([r['FFR1_ci95_high'] for r in selected]),color=color,lw=1.5)
            axes[0].scatter(xs,ys,color=color,s=40,label=label)
            axes[1].scatter(xs,[r['mean_request_ratio_to_bulk12'] for r in selected],color=color,s=40)
        axes[0].axhline(0,color='.7',lw=1);axes[0].axhline(.3,color='.5',ls=':',lw=1)
        axes[1].axhline(2,color='.5',ls=':',lw=1)
        axes[0].set_ylabel('FFR1 gain over fine075 (percentage points)');axes[1].set_ylabel('Mean requests / bulk12')
        for ax in axes:
            ax.set_xticks(range(4),['2M / 1M','4M / 1M','2M / 4M','4M / 4M']);ax.set_xlabel('Support / reference population');ax.grid(alpha=.15)
        axes[0].legend(frameon=False,fontsize=9)
        fig.suptitle('A scale rule frozen before the three transfer score sets',y=.98)
        fig.text(.08,.025,'Query-family pointwise 95% intervals; exploratory initial calibration. Dotted lines retain the original separate guards.\nDistinct reference populations are workload comparisons. Pending cells stay empty; no fitted power law.',fontsize=9,color='.3')
        fig.subplots_adjust(top=.85,bottom=.27,wspace=.35)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('anchor-pseudocount-scaling.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# A reference-incidence rule for smoothing across scales','',f'Observed {now()}. This comparison reuses the existing R46 outcomes and changes no routing, primary gate or admission.','',
        'The initial 2M-support/1M-reference result selected no new hyperparameter: its preregistered primary tau2 passed. Before any of the other three cells had scores or gates, the [additional rule](../registrations/anchor-pseudocount-scale-normalization-intent-v1.json) was frozen: tau = 4 × references / source support. Its fixed mapping is 2, 1, 8 and 4 across the four cells below. The original constant-tau2 policy and all other original arms remain visible in the [full experiment](anchor-pseudocount-routing.md).','',
        'Every reference contributes fifteen distinct training-anchor incidences, so the average count over the entire training population is 15 × references / source support. Scaling the prior count with this quantity preserves the prior/data ratio at that global mean. The average of d/(d+tau) over actual query anchors need not equal that ratio; query anchors are not uniformly sampled training points. Both quantities are exported.','',
        '| Support / references | Fixed rule | Normalized rule | Transfer score state |','|---|---|---|---|']
    for s in states:lines.append(f"| {s['case']} | tau2 | {s['normalized_arm']} | {'Complete' if s['gate_complete'] else 'Pending'} |")
    if rows:
        lines+=['','| Cell | Policy | FFR1 gain vs fine075 | Paired interval | Mean request ratio | Original cell gate |','|---|---|---:|---|---:|---|']
        for r in rows:lines.append(f"| {r['case']} | {r['policy']} (tau{r['tau']:g}) | {100*r['FFR1_delta_to_fine075']:+.3f} pp | [{100*r['FFR1_ci95_low']:+.3f}, {100*r['FFR1_ci95_high']:+.3f}] | {r['mean_request_ratio_to_bulk12']:.4f} | {'Pass' if r['original_cell_gate_passed'] else r['failed_original_guards']} |")
    if figures:lines+=['','![Fixed and normalized smoothing](anchor-pseudocount-scaling.png)','']
    lines+=['All six recall budgets, source coverage, payload, request tails and data weights remain separate. Density and geometry inherit the same unchanged positions. The effects table pairs the normalized rule with constant tau2, fine075 and the mean-weight diagnostic on identical query/reference IDs. Original fine075 contrasts must replay before export.','',
        'This is a rule chosen after the initial public-development result and frozen before transfer outcomes, not a held-out dataset validation or a fitted scaling law. The 1M heldout and 4M projection reference sets differ. Pointwise intervals do not address adaptive selection, multiplicity, optimizer seeds or dataset variation. Failed original cell guards remain failures.','',
        '[All metrics and weights](anchor-pseudocount-scaling-cells.csv) · [Paired contrasts](anchor-pseudocount-scaling-effects.csv) · [Original experiment](anchor-pseudocount-routing.md) · [Frozen rule](../registrations/anchor-pseudocount-scale-normalization-intent-v1.json)','']
    p=ROOT/'delivery/anchor-pseudocount-scaling.md';p.write_text('\n'.join(lines))
    write(ROOT/'reports/anchor-pseudocount-scaling-delivery-latest.json',dict(status='complete',source=bind(__file__),inputs=bindings,
        states=states,records=len(rows),tables=tables,figures=figures,document=bind(p),observed_utc=now()))
    print('Pseudo-count scaling comparison',len(rows)//2,'of 4 cells.',flush=True)


if __name__=='__main__':run()
