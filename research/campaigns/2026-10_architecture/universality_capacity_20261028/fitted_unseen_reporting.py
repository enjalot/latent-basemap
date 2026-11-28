"""Show observed query-population gaps without claiming rotated-draw identification."""
from .common import *
import numpy as np


def estimate(e,key='mean_gap'):
    lo,hi=e['ci95_percentile'];return f"{100*e[key]:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]"


def label(c):
    if c['method']=='native_UMAP':return f"native UMAP / {c['training_n']//1000000}M / {c['epochs']} epochs"
    return f"{c['training_n']//1000000}M / w{c['width']} / {c['dimension']}D / u{c['update']}"


def plot(r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    for ax,budget in zip(axes,['B15','B250','B2000']):
        for j,u in enumerate([323102,650874]):
            ix=[i for i,c in enumerate(r['cells']) if c['update']==u];ee=[r['observed_gaps']['A_minus_mean_BC'][str(i)]['recall:'+budget] for i in ix]
            y=np.asarray([e['mean_gap'] for e in ee])*100;ci=np.asarray([e['ci95_percentile'] for e in ee])*100
            x=np.arange(len(ix))+(j-.5)*.13;ax.errorbar(x,y,yerr=np.maximum(0,np.array([y-ci[:,0],ci[:,1]-y])),fmt='o',capsize=3,label='Wshort' if j==0 else 'Wlong')
        ax.set_xticks(np.arange(4),['1M small','1M medium','4M small','4M medium'],rotation=30,ha='right');ax.axhline(0,color='.5',linewidth=.8);ax.set_title(budget);ax.set_ylabel('A minus mean(B,C), percentage points');ax.grid(alpha=.2);ax.legend()
    fig.suptitle(r['dataset'].title()+': observed fitted/unseen query gaps\nSame clean1M references; distinct query populations; conditional family intervals')
    p=DOCS/'figures'/f"fitted-unseen-{r['dataset']}.svg";fig.savefig(p);plt.close(fig);return bind(p)


def refresh():
    records=[(p,read(p)) for p in sorted((ROOT/'reports').glob('fitted-unseen-*-v1.json')) if read(p).get('status')=='complete']
    statep=ROOT/'fitted-unseen-report-state.json';prior=read(statep) if statep.exists() else {};seen=prior.get('seen',[]);new=[(p,r) for p,r in records if str(p) not in seen];figures=dict(prior.get('figures',{}))
    for p,r in new:
        if r['block']=='core':figures[r['dataset']]=plot(r)
    lines=['# What changes between fitted and unseen queries?','',f'Updated {now()}. [Campaign](README.md) · [Register](register.md) · [Paired model comparisons](comparison-report.md)','',
        f'**{len(records)}/8 analysis blocks complete.** All comparisons use the same clean 1M reference identities. Stream-A heads trained on the 512 A query records; the 512 B, 512 C and 4,096 development queries were excluded from their training supports. Whole-family closure is inherited from the frozen role construction.','',
        '**These are observed query-population gaps.** A, B, C and development contain different queries. Only A heads were trained, so the plan’s comparison of the same queries under A/B/C heads remains unrun. A larger gap can reflect query composition as well as training membership. This analysis was registered after the core role means were inspected and remains exploratory.','',
        'The primary gap is mean(A) minus the equally weighted B/C means. A-minus-development is retained as a secondary readout. Changes of either gap across models use the same queries within each group. The bootstrap resamples families separately within A/B/C/development and jointly across all models in a block. It estimates conditional query uncertainty, without neural-fit or training-draw variation.','']
    for ds in ['monet','openalex']:
        if ds in figures:lines+=['',f'![{ds} observed fitted/unseen gaps](figures/fitted-unseen-{ds}.svg)']
    for p,r in records:
        lines+=['',f"## {r['dataset'].title()} / {r['block']}",'',
            'Observed gaps below are percentage points with conditional 95% intervals. A positive recovery gap favors fitted A queries; a positive zero-recovery gap means more A queries fail. A zero-crossing interval is not equivalence.','',
            '| Model / support / work | A−mean(B,C): B15 [CI] | B250 [CI] | B2000 [CI] | Zero B15 [CI] | A−dev: B15 [CI] |','|---|---|---|---|---|---|']
        for i,c in enumerate(r['cells']):
            g=r['observed_gaps']['A_minus_mean_BC'][str(i)];other=r['observed_gaps']['A_minus_dev'][str(i)]
            lines.append('| '+label(c)+' | '+' | '.join(estimate(g[k]) for k in ['recall:B15','recall:B250','recall:B2000','zero:B15'])+' | '+estimate(other['recall:B15'])+' |')
        lines+=['','The next table reports the change in the A−mean(B,C) gap under each intervention. A negative recovery entry means that the fitted advantage became smaller; it does not say whether both groups improved or worsened. The separate group means below and full endpoint profiles supply that information.','',
            '| Intervention | Change of B15 gap [CI] | Change of B250 gap [CI] | Change of B2000 gap [CI] |','|---|---|---|---|']
        for name,g in r['changes_of_gap']['A_minus_mean_BC'].items():lines.append('| '+name+' | '+' | '.join(estimate(g['recall:'+k],'mean_change') for k in ['B15','B250','B2000'])+' |')
        lines+=['','| Model / support / work | A: B15 / B250 (%) | B: B15 / B250 (%) | C: B15 / B250 (%) | Dev: B15 / B250 (%) |','|---|---|---|---|---|']
        for i,c in enumerate(r['cells']):
            values=[]
            for group in ['fitted_A','fitted_B','fitted_C','dev']:
                g=r['group_profiles'][group]['endpoint_features'][str(i)];values.append(f"{100*g['recall:B15']:.3f} / {100*g['recall:B250']:.3f}")
            lines.append('| '+label(c)+' | '+' | '.join(values)+' |')
        lines+=['',f"[All six budgets, zero fractions, mean inverse requirements, severity gaps, secondary contrasts, coefficients and endpoint profile links]({p}) (gsv). Every endpoint retains its full tail/coverage/density/cost profile."]
    lines+=['','## Interpretation and remaining control','',
        'More support changes positive neighborhoods, negative-window range and per-record exposure under a fixed update budget. A smaller fitted advantage therefore cannot identify less memorization by itself. More width and more work are separate interventions. Native dimension changes the output head as well as geometry.','',
        'For the native UMAP baseline, A queries keep their fitted coordinates; unseen queries and clean references use the declared insertion recipe. Its 200 epochs and 100,000-record negative range differ from the neural 650,874 updates and 250,000 range at A1M. Their contrast compares complete reusable recipes, without isolating architecture or matching optimizer work.','',
        'The decisive missing membership control is the same query under independently trained A/B/C heads. That requires additional fits and remains deferred under the current exploratory preference. No outcome here replaces the original optimization gates, establishes universality or assesses promotion.']
    (DOCS/'fitted-unseen-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as f:f.write('\n[Observed fitted/unseen query gaps](fitted-unseen-report.md) separates query-group means, conditional gaps and changes of those gaps; the same-query rotated-head test remains unrun.\n')
    with (DOCS/f'daily-{now()[:10]}.md').open('a') as f:f.write(f'\nFitted/unseen query analysis: {len(records)}/8 blocks complete. [Observed gaps and intervention changes](fitted-unseen-report.md), with separate populations and conditional uncertainty.\n')
    if new:
        with (DOCS/'journal.md').open('a') as f:
            f.write('\n## '+now()+' — Observed fitted/unseen gaps\n\n**What did we test?** Training-member A versus disjoint B/C/development queries on identical clean references, and paired changes of these observed gaps across models. **What changed?** New complete analysis blocks. **How certain?** Identity/membership and stratified-family controls passed; intervals condition on fixed models and distinct query populations.\n\n')
            for p,r in new:
                f.write(f"- **Learned:** {r['dataset']} / {r['block']} now has all role means, gaps and changes of gaps. ")
                if r['block']=='core':
                    g=r['changes_of_gap']['A_minus_mean_BC']['support_at_2048_u650874']['recall:B250'];f.write('The medium full-schedule support intervention changes the B250 fitted advantage by '+estimate(g,'mean_change')+'pp. ')
                f.write('[Full results](fitted-unseen-report.md).\n')
            f.write('\n**Unanswered:** Training-membership causality, target/sampler attribution and draw/fit robustness. **Distinguishing observation:** Rotate identical queries through A/B/C heads, or run a separately controlled support/target/sampling intervention. Different query groups alone cannot identify memorization.\n')
    manifest=read(DOCS/'evidence/manifest.json');manifest['fitted_unseen_query_gap_reports']=[bind(p) for p,r in records];manifest['fitted_unseen_figures']=figures;write(DOCS/'evidence/manifest.json',manifest)
    write(statep,dict(updated_utc=now(),seen=[str(p) for p,r in records],figures=figures))


if __name__=='__main__':refresh()
