"""Readout of the frozen small-panel scale diagnostic; no scientific selection."""
from .common import *
from .multiscale_panel import REG,KS
import numpy as np


def interval(r,k,metric):
    j=r['column_order'].index(f'{metric}:K{k}');e=r['estimates'];lo,hi=e['ci95_percentile'][j]
    return f"{100*e['mean'][j]:.3f} [{100*lo:.3f}, {100*hi:.3f}]"


def plot(ds,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),constrained_layout=True)
    selectors=[lambda r:r['dimension']==2 and r['updates']==650874,
        lambda r:r['training_n']==4000000 and r['width']==1024,
        lambda r:r['updates']==323102]
    titles=['Support and width: full horizon','Native output: small4M, full horizon','Capacity:1M, common Wshort']
    for ax,choose,title in zip(axes,selectors,titles):
        for _,r in records:
            if not choose(r):continue
            ix=[r['column_order'].index(f'RNX:K{k}') for k in KS];e=r['estimates'];y=np.asarray(e['mean'])[ix]*100;ci=np.asarray(e['ci95_percentile'])[ix]*100
            label=f"{r['training_n']//1000000}M / w{r['width']} / {r['dimension']}D"
            ax.plot(KS,y,marker='o',markersize=3,label=label);ax.fill_between(KS,ci[:,0],ci[:,1],alpha=.09)
        ax.set_xscale('log');ax.set_xlabel('K source neighbors and K map neighbors');ax.set_ylabel('Chance-adjusted neighborhood preservation RNX (%)')
        ax.set_title(title);ax.grid(alpha=.2)
        if ax.lines:ax.legend(fontsize=8)
    fig.suptitle(ds.title()+': fixed16,384-point alignment-check panel\n1,024 queries; conditional family intervals; not catalog-scale retrieval')
    path=DOCS/'figures'/f'multiscale-panel-{ds}.svg';fig.savefig(path);plt.close(fig);return bind(path)


def refresh():
    reports=[(p,read(p)) for p in sorted((ROOT/'reports').glob('multiscale-panel-*-v1.json')) if read(p).get('status')=='complete' and 'metric_order' in read(p)]
    pairs=[(p,read(p)) for p in sorted((ROOT/'reports').glob('multiscale-contrast-*-v1.json')) if read(p).get('status')=='complete']
    statep=ROOT/'multiscale-report-state.json';prior=read(statep) if statep.exists() else {};seen=prior.get('seen',[]);figures=dict(prior.get('figures',{}))
    changed=[(p,r) for p,r in reports+pairs if str(p) not in seen]
    for ds in sorted({r['dataset'] for p,r in reports if str(p) not in seen}):figures[ds]=plot(ds,[(p,r) for p,r in reports if r['dataset']==ds])
    lines=['# Which neighborhood scales does the map preserve?','',f'Updated {now()}. [Campaign](README.md) · [Capacity findings](findings.md) · [Register](register.md)','',
        f'**{len(reports)}/14 endpoint diagnostics and {len(pairs)}/12 paired contrasts complete.** These are CPU evaluations of retained coordinates, not additional fits. The eight initial full2D models, both small4M native16D controls and both1M large Wshort probes are included; the two medium1M Wshort comparators make the short-horizon contrast explicit.','',
        'The reference panel contains16,384 previously frozen alignment-check records. The first1,024 queries use all16,383 other records as eligible references, excluding their own IDs. Whole-family separation from training/calibration is retained. The same queries and references are used across models. These development observations are exploratory; confirmation is still sealed.','',
        'QNX measures overlap between K source neighbors and K map neighbors. RNX subtracts the overlap expected from random neighborhoods and rescales the remainder. Trustworthiness penalizes map neighbors with poor source ranks; continuity penalizes source neighbors with poor map ranks. Neither a high trustworthiness score nor this small-panel RNX is source-top15 recovery within K candidates from a million-record catalog.','',
        'Exact distance ties receive their expected memberships and rank penalties under independent uniform ordering within each tie. This prevents a completely collapsed map from obtaining RNX through stable-ID tie ordering. Identical representations with ties need not score1. A separate all-reference rank correlation uses midranks and reports its defined-query coverage.','',
        '| Space | Numerical controls | Timing pilot |','|---|---|---|']
    for ds in ['monet','openalex']:
        qp=ROOT/'reports/multiscale-panel-qualification-v1.json';pp=ROOT/'reports'/f'multiscale-panel-pilot-{ds}-v1.json'
        lines.append(f"| {ds} | {read(qp)['status'] if qp.exists() else 'pending'} | {read(pp)['status'] if pp.exists() else 'pending'} |")
    for ds in ['monet','openalex']:
        if ds in figures:lines+=['',f'![Multiscale neighborhood preservation: {ds}](figures/multiscale-panel-{ds}.svg)']
    lines+=['','## Endpoint profiles','',
        'Values below are percentages, with conditional95% query-family intervals. All five K values and all four metrics remain in each result; the compact table selects the same three scales for every model.','',
        '| Space / support / width / dimension / updates | K | QNX % [CI] | RNX % [CI] | Trustworthiness % [CI] | Continuity % [CI] |','|---|---:|---|---|---|---|']
    for p,r in reports:
        for k in [15,256,4096]:lines.append(f"| {r['dataset']} / {r['training_n']//1000000}M / {r['width']} / {r['dimension']}D / {r['updates']} | {k} | "+' | '.join(interval(r,k,m) for m in r['metric_order'])+' |')
    lines+=['','## Matched changes','',
        'Every contrast is after-minus-before on identical queries and references. Values are percentage-point changes; intervals are paired conditional family bootstraps, not simultaneous or fit/draw uncertainty. No new acceptance margin is introduced.','',
        '| Space / contrast | K | RNX change (pp) [CI] | Trustworthiness change (pp) [CI] | Continuity change (pp) [CI] |','|---|---:|---|---|---|']
    for p,r in pairs:
        for k in [15,256,4096]:lines.append(f"| {r['dataset']} / {r['name']} | {k} | "+' | '.join(interval(r,k,m) for m in ['RNX','trustworthiness','continuity'])+' |')
    lines+=['','## Distance-rank agreement and tie scope','',
        '| Space / support / width / dimension / updates | Mean per-query Spearman [95% CI] | Defined query coverage | Source / map boundary-tied fraction at K15 |','|---|---|---|---|']
    for p,r in reports:
        corr=r['rank_spearman'];e=corr['uncertainty'];value='undefined' if e is None else f"{e['mean'][0]:.4f} [{e['ci95_percentile'][0][0]:.4f}, {e['ci95_percentile'][0][1]:.4f}]"
        tie=r['boundary_tied_query_fraction'][0]
        lines.append(f"| {r['dataset']} / {r['training_n']//1000000}M / {r['width']} / {r['dimension']}D / {r['updates']} | {value} | {100*corr['coverage']:.2f}% | {100*tie[0]:.3f}% / {100*tie[1]:.3f}% |")
    lines+=['','The rank correlation compares each query\'s source and native map distance order over its entire eligible panel. It does not measure calibrated metric-distance preservation. Bootstrap intervals condition on the fixed reference panel and query selection; reference variation, fit variation and new populations remain unmeasured. Numerical validity, mechanism and utility are kept distinct; promotion is not assessed.','',
        'These jobs reuse qualified source packs and GPU projections. Their additional CPU work is charged in [resource accounting](resource-accounting.md); small-panel costs do not estimate a full-catalog rank service.','',
        '## Immutable evidence','']+[f"- [{r.get('id',r.get('dataset','')+' / '+r.get('name',''))}]({p}) (gsv)" for p,r in reports+pairs]
    (DOCS/'multiscale-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as f:f.write('\n[Multiscale neighborhood preservation](multiscale-report.md) reports small-panel RNX, intrusion/omission rank penalties and distance-rank agreement separately from catalog retrieval.\n')
    if changed:
        with (DOCS/'journal.md').open('a') as f:
            f.write('\n## '+now()+' — Multiscale panel results\n\n**What did we test?** Matched source/map neighborhoods at K15/64/256/1024/4096, intrusion and omission rank penalties, and distance-rank agreement. **What changed?** New endpoints or paired contrasts completed on the same alignment-check panel. **How certain?** Numerical tie controls are required; query-family intervals condition on fixed models and reference identities.\n\n')
            for p,r in changed:
                name=r.get('id',r['dataset']+' / '+r.get('name',''));f.write(f"- **Learned:** {name}: K15 RNX {'change (pp)' if 'direction' in r else '(%)'} {interval(r,15,'RNX')}; K4096 {interval(r,4096,'RNX')}.\n")
            f.write('\n**Unanswered:** Whether the same scale profile survives full-catalog competition, new draws or a usable display for native16D. **Distinguishing observation:** Evaluate the same model at larger reference density or test a matched dimension/target intervention; high small-panel scores alone do not settle those questions.\n')
    with (DOCS/f'daily-{now()[:10]}.md').open('a') as f:f.write(f'\nSmall-panel scale diagnostic: {len(reports)}/14 endpoints, {len(pairs)}/12 contrasts complete. [RNX, trustworthiness/continuity, ties and conditional uncertainty](multiscale-report.md); catalog-scale retrieval remains separate.\n')
    evidence=read(DOCS/'evidence/manifest.json');evidence['multiscale_panel']=[bind(p) for p,r in reports+pairs];evidence['multiscale_figures']=figures;write(DOCS/'evidence/manifest.json',evidence)
    write(statep,dict(updated_utc=now(),seen=[str(p) for p,r in reports+pairs],figures=figures))


if __name__=='__main__':refresh()
