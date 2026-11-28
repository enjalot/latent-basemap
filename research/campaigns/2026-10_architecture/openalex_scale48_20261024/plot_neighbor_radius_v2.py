"""Bound figure and CSV for the descriptive nested neighbor-radius audit."""
from .common import *
from .neighbor_radius_audit_v2 import OUT, REG
import csv
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    report=read(OUT); assert report['status']=='complete' and report['registration']==bind(REG)
    primary=next(s for s in report['summaries'] if s['primary'])
    assert primary['eligible_queries']>0
    for b in [primary['per_query'],primary['eligibility_mask']]: assert bind(b['path'])==b
    values=np.load(primary['per_query']['path']); mask=np.load(primary['eligibility_mask']['path'])
    summary=primary['family_summary']; names=report['columns']
    np.testing.assert_allclose(values[mask].mean(0),summary['mean'],rtol=0,atol=1e-12)
    counts=np.asarray(report['reference_counts']); arms=['source',*report['arms']]
    labels=['Source (unit-vector distance)','Cold local layout','Occupancy local layout']
    colors=['#343a40','#356bb5','#cc653e']
    mean=np.asarray(summary['mean']); ci=np.asarray(summary['ci95'])
    fig,axes=plt.subplots(2,2,figsize=(11,8.2),constrained_layout=True)
    for ai,(arm,label,color) in enumerate(zip(arms,labels,colors)):
        ix=[names.index(f'{arm}.log_radius_{n}') for n in counts]
        ax=axes[0,0] if ai==0 else axes[0,1]
        y=np.exp(mean[ix]); low,high=np.exp(ci[:,ix])
        ax.plot(counts,y,'o-',label=label,color=color,linewidth=1.7)
        ax.fill_between(counts,low,high,color=color,alpha=.16)
        adjacent=[names.index(f'{arm}.alpha_{a}_{b}') for a,b in zip(counts[:-1],counts[1:])]
        x=np.arange(3)+(ai-1)*.055
        axes[1,0].plot(x,mean[adjacent],'o-',label=label,color=color)
        axes[1,0].vlines(x,ci[0,adjacent],ci[1,adjacent],color=color,linewidth=1.2)
        index=names.index(f'{arm}.alpha_ols')
        axes[1,1].plot(mean[index],ai,'o',color=color)
        axes[1,1].hlines(ai,ci[0,index],ci[1,index],color=color,linewidth=2)
    for ax in axes[0]:
        ax.set_xscale('log',base=2); ax.set_yscale('log')
        ax.set_xticks(counts,['1M','2M','4M','8M']); ax.set_xlabel('Nested projection references')
        ax.grid(alpha=.18); ax.legend(fontsize=8)
    axes[0,0].set_title('Source top15 radius'); axes[0,0].set_ylabel('Geometric mean Euclidean radius')
    axes[0,1].set_title('Map top15 radius'); axes[0,1].set_ylabel('Geometric mean radius / √root area')
    axes[1,0].set_xticks(np.arange(3),['1M→2M','2M→4M','4M→8M'])
    axes[1,0].set_title('Contraction between adjacent sizes'); axes[1,0].set_ylabel('α = −Δ log radius / Δ log N')
    axes[1,0].axhline(0,color='#999',linewidth=1); axes[1,0].grid(alpha=.18)
    axes[1,1].set_title('Four-size descriptive contraction fit')
    axes[1,1].set_xlabel('Mean per-query α in radius ∝ N⁻ᵅ')
    axes[1,1].set_yticks(range(3),labels); axes[1,1].invert_yaxis(); axes[1,1].grid(axis='x',alpha=.18)
    fig.suptitle('OpenAlex: neighbor-radius scaling with refitted references\n'
        f"{primary['eligible_queries']:,} common public queries · source cosine cutoff > .001 · family-bootstrap 95% intervals",fontsize=12)
    fig.supxlabel('One fit seed; maps and query placements change with N. Descriptive finite-scale exponents, not intrinsic dimensions.',fontsize=9)
    stem=ROOT/'delivery/nested-neighbor-radius-v2'
    for ext in ['.png','.svg']: assert not stem.with_suffix(ext).exists(); fig.savefig(stem.with_suffix(ext),dpi=160)
    plt.close(fig)
    stream=io.StringIO(); writer=csv.DictWriter(stream,fieldnames=['cosine_floor','primary','eligible_queries','metric','mean','ci95_low','ci95_high']); writer.writeheader()
    for s in report['summaries']:
        stat=s['family_summary']
        for j,column in enumerate(names):
            writer.writerow(dict(cosine_floor=s['cosine_cutoff_floor'],primary=s['primary'],eligible_queries=s['eligible_queries'],
                metric=column,mean=stat['mean'][j],ci95_low=stat['ci95'][0][j],ci95_high=stat['ci95'][1][j]))
    assert not stem.with_suffix('.csv').exists(); stem.with_suffix('.csv').write_text(stream.getvalue())
    output=ROOT/'reports/nested-neighbor-radius-figure-v2.json'
    immutable(output,dict(status='complete',input=bind(OUT),registration=bind(REG),source=bind(Path(__file__)),
        artifacts=[bind(stem.with_suffix(s)) for s in ['.png','.svg','.csv']],
        plotted_floor=.001,eligible_queries=primary['eligible_queries'],scope=report['scope'],uncertainty=report['uncertainty'],completed_utc=now()))
    print('Radius figure exported',stem.with_suffix('.png'))


if __name__=='__main__':run()
