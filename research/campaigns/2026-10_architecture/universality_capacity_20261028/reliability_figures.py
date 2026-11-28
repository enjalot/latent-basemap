"""Render the registered risk/coverage readouts without selecting a winner."""
from .common import *
import numpy as np


def refresh():
    records={}
    for p in (ROOT/'reliability').glob('*.json'):
        r=read(p)
        if r.get('status')=='complete':records[(r['dataset'],r['training_n'],r['width'])]=(p,r)
    signature=[bind(p) for p,_ in sorted(records.values(),key=lambda x:str(x[0]))]
    state=ROOT/'reliability-figure-state.json'
    if state.exists() and read(state).get('inputs')==signature:return
    if not records:return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','font.size':9})
    cells=[(1000000,1024),(1000000,2048),(4000000,1024),(4000000,2048)]
    fig,axes=plt.subplots(2,4,figsize=(16,7.5),constrained_layout=True)
    colors={'map_only':'#2166ac','source_only':'#b2182b','combined':'#222222'}
    labels={'map_only':'Map features','source_only':'Source features','combined':'Combined'}
    for row,ds in enumerate(['openalex','monet']):
        for col,(n,w) in enumerate(cells):
            ax=axes[row,col];ax.set_title(f'{ds.title()} · {n//1000000}M · width {w}')
            ax.set_xlabel('Queries retained (%)');ax.set_ylabel('B15 recovery within retained queries (%)');ax.set_xlim(8,102);ax.grid(alpha=.2)
            if (ds,n,w) not in records:
                ax.text(.5,.5,'Profile pending',transform=ax.transAxes,ha='center',va='center');continue
            _,r=records[(ds,n,w)]
            for name in colors:
                g=r['results'][name]['dev'];curve=g['risk_coverage'];x=[100*v['actual_coverage'] for v in curve];y=[100*v['mean_recall'][0] for v in curve]
                ci=np.asarray([v['conditional_family_intervals']['ci95_percentile'][0] for v in curve])*100
                ax.plot(x,y,color=colors[name],label=labels[name],marker='o',markersize=3)
                ax.fill_between(x,ci[:,0],ci[:,1],color=colors[name],alpha=.10)
            baseline=100*r['results']['combined']['dev']['random_retention_expected_mean_recall'][0]
            ax.axhline(baseline,color='#888888',linestyle='--',label='Random retention expectation')
            ax.set_ylim(bottom=0);ax.legend(fontsize=7,loc='best')
    fig.suptitle('Can fixed calibration-only predictors identify more reliable queries?\nFixed fitted models; conditional query-family intervals. Rejected queries remain unanswered.')
    output=DOCS/'figures/reliability-risk-coverage.svg';fig.savefig(output);plt.close(fig)
    write(state,dict(updated_utc=now(),source=bind(__file__),inputs=signature,figure=bind(output)))


if __name__=='__main__':refresh()
