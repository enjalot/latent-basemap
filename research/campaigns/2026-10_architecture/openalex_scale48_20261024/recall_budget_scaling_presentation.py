"""Readable percentage axes for the completed, immutable inverse-budget study."""
from .common import *
from . import recall_budget_scaling as study
import numpy as np


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter
    result=read(study.NESTED_OUT)
    assert result['status']=='complete' and result['registration']==bind(study.REG)
    rows=result['rows'];targets=[.25,.5,.75,.9]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,4,figsize=(15,8))
    colors=['#37699a','#23856c'];names=['Cold 1,000','Cold + occupancy']
    for column,target in enumerate(targets):
        for arm,color,label in zip(study.reference_scaling.ARMS,colors,names):
            for quantile,style,quantile_label in [(.5,'-','median'),(.95,'--','95th percentile')]:
                series=sorted((r for r in rows if r['series']==arm and r['target_recall']==target and r['quantile']==quantile),key=lambda r:r['population'])
                assert [r['population'] for r in series]==study.COUNTS
                for row,key in enumerate(['candidate_budget','full_reference_fraction']):
                    axes[row,column].plot([r['population']/1000000 for r in series],
                        [r[key] if r[key] is not None else np.nan for r in series],
                        color=color,linestyle=style,marker='o',markersize=4,label=label+' · '+quantile_label)
        for row in range(2):
            ax=axes[row,column];ax.set_xscale('log',base=2);ax.set_yscale('log')
            ax.set_xticks([1,2,4,8],['1M','2M','4M','8M']);ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter());ax.grid(alpha=.18);ax.set_xlabel('Fitted references')
            if row==0:ax.set_title(f'{100*target:.0f}% source recall target')
            else:
                low,high=ax.get_ylim()
                ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1,) if high/low>100 else (1,2,5),numticks=8))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value,position:f'{100*value:g}%'))
        axes[0,0].set_ylabel('Required candidates (log scale)')
        axes[1,0].set_ylabel('Fraction of all references (log scale)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.94),ncol=2,frameon=False)
    fig.suptitle('Reference growth helps the median more than the difficult-query tail',y=.995,fontsize=15)
    fig.text(.065,.025,'Fixed 2M support, 512 original owners and the same independent public queries; layouts are refitted at each nested prefix.\nExact source15 fractional ties. Descriptive quantiles without intervals. Candidate counts are distinct from loading and latency.',fontsize=9,color='.3')
    fig.subplots_adjust(left=.075,right=.985,top=.82,bottom=.15,hspace=.38,wspace=.4)
    figures={}
    for ext in ['png','svg']:
        path=ROOT/'delivery'/('recall-budget-reference-scaling-v2.'+ext);fig.savefig(path,dpi=170);figures[ext]=bind(path)
    plt.close(fig)
    lines=['# Candidate-budget tails across reference scales','',
        'This view reads the completed inverse-budget study. It changes percentage-axis formatting only; every plotted value comes directly from the original saved rows. The original study, artifacts and forecast registrations remain intact.','',
        '![Median and tail candidate budgets](recall-budget-reference-scaling-v2.png)','',
        'For 50% source15 recall, the cold fit needs these candidate budgets:',
        '','| Fitted references | Median candidates | 95th percentile | 95th-percentile fraction of all references |',
        '| ---: | ---: | ---: | ---: |']
    for count in study.COUNTS:
        selected={r['quantile']:r for r in rows if r['series']=='cold1000' and r['target_recall']==.5 and r['population']==count}
        lines.append(f"| {count:,} | {selected[.5]['candidate_budget']:,.0f} | {selected[.95]['candidate_budget']:,.0f} | {100*selected[.95]['full_reference_fraction']:.3f}% |")
    lines+=['',
        'The median grows from 392 to 591 candidates as references grow eightfold. The 95th percentile grows from 180,042 to 1,253,174, so a favorable median does not imply uniformly cheap retrieval. The occupancy curves almost overlap the cold curves. These are full-population rank budgets, not measured index work, tile loading or response time.','',
        'The same source support and original owner hierarchy are fixed throughout this ladder. Each reference prefix receives its own fit. The source neighbors can change when references are added, so the curves do not isolate geometric crowding alone. The adjacent elasticities remain descriptive, without a universal-law or seed-robustness claim.','',
        '[Original rows](recall-budget-reference-scaling.csv) · [Adjacent elasticities](recall-budget-reference-elasticities.csv) · [Support-size readout](recall-budget-scaling.md) · [Metric definitions](metric-card.md)','']
    path=ROOT/'delivery/recall-budget-reference-scaling-view.md';path.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report=ROOT/'reports/recall-budget-scaling-presentations'/(stamp+'.json')
    immutable(report,dict(status='complete',original_study=bind(study.NESTED_OUT),
        no_numerical_recomputation=True,original_artifacts_unchanged=True,source=bind(Path(__file__)),
        figures=figures,document=bind(path),observed_utc=now()))
    write(ROOT/'reports/recall-budget-scaling-presentation-latest.json',dict(report=bind(report),document=bind(path),figures=figures))
    print('Inverse-budget scaling presentation complete; original numerical artifacts unchanged.',flush=True)


if __name__=='__main__':run()
