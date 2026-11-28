"""Six-budget reference-growth figure with the prospectively frozen8M forecasts."""
from .common import *
from .reference_scaling import score_path,ARMS
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,NullFormatter


def run():
    forecast_path=ROOT/'reports/nested-reference-forecast-v1.json';forecast=read(forecast_path)
    check_path=ROOT/'reports/nested-reference-forecast-check-v1.json';check=read(check_path)
    assert check['status']=='complete' and check['forecast']==bind(forecast_path)
    counts=[1000000,2000000,4000000,8000000];colors=['#37699a','#23856c'];labels=['Cold 1,000','Cold + occupancy']
    budgets=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']
    rows=[];bindings=[];series=[]
    for arm in ARMS:
        values=[]
        for n in counts:
            sp=score_path(n,arm);r=read(sp);assert r['status']=='complete';values.append(r['global_recall']);bindings.append(bind(sp))
            for budget,value in zip(budgets,r['global_recall']):
                rows.append(dict(reference_count=n,arm=arm,budget=budget,kind='observed',recall=value,source=str(sp)))
        series.append(np.asarray(values))
    warm=[]
    for n in [4000000,8000000]:
        cp=ROOT/'reports'/f'round02-comparison-{n}-v1.json';c=read(cp);sp=Path(c['control']['path']);s=read(sp)
        assert bind(sp)==c['control'];warm.append(s['global_recall']);bindings.append(bind(sp))
        for budget,value in zip(budgets,s['global_recall']):
            rows.append(dict(reference_count=n,arm='warm250',budget=budget,kind='observed',recall=value,source=str(sp)))
    warm=np.asarray(warm)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','font.family':'DejaVu Sans'})
    fig,axes=plt.subplots(2,3,figsize=(13,7.6))
    for j,ax in enumerate(axes.flat):
        ax.plot([4,8],warm[:,j],color='.48',marker='s',ms=4,ls='--',label='Warm 250 (4M/8M only)')
        for i,arm in enumerate(ARMS):
            ax.plot([1,2,4,8],series[i][:,j],color=colors[i],marker='o',ms=5,label=labels[i])
            f=next(r for r in forecast['records'] if r['arm']==arm)
            for kind,marker in [('linear','x'),('power','+')]:
                value=f['models'][kind+'_prediction_bounded'][j]
                ax.scatter([8],[value],color=colors[i],marker=marker,s=65,zorder=5,
                    label=kind.capitalize()+' 8M forecast' if i==0 else None)
                rows.append(dict(reference_count=8000000,arm=arm,budget=budgets[j],kind=kind+'_forecast',recall=value,source=str(forecast_path)))
        ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8],['1M','2M','4M','8M']);ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1));ax.set_xlim(.85,9.4);ax.grid(alpha=.15)
        ax.set_title(budgets[j]);ax.set_xlabel('Fitted reference count')
        if j%3==0:ax.set_ylabel('Source top-15 recovered')
    handles,legend=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='upper center',bbox_to_anchor=(.5,.955),ncol=5,frameon=False,fontsize=9)
    fig.suptitle('Reference growth: fixed budgets decline while fractional budgets grow',y=.995,fontsize=15)
    fig.text(.07,.035,'Fixed 2M source support and 512 owners; same 4,096 independent public queries. Points are means, not confidence bounds.\n8M forecasts were frozen from 1M/2M/4M before scoring 8M. Larger-budget recall fell below both forecast forms; B15 was slightly higher.',fontsize=9,color='.3')
    fig.subplots_adjust(left=.07,right=.98,bottom=.17,top=.85,wspace=.3,hspace=.43)
    out=ROOT/'delivery'
    for extension in ['png','svg']:fig.savefig(out/('reference-retrieval-scaling.'+extension),dpi=170)
    plt.close(fig)
    with (out/'reference-retrieval-scaling.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write(ROOT/'reports/reference-retrieval-figure-v1.json',dict(status='complete',score_inputs=bindings,
        forecast=bind(forecast_path),prospective_check=bind(check_path),
        artifacts=[bind(out/('reference-retrieval-scaling.'+s)) for s in ['png','svg','csv']],
        source=bind(Path(__file__)),created_utc=now()))


if __name__=='__main__':run()
