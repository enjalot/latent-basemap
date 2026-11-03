"""Post-closeout publication label correction; no scoring, fitting or outcomes."""
from .common import *
import numpy as np
import resource
import time

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, NullLocator
    started=time.monotonic();usage0=resource.getrusage(resource.RUSAGE_SELF)
    before=read(ROOT/'reports/closeout-figures-v3.json')
    source=checked(before['artifacts']['data.json']);old=read(source);data=old['data'];r=dict(reports=old['source_reports'])
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    ax=axes[0,0]
    palette={'pca16':'#7a6b45','pca32':'#ad782a','pca96':'#2a6f9e','independent96':'#258264','nested96':'#9455a0'}
    labels={'pca16':'PCA16','pca32':'PCA32','pca96':'PCA96','independent96':'Independent96','nested96':'Nested96'}
    for key in palette:
        v=[data['codes'][key+'-'+p] for p in ['int8','fp32']]
        xx=[x['bytes']['code_bytes_per_row'] for x in v]; yy=[100*x['intervals']['mean'][0] for x in v]
        ax.plot(xx,yy,'-',color=palette[key],alpha=.7)
        for i,item in enumerate(v):
            ci=np.array(item['intervals']['ci95'])[:,0]*100
            ax.errorbar(xx[i],yy[i],yerr=[[yy[i]-ci[0]],[ci[1]-yy[i]]],fmt='o' if i==0 else 's',capsize=3,color=palette[key],label=labels[key] if i==0 else None)
    ax.set(xscale='log',xticks=[16,32,64,96,128,384],xticklabels=['16','32','64','96','128','384'],xlabel='Reference code bytes / row (log scale)',ylabel='Retrieval B15 (%)',title='Code precision at 1M references',ylim=(10,61))
    ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.text(.02,.97,'Circle: int8; square: FP32; 95% intervals\nPayload only; IDs, scales, model and index accounted separately',transform=ax.transAxes,va='top',fontsize=9)
    ax.legend(frameon=False,fontsize=9,ncol=2,loc='lower right')
    ax=axes[0,1]; names=['learned128','learned512','pca512','source512']; xt=['Code96\nhead128','Code96\nhead512','PCA96\nhead512','Source1536\nhead512','Native2']
    vals=[data['readouts'][a]['intervals'] for a in names]+[data['codes']['native2']['intervals']]
    yy=np.array([100*v['mean'][0] for v in vals]); ci=np.array([[100*a[0] for a in v['ci95']] for v in vals]).T
    ax.errorbar(np.arange(5),yy,yerr=np.vstack((yy-ci[0],ci[1]-yy)),fmt='o',capsize=4,color='#2a6f9e')
    ax.set(xticks=np.arange(5),xticklabels=xt,yscale='log',ylim=(.10,22),ylabel='Display B15 (%) — log scale',title='Coordinate error and display utility diverge')
    ax.text(.02,.97,'Same 4096 development queries / 1M references; 95% intervals\nWider head: dev MSE −14.0% [11.4,16.6]; 98.33% interval',transform=ax.transAxes,va='top',fontsize=9)
    ax.text(.03,.42,'Code retrieval and 2D display are different endpoints.\nSource head has more input information and parameters.',transform=ax.transAxes,fontsize=9)
    ax=axes[1,0]; colors={'hard':'#258264','global':'#73499e','soft':'#ad782a'}
    for arm in ['hard','global','soft']:
        v=data['growth'][arm]; y=v['quality']['new']['mean'][0]*100; ci=np.array(v['quality']['new']['adjusted_ci'])[:,0]*100; x=v['utility']['old_p95_drift']
        ax.errorbar(x,y,yerr=[[y-ci[0]],[ci[1]-y]],fmt='o',capsize=4,color=colors[arm],label=arm)
    ax.axvline(data['growth']['hard']['utility']['drift_allowance'],ls='--',color='.4');ax.axhline(.5,ls=':',color='.4')
    ax.set(xlim=(-.3,4.4),ylim=(-.1,3.7),xlabel='Old-record p95 movement (native units)',ylabel='New B15 gain from frozen insertion (pp)',title='Near 4M growth trades tight recovery for stability')
    ax.text(.02,.97,'Original 512 new / 512 old fitted query families; 99.17% intervals\nDashed: old-movement limit; dotted: useful new gain',transform=ax.transAxes,va='top',fontsize=9)
    ax.legend(frameon=False,loc='lower right');ax.text(.03,.05,'Global / soft lose 6.5 / 7.2 pp new B2000.\nHard keeps every old coordinate bitwise fixed.',transform=ax.transAxes,fontsize=9)
    ax=axes[1,1]
    for offset,key,label,color in [(-.12,'additional_quality','Mean recovery gain','#258264'),(.12,'additional_zero','Zero-recovery increase (worse)','#bd553e')]:
        v=data[key]['new'];y=np.array(v['mean'][:3])*100;ci=np.array(v['adjusted_ci'])[:,:3]*100
        ax.errorbar(np.arange(3)+offset,y,yerr=np.vstack((y-ci[0],ci[1]-y)),fmt='o',capsize=4,color=color,label=label)
    ax.axhline(0,color='.5',lw=1)
    ax.set(xticks=np.arange(3),xticklabels=['B15','B250','B2000'],ylabel='Hard minus frozen insertion (pp)',title='Additional growth panel: means and tails separate',ylim=(-10.5,7.5))
    ax.text(.02,.97,'2048 additional new families; fitted coordinates; 99.17% intervals\nExisting primary preserved; zero-tail contrasts descriptive',transform=ax.transAxes,va='top',fontsize=9)
    ax.legend(frameon=False,fontsize=9,loc='lower right')
    fig.suptitle('Basemap Design Space — larger follow-ups and remaining tradeoffs',fontsize=16)
    path=ROOT/'figures/followup-frontiers-v4'
    for ext in ['png','svg']:fig.savefig(str(path)+'.'+ext,**({'dpi':180} if ext=='png' else {}))
    plt.close(fig)
    write(str(path)+'.data.json',dict(source_reports=r['reports'],data=data))

    usage1=resource.getrusage(resource.RUSAGE_SELF)
    immutable(ROOT/'audits/post-closeout-review-v1/figure-label-correction.json',dict(status='complete',created_utc=now(),source=bind(__file__),
        previous_report=bind(ROOT/'reports/closeout-figures-v3.json'),previous_data=bind(source),
        correction='Source768 label corrected to Source1536. MONET original input has1536 dimensions, verified in readout_models.py and the original experiment report. Every plotted number is unchanged.',
        unchanged_data=data==old['data'],new_artifacts={ext:bind(str(path)+'.'+ext) for ext in ['png','svg','data.json']},
        elapsed_seconds=time.monotonic()-started,cpu_seconds=usage1.ru_utime+usage1.ru_stime-usage0.ru_utime-usage0.ru_stime,
        gpu_stage_seconds=0,scope='Post-closeout documentation review only. Original closed campaign ledger/registrations/results preserved; service remains disabled.'))

if __name__=='__main__':main()
