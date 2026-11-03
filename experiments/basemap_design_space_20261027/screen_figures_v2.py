"""Export source-bound scientific figures for the initial investigations."""
from .common import *
from .jobs import enqueue,spec
import sys

REG=ROOT/'registrations/screen-figures-v2.json'
OUT=ROOT/'reports/screen-figures-v2.json'
NAMES=['p1-useful-detail-v1','local-teacher-quality-v1','propagation-targets-v1','code-prefix-precision-v1']


def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-FIGURES-screen-v2',created_utc=now(),
        source=bind(__file__),prior_render=bind(ROOT/'reports/screen-figures-v1.json'),render_change='Move margin label away from final confidence interval after visual inspection; plotted values unchanged.',inputs={n:bind(ROOT/'reports'/(n+'.json')) for n in NAMES},
        policy='Render existing reported estimates; no new inference, selection or changed gates. Label population and uncertainty in each panel. Export standalonePNG/SVG plus exact plotted dataJSON.'))
    enqueue(spec('screen-figures-v2',MODULE+'.screen_figures_v2',['run'],threads=2,memory=2,seconds=120,disk=.02,
        outputs=[OUT],card='shared',experiment='BDS-FIGURES-screen-v2',registration=REG,
        sources=[__file__,Path(__file__).with_name('common.py')]))


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    r=read(REG);checked(r['source']);d={n:read(checked(b)) for n,b in r['inputs'].items()}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'svg.fonttype':'none','axes.titleweight':'bold','figure.facecolor':'white'})
    fig,ax=plt.subplots(2,2,figsize=(12,9),layout='constrained');plotted={}
    contrasts=d[NAMES[0]]['contrasts'];labels=['16k − parent','32k − parent','16k − flat','32k − flat']
    keys=['residual-16384 minus parent','residual-32768 minus parent','residual-16384 minus flat-16384','residual-32768 minus flat-32768']
    val=np.array([contrasts[k]['mean'][0] for k in keys])*100
    interval=np.array([[contrasts[k]['ci98_75'][j][0] for k in keys] for j in range(2)])*100
    a=ax[0,0];a.errorbar(val,np.arange(4),xerr=np.vstack((val-interval[0],interval[1]-val)),fmt='o',color='#246a8d',capsize=3)
    a.axvline(0,color='gray',lw=1);a.axvline(.5,color='#ad4c35',ls='--',label='Registered useful margin')
    a.set(yticks=np.arange(4),yticklabels=labels,xlabel='B15 difference (percentage points)',title='A  Native residual: useful margin excluded')
    a.invert_yaxis();a.text(.505,1.5,'Useful margin',rotation=90,va='center',color='#ad4c35',fontsize=9)
    a.text(0,-.28,'1,024 exposed queries × 1M references; one fit seed\n98.75% paired family intervals; four primary contrasts',transform=a.transAxes,fontsize=9)
    plotted['native_detail']=dict(labels=labels,means_pp=val.tolist(),intervals_pp=interval.tolist())
    summary=d[NAMES[1]]['summary'];a=ax[0,1];teacher=[]
    for i,(size,panel) in enumerate([(32,'fitted'),(32,'insertion'),(256,'fitted'),(256,'insertion')]):
        row=next(v for v in summary if v['role']=='validation' and v['size']==size and v['panel']==panel)
        delta=row['deltas'][0];mean=delta['mean']*100;lo,hi=np.array(delta['ci95'])*100
        a.errorbar(mean,i,xerr=[[mean-lo],[hi-mean]],fmt='o',capsize=3,color='#26745c' if panel=='fitted' else '#a35832')
        teacher.append(dict(size=size,panel=panel,mean_pp=mean,ci95_pp=[lo,hi]))
    a.axvline(0,color='gray',lw=1);a.set(yticks=range(4),yticklabels=['32: fitted','32: inserted','256: fitted','256: inserted'],
        xlabel='Teacher − parent B15 (percentage points)',title='B  Teacher geometry and insertion differ');a.invert_yaxis()
    a.text(0,-.28,'Validation-anchor contexts; 31 or 255 local references\n95% anchor-family intervals; three contexts per anchor',transform=a.transAxes,fontsize=9)
    plotted['teacher']=teacher
    p=d[NAMES[2]];a=ax[1,0];times=[1,4,16]
    sensitivity=p['grouping_sensitivity'];rho=[v['spearman'] for v in sensitivity]
    station=[next(v for v in p['diagnostics'] if v['time']==t and v['seed']==2026102731)['stationary_energy_ratio_median'] for t in times]
    a.plot(times,rho,'o-',label='Between-grouping rank agreement',color='#246a8d')
    a.plot(times,station,'s--',label='Stationary energy ratio (median)',color='#a35832')
    a.set(xscale='log',xticks=times,xticklabels=times,ylim=(0,1.05),xlabel='Propagation steps',ylabel='Diagnostic value',title='C  Reproducibility rises with stationary dominance')
    a.legend(frameon=False,fontsize=9);a.text(0,-.25,'8,192 sampled training rows, giant component only\nTwo fixed groupings; descriptive, no seed-population interval',transform=a.transAxes,fontsize=9)
    plotted['propagation']=dict(time=times,rank_agreement=rho,stationary_energy_ratio=station)
    p=d[NAMES[3]];a=ax[1,1];widths=[16,32,96];series={}
    for suffix,label,marker,color in [('fp32','FP32 retrieval','o','#246a8d'),('int8','int8 retrieval','s','#26745c')]:
        y=[p['scores'][f'pca{w}-{suffix}']['means'][0]*100 for w in widths];series[suffix]=y
        a.plot(widths,y,marker+'-',label=label,color=color)
    y=[p['scores'][f'display{w}']['means'][0]*100 for w in widths];series['display']=y
    a.plot(widths,y,'^--',label='Affine 2D display readout',color='#a35832')
    native=p['scores']['native2']['means'][0]*100;a.axhline(native,color='gray',ls=':',label='Retained native 2D map')
    a.set(xticks=widths,xlabel='PCA code dimensions',ylabel='B15 recall (%)',ylim=(0,70),title='D  Retrieval capacity does not ensure display fidelity')
    a.legend(frameon=False,fontsize=9);a.text(0,-.25,'MONET: 256 exposed queries × 16,384 held-out references\nPoint means shown; paired precision intervals in linked report',transform=a.transAxes,fontsize=9)
    plotted['codes']=dict(widths=widths,series=series,native2=native)
    folder=ROOT/'figures';folder.mkdir(exist_ok=True)
    for suffix in ['png','svg']:fig.savefig(folder/('screen-overview-v2.'+suffix),dpi=160,bbox_inches='tight')
    plt.close(fig);write(folder/'screen-overview-v2.data.json',plotted)
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        artifacts={suffix:bind(folder/('screen-overview-v2.'+suffix)) for suffix in ['png','svg','data.json']},completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
