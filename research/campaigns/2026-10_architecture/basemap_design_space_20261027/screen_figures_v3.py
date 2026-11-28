"""Export question-level screening figures with source-bound plotted data."""
from .common import *
from .jobs import enqueue,spec
import sys
import numpy as np

REG=ROOT/'registrations/screen-figures-v3.json'
OUT=ROOT/'reports/screen-figures-v3.json'


def register():
    names=['teacher-student-screen-v1','propagation-student-screen-v1','code-learning-screen-v1','growth-coordinate-screen-v1']
    immutable(REG,dict(status='registered',experiment_id='BDS-FIGURES-screen-v3',created_utc=now(),source=bind(__file__),
        reports={n:bind(ROOT/'reports'/f'{n}.json') for n in names},
        scope='Plot complete fixed final-checkpoint rosters and prespecified contrasts; descriptive visualization, no new scoring or changed gates. Fitted/validation, retrieval/display and movement/quality remain separate.',
        forecast=dict(cpu_wall_seconds=120,threads=2,storage_gib=.02)))
    enqueue(spec('screen-figures-v3',MODULE+'.screen_figures_v3',['run'],threads=2,memory=4,seconds=120,disk=.02,
        outputs=[OUT],card='shared',experiment='BDS-FIGURES-screen-v3',registration=REG,sources=[__file__,Path(__file__).with_name('common.py')]))


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r=read(REG);checked(r['source']);reports={k:read(checked(v)) for k,v in r['reports'].items()};data={}
    teacher=read(checked(reports['teacher-student-screen-v1']['arms']['relative_angle']))
    data['relative_angle']={}
    for role,view in [('fit',0),('validation',2)]:
        for level in ['1','2']:
            v=teacher['local_summary'][f'16384-level{level}-{role}-view{view}']['fitted_minus_parent']
            data['relative_angle'][role+'-'+level]=dict(mean=100*v['mean'][0],ci=[100*a[0] for a in v['ci95']])
    prop=reports['propagation-student-screen-v1'];data['propagation']={}
    for level in ['1','2']:
        v=prop['primary'][f'distinct16_1 minus average_both step16384 level{level}']
        data['propagation'][level]=dict(mean=100*v['mean'][2],ci=[100*a[2] for a in v['adjusted_ci']])
    code=reports['code-learning-screen-v1'];data['codes']={}
    for arm,b in code['arms'].items():
        s=read(checked(b['summary']))
        widths=[16,32,96] if arm=='nested' else [int(arm.removeprefix('independent'))]
        for w in widths:
            v=s['scores'][f'16384-code{w}-fp32']['intervals'];data['codes'][arm+'-'+str(w)]=dict(mean=100*v['mean'][0],ci=[100*a[0] for a in v['ci95']])
    pca=read(ROOT/'reports/code-prefix-precision-v1.json');data['pca']={str(w):100*pca['scores'][f'pca{w}-fp32']['means'][0] for w in [16,32,96]}
    growth=reports['growth-coordinate-screen-v1'];data['growth']={}
    for arm in ['global','hard','soft']:
        v=growth['contrasts'][arm+'-16384']['new'];u=growth['decisions']['utility'][arm]
        data['growth'][arm]=dict(mean=100*v['mean'][0],ci=[100*a[0] for a in v['adjusted_ci']],old_drift=u['old_p95_drift'],allowance=u['drift_allowance'])
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained');colors=['#2563a6','#d2672d']
    ax=axes[0,0]
    for j,(role,label) in enumerate([('fit','Fitted contexts'),('validation','Validation contexts')]):
        values=[data['relative_angle'][role+'-'+l] for l in ['1','2']];x=np.arange(2)+(j-.5)*.28;y=np.array([v['mean'] for v in values]);ci=np.array([v['ci'] for v in values]).T
        ax.errorbar(x,y,yerr=np.vstack((y-ci[0],ci[1]-y)),fmt='o',capsize=4,color=colors[j],label=label)
    ax.axhline(0,color='.5',lw=1);ax.set(xticks=[0,1],xticklabels=['Medium context','Fine context'],ylabel='B15 change from parent (pp)',title='Relative-angle learning: fit and transfer separate')
    ax.legend(loc='lower right',frameon=False);ax.text(.02,.97,'95% paired context intervals',transform=ax.transAxes,va='top',fontsize=9)
    ax=axes[0,1];values=[data['propagation'][l] for l in ['1','2']];y=np.array([v['mean'] for v in values]);ci=np.array([v['ci'] for v in values]).T
    ax.errorbar([0,1],y,yerr=np.vstack((y-ci[0],ci[1]-y)),fmt='o',capsize=5,color='#536629');ax.axhline(0,color='.5',lw=1)
    ax.set(xticks=[0,1],xticklabels=['Medium endpoint','Fine endpoint'],xlim=(-.5,1.5),ylabel='B2000 change (pp)',title='Distinct propagation targets versus averaged targets')
    ax.text(.02,.97,'Secondary profile; 99.17% paired intervals\nBoth policies remain below the frozen parent',transform=ax.transAxes,va='top',fontsize=9);ax.set_ylim(-9,11)
    ax=axes[1,0]
    for kind,color,label in [('independent',colors[0],'Independent learned'),('nested',colors[1],'Nested learned')]:
        values=[data['codes'][(kind+str(w) if kind=='independent' else kind)+'-'+str(w)] for w in [16,32,96]];y=np.array([v['mean'] for v in values]);ci=np.array([v['ci'] for v in values]).T
        ax.errorbar([16,32,96],y,yerr=np.vstack((y-ci[0],ci[1]-y)),fmt='o-',capsize=3,color=color,label=label)
    ax.plot([16,32,96],[data['pca'][str(w)] for w in [16,32,96]],'s--',color='.4',label='Earlier PCA (different fit support)')
    ax.set(xticks=[16,32,96],xlabel='Retrieval code width',ylabel='B15 (%)',title='MONET retrieval: capacity and shared-model tradeoff',ylim=(15,70));ax.legend(frameon=False,fontsize=9,loc='lower right')
    ax.text(.02,.97,'256 exposed queries / 16,384 references; 95% intervals\nLearned display B15 stays 3.88–4.66%; native display 44.51%',transform=ax.transAxes,va='top',fontsize=9)
    ax=axes[1,1];palette={'hard':'#227b54','soft':'#a76620','global':'#73499e'}
    for arm in ['hard','soft','global']:
        v=data['growth'][arm];ax.errorbar(v['old_drift'],v['mean'],yerr=[[v['mean']-v['ci'][0]],[v['ci'][1]-v['mean']]],fmt='o',capsize=4,color=palette[arm])
        offset=(10,0) if arm=='hard' else (-10,10) if arm=='soft' else (7,-12)
        ax.annotate(arm,(v['old_drift'],v['mean']),xytext=offset,textcoords='offset points',fontsize=10)
    ax.axvline(data['growth']['hard']['allowance'],color='.45',ls='--',lw=1);ax.axhline(.5,color='.6',ls=':',lw=1)
    ax.set(xlabel='Old-record p95 movement (native map units)',ylabel='New-record B15 gain over frozen insertion (pp)',title='Growth: old motion versus new-record recovery',xlim=(-.4,6),ylim=(-.5,10))
    ax.text(.02,.97,'128 old / 128 new fitted queries; 99.17% intervals\nDashed: registered drift allowance; dotted: useful gain',transform=ax.transAxes,va='top',fontsize=9)
    fig.suptitle('Basemap Design Space — completed initial rosters',fontsize=16)
    path=ROOT/'figures/screen-rosters-v3';fig.savefig(str(path)+'.png',dpi=180);fig.savefig(str(path)+'.svg');plt.close(fig)
    write(str(path)+'.data.json',dict(source_reports=r['reports'],data=data,scope='Fixed final checkpoints, one seed; all panels conditional on their stated populations.'))
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),artifacts={ext:bind(str(path)+'.'+ext) for ext in ['png','svg','data.json']},completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
