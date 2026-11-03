"""Auditable static figures from the complete saved M1 clean profiles."""
from pathlib import Path
import sys,time,traceback
from .durable_common import bind,checked,read,write


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic()
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        from threadpoolctl import threadpool_limits
        guard=threadpool_limits(1)
        records={k:read(v)['result'] for k,v in spec['results'].items()}
        def means(which,name):
            summary=read(checked(records[which]['profiles'][name]['summary']))['populations']['all']
            return [v['mean'] for v in summary['arrays']['recall']]
        rows=[]
        for label,arm in [('E-scale','E32-scale'),('E-radial','E32-radial'),('H-log','E16xH16'),('H-tangent','E16xH16')]:
            rows.append(dict(label=label,native_hidden=means('native','hidden-'+arm+'-common-E-top1'),
                actual_FP32_feature=means('feature','feature-'+label+'-actual-FP32-head-input-promoted-to-FP64'),
                actual_FP32_display=means('display','chart-'+label+'-u16384')))
        contrasts=records['uncertainty']['contrasts']
        data=dict(stages=rows,primary={k:dict(point=v['primary']['point'],interval99=v['primary']['interval99'],definition=v['definition']) for k,v in contrasts.items()},
            source_results={k:bind(v) for k,v in spec['results'].items()},budgets=[15,250,2000,100,1000,10000],scope='Original clean4096families/reference1M; same commonEeligibility for stages. All sixbudgets retained here; B15/B250 displayed. Descriptive stages are not extra discovery tests. Primary99%individual intervals conditionalonsavedfit, five-comparison nominalBonferroni95%family.')
        write(out/'retained/figure-data.json',data)
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
        colors=['#475569','#d97706','#0369a1','#7c3aed'];fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
        for j,ax in enumerate(axes):
            for row,color in zip(rows,colors):
                values=[row[key][j]*100 for key in ['native_hidden','actual_FP32_feature','actual_FP32_display']]
                ax.plot(range(3),values,marker='o',color=color,label=row['label'])
            ax.set_xticks(range(3),['Native hidden\n(common window)','Chart feature\n(actual FP32)','Displayed 3D\n(actual FP32)']);ax.set_ylabel('Source-neighbor recall (%)');ax.set_title('Inspection budget '+str([15,250][j]));ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.15)
        axes[0].legend(frameon=False);fig.suptitle('M1: information through the display pipeline\nSame clean queries, references and common E windows',fontsize=12)
        figures={}
        for extension in ('png','svg'):
            p=out/'retained'/('M1-stage-quality.'+extension);fig.savefig(p,dpi=180);figures[p.name]=bind(p)
        plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
        groups=[(['H-log-vs-E-scale','H-log-vs-E-radial','H-log-vs-H-tangent'],.5,'B15 difference (percentage points)'),(['H-router-vs-E-scale','H-router-vs-E-radial'],10.,'Relative excluded-mass gain (%)')]
        for ax,(names,margin,label) in zip(axes,groups):
            for i,name in enumerate(names):
                value=contrasts[name]['primary'];point=value['point']*100;lo,hi=[v*100 for v in value['interval99']]
                ax.errorbar(point,i,xerr=[[point-lo],[hi-point]],fmt='o',color='#0369a1',capsize=4)
            ax.axvline(0,color='#64748b',linewidth=1);ax.axvline(margin,color='#d97706',linestyle='--',label='Planning margin');ax.set_yticks(range(len(names)),[n.replace('-vs-',' − ').replace('H-router','H router') for n in names]);ax.invert_yaxis();ax.set_xlabel(label);ax.grid(axis='x',alpha=.15);ax.legend(frameon=False,loc='lower right')
        fig.suptitle('M1: the five registered primary comparisons\n99% intervals; routing payload matching also fails',fontsize=12)
        for extension in ('png','svg'):
            p=out/'retained'/('M1-primary-intervals.'+extension);fig.savefig(p,dpi=180);figures[p.name]=bind(p)
        plt.close(fig)
        write(out/'result.json',dict(status='complete',result=dict(figures=figures,data=bind(out/'retained/figure-data.json'),scientific=spec['scientific'],scope=data['scope']),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
