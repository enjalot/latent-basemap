"""Presentation-only repair of overlapping serving labels and a long caption."""
from .common import *
from .jobs import spec, enqueue
from .substrate import DATASETS
from .publication_v2 import NAMES, errorbar
import numpy as np
import sys, time

REG=ROOT/'registrations/figure-layout-v2.json'
OUT=ROOT/'reports/figure-layout-v2.json'


def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-figure-layout-v2',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
        data=bind(ROOT/'figures/round2-figure-data-v1.json'),
        observation='Visual inspection found overlapping serving-point labels and an overlong teacher caption.',
        scope='Presentation only: same data and intervals. Common legend replaces overlapping endpoint labels; '
              'complete serving bytes move to a readable adjacent table. Teacher captions wrap and row axes are shared. '
              'Original figures and publication remain immutable. No numerical reanalysis, fit or changed gate.',
        forecast=dict(cpu_wall=120,threads=2,host_gib=4,new_disk_gib=.02)))
    enqueue(spec('27d-figure-layout-v2',MODULE+'.figure_layout',['run'],threads=2,memory=4,seconds=120,disk=.02,
        outputs=[OUT],card='shared',experiment='BDS-R2-figure-layout-v2',registration=REG,
        sources=[__file__,Path(__file__).with_name('publication_v2.py'),Path(__file__).with_name('common.py')],
        category='closeout'),[dict(path=str(ROOT/'reports/continuation-publication-v1.json'),status='complete')])


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    from threadpoolctl import threadpool_limits
    started=time.monotonic();data=read(checked(read(REG)['data']));figures=[]
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    def save(fig,name):
        for ext in ['png','svg']:
            p=ROOT/'figures'/f'{name}.{ext}';fig.savefig(p,dpi=180);figures.append(bind(p))
        plt.close(fig)
    with threadpool_limits(limits=2):
        fig,ax=plt.subplots(2,3,figsize=(13,7.5),sharey='row')
        for j,ds in enumerate(DATASETS):
            d=data['teacher'][ds];v=d['oracle']
            values=[v['fitted']['local_teacher_minus_native'],v['fitted']['full_reference_teacher_minus_native'],
                    v['dev_idw']['local_teacher_minus_native'],v['dev_idw']['full_reference_teacher_minus_native']]
            errorbar(ax[0,j],values,['Fit/local','Fit/full','Dev/local','Dev/full']);ax[0,j].set_title(NAMES[ds])
            p=d['panels']['dev_queries--ref_heldout']['arms'];arms=['relational','frame','anchor','frame_anchor']
            errorbar(ax[1,j],[p[a]['0']['versus_frozen_parent']['recall'] for a in arms],['Relation','Frame','Anchor','Both'])
        ax[0,0].set_ylabel('Teacher − native B15 (pp)');ax[1,0].set_ylabel('Student − frozen parent B15 (pp)')
        fig.suptitle('Local teacher quality, global placement and pointwise transfer')
        fig.text(.03,.022,'Top: 512 fitted contexts / 128 development anchors; 95% conditional intervals. Source top15 and B15 match in all local/full contexts.\nBottom: 1,024 development queries vs 65,536 heldout references; 95% family intervals. Both reference populations remain in the numerical report.',fontsize=8)
        fig.tight_layout(rect=(0,.075,1,.95));save(fig,'teacher-transfer-v2')
        colors={'flat-fp32':'#666666','flat-sq8':'#2463a0','ivf32-sq8':'#e68a22','ivf128-sq8':'#368458'}
        labels={'flat-fp32':'Exhaustive FP32','flat-sq8':'Exhaustive SQ8','ivf32-sq8':'IVF SQ8 / 32 probes','ivf128-sq8':'IVF SQ8 / 128 probes'}
        fig,ax=plt.subplots(2,3,figsize=(13,7.5))
        for j,ds in enumerate(DATASETS):
            for row,width in enumerate([32,96]):
                cell=data['serving'][ds]['widths'][str(width)]
                for endpoint,cost in cell['balanced_cost'].items():
                    key='ivf-sq8' if endpoint.startswith('ivf') else endpoint
                    q=cell['probe128']['means'][1] if endpoint=='ivf128-sq8' else cell['initial']['results'][key]['means'][1]
                    ax[row,j].scatter(cost['p95_ms'],q*100,c=colors[endpoint],s=55,label=labels[endpoint])
                ax[row,j].set_xscale('log');ax[row,j].set_xlim(.65,13);ax[row,j].margins(y=.14)
                ax[row,j].xaxis.set_major_locator(FixedLocator([1,2,4,8]));ax[row,j].xaxis.set_minor_locator(NullLocator())
                ax[row,j].xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
                ax[row,j].set_xlabel('Warm index-search p95 (ms, log)');ax[row,j].set_ylabel(f'{width}D B250 recall (%)');ax[row,j].grid(alpha=.15)
            ax[0,j].set_title(NAMES[ds])
        handles,legend_labels=ax[0,0].get_legend_handles_labels();fig.legend(handles,legend_labels,loc='lower center',ncol=4,bbox_to_anchor=(.5,.035),fontsize=8)
        fig.suptitle('Compressed retrieval with unchanged display: measured quality and index latency')
        fig.text(.03,.012,'1,024 development queries vs 1M references. Timing: 64 queries × 3 passes, 4 threads, k=4096. Complete bytes and paired intervals are in the adjacent tables.',fontsize=8)
        fig.tight_layout(rect=(0,.105,1,.95));save(fig,'serving-tradeoffs-v2')
    lines=['# Round 2 figures','', '**Machine:** GSV',f'**Assets:** `gsv:{ROOT}`','',
        'These figures summarize the [question report](report.md), [full numerical results](results.md), '
        '[analytical diagnostics](diagnostics.md) and [bounded continuations](continuations.md). '
        'All numerical evidence and original plots remain unchanged. Teacher/serving v2 fixes presentation only.','']
    for title,stem in [('Teacher quality and transfer','teacher-transfer-v2'),
                       ('Coordinate fidelity and direct propagation targets','diagnostic-fidelity-v1'),
                       ('Propagation insertion and fitted feasibility','propagation-mechanisms-v1'),
                       ('Zero-move identity decomposition','propagation-id-atom-v1'),
                       ('Hard-anchored arrivals','anchored-growth-v1'),
                       ('Warmed growth memory and time','growth-balanced-cost-v1'),
                       ('Serving quality and latency','serving-tradeoffs-v2')]:
        lines += [f'## {title}','',f'![{title}]({ROOT}/figures/{stem}.png)','',f'[SVG]({ROOT}/figures/{stem}.svg)','']
    lines += ['| Dataset / width | Exhaustive FP32 MB | Exhaustive SQ8 MB | IVF SQ8 MB |','|---|---:|---:|---:|']
    for ds in DATASETS:
        for width in ['32','96']:
            c=data['serving'][ds]['widths'][width]['balanced_cost'];vals=[c[k]['complete_reference_and_query_model_bytes']/1e6 for k in ['flat-fp32','flat-sq8','ivf128-sq8']]
            lines.append(f'|{NAMES[ds]} / {width}|'+ '|'.join(f'{v:.1f}' for v in vals)+'|')
    lines += ['', 'Complete bundles include the native query model, index, IDs, PCA and native display cache. '
        'Index bytes are identical for 32 and 128 probes. Warm index timing excludes embedding, query projection, '
        'network and UI. All panels condition on their fixed rosters and fit/order instance.','']
    page=DOCS/'round2/figures.md';page.write_text('\n'.join(lines))
    immutable(OUT,dict(status='complete',experiment_id='BDS-R2-figure-layout-v2',registration=bind(REG),
        data=read(REG)['data'],figures=figures,page=bind(page),elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
