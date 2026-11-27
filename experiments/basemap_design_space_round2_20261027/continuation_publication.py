"""Publish the bounded identity-atom and warmed growth-cost continuations."""
from .common import *
from .jobs import spec, enqueue
from .substrate import DATASETS
import numpy as np
import sys, time

REG=ROOT/'registrations/continuation-publication-v1.json'
OUT=ROOT/'reports/continuation-publication-v1.json'
NAMES={'openalex-denseon':'OpenAlex','jina-fineweb-en':'FineWeb','monet-dino-full':'MONET / full DINO'}


def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-continuation-publication-v1',
        created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
        scope='Read-only figures and tables for the identity-atom and balanced growth-cost continuations. '
              'No fit, changed gate or outcome selection. Each dataset and both original propagation times retained.',
        forecast=dict(cpu_wall=180,threads=2,host_gib=4,new_disk_gib=.02),
        stopping='Missing continuation outputs block this publication; do not silently omit a dataset.'))
    deps=[dict(path=str(ROOT/'reports'/f'{kind}-{ds}.json'),status='complete')
          for kind in ['propagation-id-atom','growth-balanced-cost'] for ds in DATASETS]
    enqueue(spec('27c-continuation-publication-v1',MODULE+'.continuation_publication',['run'],
        threads=2,memory=4,seconds=180,disk=.02,outputs=[OUT],card='shared',
        experiment='BDS-R2-continuation-publication-v1',registration=REG,
        sources=[__file__,Path(__file__).with_name('common.py')],category='closeout'),deps)


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from threadpoolctl import threadpool_limits
    started=time.monotonic();figures=[];data={}
    for ds in DATASETS:
        data[ds]=dict(identity=read(ROOT/'reports'/f'propagation-id-atom-{ds}.json'),
            original=read(ROOT/'reports'/f'propagation-target-profile-{ds}.json'),
            cost=read(ROOT/'reports'/f'growth-balanced-cost-{ds}.json'))
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    def save(fig,name):
        for ext in ['png','svg']:
            path=ROOT/'figures'/f'{name}.{ext}';fig.savefig(path,dpi=180);figures.append(bind(path))
        plt.close(fig)
    with threadpool_limits(limits=2):
        fig,axes=plt.subplots(1,3,figsize=(12,4.5))
        for ax,ds in zip(axes,DATASETS):
            d=data[ds];old=d['original'];new=d['identity']
            curves=[('Native',old['native_profile'],'#666666','-'),
                    ('t1',old['profiles']['raw_t1'],'#b94040',':'),
                    ('t1, zero-move removed',new['profiles']['1'],'#b94040','-'),
                    ('t16',old['profiles']['raw_t16'],'#2463a0',':'),
                    ('t16, zero-move removed',new['profiles']['16'],'#2463a0','-')]
            for label,p,color,style in curves:
                ax.plot(np.arange(3),np.array(p['means'][:3])*100,label=label,color=color,ls=style,marker='o',ms=4)
            ax.set_xticks([0,1,2],['15','250','2,000']);ax.set_ylim(0,100);ax.set_title(NAMES[ds])
            ax.set_xlabel('Candidate budget');ax.set_ylabel('Source top-15 recovered (%)');ax.grid(alpha=.15)
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8)
        fig.suptitle('A known arbitrary-ID atom can change propagation retrieval')
        fig.tight_layout(rect=(0,.14,1,.92));save(fig,'propagation-id-atom-v1')
        fig,axes=plt.subplots(2,3,figsize=(12,6))
        for j,ds in enumerate(DATASETS):
            d=data[ds]['cost'];values=np.array(d['median_ratio_vs_dense']);ci=np.asarray(d['ratio_ci95']);labels=['Compact where','Dense mask','Compact concat']
            axes[0,j].errorbar(range(3),values,yerr=np.vstack((values-ci[0],ci[1]-values)),fmt='o',capsize=4)
            axes[0,j].axhline(1,c='0.5',ls='--',lw=.8);axes[0,j].set_ylabel('Update-time ratio vs dense');axes[0,j].set_title(NAMES[ds])
            sizes=[d['memory'][method][0] for method in d['methods']]
            param=np.array([v['parameter_bytes']+v['gradient_bytes']+v['optimizer_bytes'] for v in sizes])/1e6
            peak=np.array([max(x['allocated_gpu_increment_peak_bytes'] for x in d['memory'][method]) for method in d['methods']])/1e6
            axes[1,j].bar(np.arange(3)-.18,param,.36,label='Parameters + gradients + Adam')
            axes[1,j].bar(np.arange(3)+.18,peak,.36,label='Peak allocated increment');axes[1,j].set_ylabel('MB')
            for row in range(2):axes[row,j].set_xticks(range(3),labels,rotation=15,ha='right')
        axes[1,0].legend(fontsize=7);fig.suptitle('Compact optimizer state and update time are separate costs')
        fig.text(.02,.01,'12 balanced paired blocks × 256 updates; 95% temporal-block bootstrap intervals. Identical events/state; one GPU. Common source/graph caches excluded from allocation increments.',fontsize=8)
        fig.tight_layout(rect=(0,.05,1,.94));save(fig,'growth-balanced-cost-v1')
    lines=['# Bounded mechanism continuations','', '**Machine:** GSV',f'**Assets:** `gsv:{ROOT}`','',
        '## Does the zero-move ID atom spoil short-time propagation?','',
        'The lazy operator retains `2^-t` of the original stable-ID one-hot group. Removing exactly '
        'that component is an analytical target intervention. It leaves return paths and the remaining '
        '128-group approximation in place; it does not refit any graph, calibration or student.','',
        f'![Propagation identity decomposition]({ROOT}/figures/propagation-id-atom-v1.png)','',
        '| Dataset / time | Same hash in original top15 | Same hash in source top15 | Same hash after removal | B15 before → after | B250 before → after | B2000 before → after |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for ds in DATASETS:
        for t in ['1','16']:
            r=data[ds]['identity']['diagnostics'][t];old=data[ds]['original']['profiles']['raw_t'+t]['means'];new=data[ds]['identity']['profiles'][t]['means']
            cells=[f'{NAMES[ds]} / {t}',f'{100*r["original_top15_same_hash_fraction"]:.2f}%',
                f'{100*r["source_top15_same_hash_fraction"]:.2f}%',f'{100*r["removed_atom_top15_same_hash_fraction"]:.2f}%']
            cells += [f'{old[k]:.4f} → {new[k]:.4f}' for k in range(3)];lines.append('|'+ '|'.join(cells)+'|')
    lines += ['', 'All 256 queries are historically fitted rows against 65,536 training references. '
        'Paired row-bootstrap intervals, zero/inverse tails, source excess, density, complete ties '
        'and fixed-pair strata are retained in the evidence. Counterfactual prevalence with the '
        'original offset is reported; no new target is asserted to be calibrated.','']
    for ds in DATASETS:lines.append(f'- [{NAMES[ds]} identity evidence]({ROOT}/reports/propagation-id-atom-{ds}.json)')
    lines += ['', '## Does compact growth state also run faster?','',
        f'![Balanced growth cost]({ROOT}/figures/growth-balanced-cost-v1.png)','',
        '| Dataset / implementation | Median 256-update seconds | Ratio vs dense (95% interval) | Parameters + gradients + Adam MB | Peak allocation increment MB |',
        '|---|---:|---:|---:|---:|']
    for ds in DATASETS:
        c=data[ds]['cost']
        for i,method in enumerate(c['methods']):
            v=c['memory'][method][0];size=sum(v[k] for k in ['parameter_bytes','gradient_bytes','optimizer_bytes'])/1e6
            peak=max(v['allocated_gpu_increment_peak_bytes'] for v in c['memory'][method])/1e6
            lines.append(f'|{NAMES[ds]} / {method}|{c["median_256_update_seconds"][i]:.4f}|'
                f'{c["median_ratio_vs_dense"][i]:.3f} [{c["ratio_ci95"][0][i]:.3f}, {c["ratio_ci95"][1][i]:.3f}]|{size:.2f}|{peak:.2f}|')
    lines += ['', 'The concat prototype is qualified for numerical parity on these fixed blocks. '
        'It has not replaced or rescored a production map. Timing includes sampling and updates; '
        'source loading, graph construction, checkpointing and scoring stay in the original job '
        'receipts. Intervals describe temporal blocks on this workload, not hardware or fit-seed variation.','']
    for ds in DATASETS:lines.append(f'- [{NAMES[ds]} cost evidence]({ROOT}/reports/growth-balanced-cost-{ds}.json)')
    page=DOCS/'round2/continuations.md';page.write_text('\n'.join(lines)+'\n')
    dp=ROOT/'figures/continuation-figure-data-v1.json';immutable(dp,data)
    immutable(OUT,dict(status='complete',experiment_id='BDS-R2-continuation-publication-v1',
        registration=bind(REG),figures=figures,page=bind(page),data=bind(dp),
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
