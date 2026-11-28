"""Portable result tables and publication-style figures from retained evidence."""
from __future__ import annotations
import csv
import sys
import numpy as np
from .common import *

DATASETS=('openalex-denseon','monet-dino-pca768')
NAMES={'openalex-denseon':'OpenAlex','monet-dino-pca768':'DINO PCA'}
OUT=ROOT/'delivery'

def dump_csv(name,rows):
    assert rows;keys=list(dict.fromkeys(k for r in rows for k in r))
    p=OUT/'tables'/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    return bind(p)

def walk_comparisons(x):
    if isinstance(x,dict):
        if 'candidate_key' in x and 'control_key' in x and 'budgets' in x:yield x
        else:
            for child in x.values():yield from walk_comparisons(child)
    elif isinstance(x,list):
        for child in x:yield from walk_comparisons(child)

def collect():
    OUT.mkdir(exist_ok=True);absolute=[];comparisons=[];cohorts=[];models=[];views=[];sources=[]
    output_jobs={}
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        receipt=read(p)
        if receipt['status']=='complete':
            for output in receipt['expected_outputs']:output_jobs[output]=receipt
    for sp in sorted((ROOT/'scores').glob('*/z*/*/summary.json')):
        s=read(sp);assert s['status']=='complete';key=sp.parents[2].name;z=int(sp.parents[1].name[1:]);panel=sp.parent.name
        ds=next(d for d in DATASETS if key.startswith(d+'-'));fit=read(ROOT/'fits'/key/'fit_receipt.json');binding=fit['binding']
        for budget,v in s['score']['budgets'].items():
            absolute.append(dict(dataset=ds,training_rows=binding['train_rows'],dimensions=binding['dimension'],model=key,
                arm=binding.get('arm','parent'),level=z,panel=panel,query_role=s.get('query_role','dev_queries'),
                query_count=s['query_count'],budget=budget,recall_percent=100*v['mean_recall'],
                p05_recall_percent=100*v['p05_recall'],p50_recall_percent=100*v['p50_recall'],p95_recall_percent=100*v['p95_recall'],
                mean_coverage_percent=100*s['score']['mean_coverage'],score_path=str(sp)))
        sources.append(bind(sp))
    paths=list((ROOT/'comparisons').glob('*/*.json'))
    for name in ('small65k-mechanism-readout-v1.json','small65k-feature-reuse-readout-v1.json','coordinate-teacher-readout-v1.json','coordinate-teacher262-readout-v1.json','coordinate-insertion-control-readout-v1.json','openalex-parent-dimension-contrast-v1.json'):
        paths.append(ROOT/'reports'/name)
    all_comparisons=[]
    for p in paths:
        v=read(p);sources.append(bind(p));all_comparisons.extend(walk_comparisons(v))
    for v in all_comparisons:
        common=dict(dataset=v['dataset'],training_rows=v['training_rows'],panel=v['panel'],candidate=v['candidate_key'],
            control=v['control_key'],candidate_level=v['candidate_level'],control_level=v['control_level'],families=v['family_count'])
        for budget,b in v['budgets'].items():
            comparisons.append(dict(**common,budget=budget,candidate_percent=b['candidate']*100,control_percent=b['control']*100,
                difference_pp=b['difference']*100,ci95_low_pp=b['ci95'][0]*100,ci95_high_pp=b['ci95'][1]*100))
        for c in v['cohorts']:
            cohorts.append(dict(**common,field=c['field'],cohort=c['label'],queries=c['queries'],cohort_families=c['families'],
                supported=c['supported'],b250_difference_pp=c['b250_difference']*100,
                ci95_low_pp=c.get('ci95',[None,None])[0]*100 if c['supported'] else None,
                ci95_high_pp=c.get('ci95',[None,None])[1]*100 if c['supported'] else None))
    for p in sorted((ROOT/'fits').glob('*/fit_receipt.json')):
        f=read(p);b=f['binding'];review=ROOT/'reports'/f'{p.parent.name}-fit-review-v1.json';rv=read(review) if review.exists() else {}
        sources.append(bind(p))
        job=output_jobs[str(p)]
        sunk=read(b['parent_fit']['path'])['fit_seconds'] if f.get('parent_training_reused') else 0
        models.append(dict(model=p.parent.name,training_rows=b['train_rows'],dimensions=b['dimension'],arm=b.get('arm','parent'),
            adapter_seed=b.get('seed',42),fit_seconds=f.get('fit_seconds',0),worker_elapsed_seconds=f.get('elapsed_seconds'),
            new_GPU_job_seconds=job['gpu_stage_seconds'],new_CPU_seconds=job['cpu_seconds'],sunk_reused_parent_fit_seconds=sunk,
            actual_updates=f.get('actual_updates',f.get('realized_updates',0)),positive_pairs=f.get('positive_pairs'),
            positive_training_rows_touched=f.get('positive_training_rows_touched'),trainable_residual_parameters=f.get('residual_parameter_count',f.get('trainable_parameters')),
            reused_parent=f.get('parent_training_reused',False),canary=b.get('canary',False),teacher=f.get('teacher_only',False),
            latency_z2_parent_ratio=rv.get('latency',{}).get('2',{}).get('parent_ratio'),latency_z3_parent_ratio=rv.get('latency',{}).get('3',{}).get('parent_ratio'),
            fit_path=str(p),model_path=f['model_path']))
    for p in sorted((ROOT/'views').glob('*/z*/*/summary.json')):
        v=read(p);key=p.parents[2].name;z=int(p.parents[1].name[1:]);panel=p.parent.name
        sources.append(bind(p))
        for policy,a in v['panels'].items():
            for j,budget in enumerate(('B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct')):
                views.append(dict(model=key,level=z,panel=panel,policy=policy,budget=budget,
                    coverage_percent=100*a['mean_coverage'],recalled_percent=100*a['mean_recall'][j],
                    excluded_percent=100*a['mean_excluded_truth'],eligible_missed_percent=100*a['mean_eligible_truth_missed'][j],
                    mean_eligible_references=a['mean_eligible_count'],coverage_p05_percent=100*a['coverage_quantiles'][1],view_path=str(p)))
    occupancy=[];context=[]
    for p in sorted((ROOT/'reports').glob('*-geometry-v1.json')):
        g=read(p);sources.append(bind(p))
        for row in g['results']:
            base=dict(dataset=g['dataset'],dimensions=g['dimensions'],panel=row['panel'],level=row['level'])
            occupancy.append(dict(**base,occupied_training_cells=row['occupied_training_cells'],occupied_reference_cells=row['occupied_reference_cells'],
                training_cell_min=row['training_cell_count_quantiles'][0],training_cell_median=row['training_cell_count_quantiles'][2],training_cell_max=row['training_cell_count_quantiles'][-1],
                reference_cell_min=row['reference_cell_count_quantiles'][0],reference_cell_median=row['reference_cell_count_quantiles'][2],reference_cell_max=row['reference_cell_count_quantiles'][-1],
                query_weighted_reference_cell_median=row['query_weighted_reference_occupancy_quantiles'][2],
                ghost_global_fraction_of_expected_negative_weight=row['interaction_weight_accounting']['ghost']['global_negative_fraction_of_expected_negative_weight']))
            for model in row['models']:
                for eligibility,v in model['context_recovery'].items():
                    for j,budget in enumerate(('B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct')):
                        context.append(dict(**base,arm=model['arm'],source_context=eligibility,budget=budget,
                            source_truth_fraction=v['source_truth_mass_fraction'],**v['budgets'][j]))
    files=[dump_csv('absolute-scores.csv',absolute),dump_csv('paired-effects.csv',comparisons),dump_csv('cohorts.csv',cohorts),
        dump_csv('models-and-costs.csv',models),dump_csv('viewport-coverage.csv',views)]
    files.extend([dump_csv('occupancy.csv',occupancy),dump_csv('cross-owner-recovery.csv',context)])
    write(OUT/'evidence.json',dict(status='complete',absolute_scores=absolute,paired_comparisons=all_comparisons,
        models=models,viewport_scores=views,evidence_bindings=sources,tables=files,created_utc=now(),
        intervals='paired query-family development intervals; not fresh confirmation; 262K repeats share a frozen parent and grid'))
    return absolute,all_comparisons,views

def figures(absolute,comparisons,views):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'bold','axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True,'svg.fonttype':'none'})
    folder=OUT/'figures';folder.mkdir(exist_ok=True);outputs=[]
    def save(fig,name):
        for ext in ('png','svg'):
            p=folder/f'{name}.{ext}';fig.savefig(p,dpi=180,bbox_inches='tight',facecolor='white');outputs.append(bind(p))
        plt.close(fig)
    def value(ds,n,d,arm,z,panel,budget):
        rows=[r for r in absolute if r['dataset']==ds and r['training_rows']==n and r['dimensions']==d and r['arm']==arm and r['level']==z and r['panel']==panel and r['budget']==budget]
        assert len(rows)==1,(ds,n,d,arm,z,panel,budget,len(rows));return rows[0]['recall_percent']
    def compare(ds,n,d,z,panel,seed=42):
        return read(ROOT/'comparisons'/f'{ds}-{n}-N{d}-s{seed}'/f'{panel}.json')['levels'][z-2]['candidate_vs_control']
    series=[('parent',0,'Parent','#555555','-'),('tile_only',2,'Tile only, middle','#2471a3','--'),('tile_only',3,'Tile only, fine','#2471a3','-'),('ghost',2,'Ghost, middle','#d97706','--'),('ghost',3,'Ghost, fine','#d97706','-')]
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for row,ds in enumerate(DATASETS):
        for col,budget in enumerate(('B15','B250','B2000')):
            ax=axes[row,col]
            for arm,z,label,color,style in series:
                y=[value(ds,2000000,2,arm,z,f'projection-{n}',budget) for n in (1000000,2000000,4000000,8000000)]
                ax.plot([1,2,4,8],y,label=label,color=color,linestyle=style,marker='o',ms=3)
                ax.plot([10],[value(ds,2000000,2,arm,z,'mixed-10000000',budget)],color=color,marker='s',ms=4)
            ax.set_title(f'{NAMES[ds]} · {budget}');ax.set_xticks([1,2,4,8,10],['1','2','4','8','10 mixed']);ax.set_xlim(.5,10.7)
            ax.set_ylabel('Source neighbors recovered (%)');ax.set_xlabel('Reference population (millions)');ax.set_ylim(bottom=0)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=5,frameon=False)
    fig.suptitle('Fixed 2M models across increasing reference populations\n4,096 development queries; 10M = 2M fitted + 8M unseen',fontsize=14)
    save(fig,'large-density')
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for row,ds in enumerate(DATASETS):
        for col,(budget,title) in enumerate(zip(('fraction_0.01pct','fraction_0.1pct','fraction_1pct'),('0.01% of population','0.1% of population','1% of population'))):
            ax=axes[row,col]
            for arm,z,label,color,style in series:
                y=[value(ds,2000000,2,arm,z,f'projection-{n}',budget) for n in (1000000,2000000,4000000,8000000)]
                ax.plot([1,2,4,8],y,label=label,color=color,linestyle=style,marker='o',ms=3)
                ax.plot([10],[value(ds,2000000,2,arm,z,'mixed-10000000',budget)],color=color,marker='s',ms=4)
            ax.set_title(f'{NAMES[ds]} · {title}');ax.set_xticks([1,2,4,8,10],['1','2','4','8','10 mixed']);ax.set_xlim(.5,10.7)
            ax.set_ylabel('Source neighbors recovered (%)');ax.set_xlabel('Reference population (millions)');ax.set_ylim(0,100)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=5,frameon=False)
    fig.suptitle('Proportional candidate budgets across reference populations\nThe candidate budget grows with population; these are different endpoints from B15/B250/B2000',fontsize=14)
    save(fig,'proportional-density')
    entries=[(ds,panel,z) for ds in DATASETS for panel in ('projection-8000000','mixed-10000000') for z in (2,3)]
    fig,axes=plt.subplots(1,3,figsize=(12,5.5),sharey=True,layout='constrained')
    for ax,budget in zip(axes,('B15','B250','B2000')):
        for y,(ds,panel,z) in enumerate(entries):
            b=compare(ds,2000000,2,z,panel)['budgets'][budget];mid=b['difference']*100;low,high=np.array(b['ci95'])*100
            ax.errorbar(mid,y,xerr=[[mid-low],[high-mid]],fmt='o' if z==2 else 's',color='#2471a3' if ds==DATASETS[0] else '#d97706',capsize=3)
        ax.axvline(0,color='black',lw=.8);ax.set_title(budget);ax.set_xlabel('Ghost − tile only (percentage points)')
    axes[0].set_yticks(range(len(entries)),[f"{NAMES[ds]} · {'8M unseen' if panel.startswith('projection') else '10M mixed'} · {'middle' if z==2 else 'fine'}" for ds,panel,z in entries]);axes[0].invert_yaxis()
    fig.suptitle('Matched 2M adaptation effects with paired 95% family intervals',fontsize=14);save(fig,'large-paired-effects')
    fig,axes=plt.subplots(1,2,figsize=(12,6),layout='constrained')
    entries=[(ds,z,cohort) for ds in DATASETS for z in (2,3) for cohort in ('boundary','interior')]
    for y,(ds,z,cohort) in enumerate(entries):
        c=next(c for c in compare(ds,2000000,2,z,'projection-8000000')['cohorts'] if c['field']=='boundary_5pct' and c['label']==cohort)
        mid=c['b250_difference']*100;low,high=np.array(c['ci95'])*100
        axes[0].errorbar(mid,y,xerr=[[mid-low],[high-mid]],fmt='o' if cohort=='boundary' else 's',color='#2471a3' if ds==DATASETS[0] else '#d97706',capsize=3)
    axes[0].set_yticks(range(len(entries)),[f'{NAMES[d]} z{z} · {c}' for d,z,c in entries]);axes[0].invert_yaxis();axes[0].axvline(0,color='black',lw=.8)
    axes[0].set_title('Boundary and interior queries at 8M');axes[0].set_xlabel('Ghost − tile only B250 (percentage points)')
    for ds,color in zip(DATASETS,('#2471a3','#d97706')):
        geometry=read(ROOT/'reports'/f'{ds}-2000000-N2-geometry-v1.json')
        for panel,style,label in [('projection-8000000','-','8M unseen'),('mixed-10000000','--','10M mixed')]:
            v=next(v for v in geometry['results'] if v['level']==3 and v['panel']==panel)
            axes[1].plot([0,25,50,75,95,100],v['reference_cell_count_quantiles'],color=color,ls=style,marker='o',ms=3,label=f'{NAMES[ds]} · {label}')
    axes[1].set_yscale('log');axes[1].set_xlabel('Occupied fine-cell population percentile');axes[1].set_ylabel('References in a cell');axes[1].set_title('Fine cells have unequal populations');axes[1].legend(frameon=False)
    fig.suptitle('Boundary tradeoffs and fixed-grid occupancy',fontsize=14);save(fig,'boundary-and-occupancy')
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,ds in enumerate(DATASETS):
        for j,panel in enumerate(('projection-8000000','mixed-10000000')):
            ax=axes[i,j];labels=[];recalled=[];missed=[];excluded=[]
            for z in (2,3):
                key=f'{ds}-2000000-N2-ghost-s42'
                for policy,label in [('own_tile','Own'),('neighbor_tiles','Neighbors'),('all','Global')]:
                    labels.append(f'{label}\nz{z}')
                    if policy=='all':
                        rec=value(ds,2000000,2,'ghost',z,panel,'B250');recalled.append(rec);missed.append(100-rec);excluded.append(0)
                    else:
                        v=next(v for v in views if v['model']==key and v['level']==z and v['panel']==panel and v['policy']==policy and v['budget']=='B250')
                        recalled.append(v['recalled_percent']);missed.append(v['eligible_missed_percent']);excluded.append(v['excluded_percent'])
            x=np.arange(6);ax.bar(x,recalled,color='#2b8c6b',label='Recovered in 250');ax.bar(x,missed,bottom=recalled,color='#d4aa63',label='Eligible but missed')
            ax.bar(x,excluded,bottom=np.array(recalled)+missed,color='#b44851',label='Excluded by view')
            ax.set_xticks(x,labels);ax.set_ylim(0,100);ax.set_ylabel('Share of unrestricted source truth (%)');ax.set_title(f"{NAMES[ds]} · {'8M unseen' if j==0 else '10M mixed'}")
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=3,frameon=False)
    fig.suptitle('Viewport coverage and ranking loss are different\nGhost models; neighbors means the 3 × 3 owner-cell stencil',fontsize=14);save(fig,'coverage-and-ranking')
    fig,axes=plt.subplots(1,2,figsize=(10,5),sharey=True,layout='constrained')
    entries=[(ds,seed) for ds in DATASETS for seed in (42,43)]
    for ax,budget,z,target in zip(axes,('B15','B250'),(3,2),(1,2)):
        for y,(ds,seed) in enumerate(entries):
            b=compare(ds,262144,2,z,'heldout-262144',seed)['budgets'][budget];mid=b['difference']*100;low,high=np.array(b['ci95'])*100
            ax.errorbar(mid,y,xerr=[[mid-low],[high-mid]],fmt='o',color='#2471a3' if ds==DATASETS[0] else '#d97706',capsize=3)
        ax.axvline(0,color='black',lw=.8);ax.axvline(target,color='#777777',ls=':',label=f'{target} pp target')
        ax.set_title(f'{budget} · {"fine" if z==3 else "middle"}');ax.set_xlabel('Ghost − tile only (percentage points)');ax.legend(frameon=False)
    axes[0].set_yticks(range(4),[f'{NAMES[d]} · adapter seed {s}' for d,s in entries]);axes[0].invert_yaxis()
    fig.suptitle('262K development replication with a fixed parent and grid',fontsize=14);save(fig,'intermediate-seeds')
    arms=[('unconstrained','Free residual'),('tile_only','Tile residual'),('ghost','Ghost residual'),('reuse_ghost','Feature-reuse ghost'),
        ('static_fine','Static fine'),('unconditioned','No level code'),('flat_continuation','Flat continuation'),
        ('teacher_unconstrained','Free coordinates'),('teacher_tile_only','Tile coordinates'),('teacher_ghost','Ghost coordinates')]
    fig,axes=plt.subplots(2,2,figsize=(12,10),layout='constrained')
    for i,ds in enumerate(DATASETS):
        for j,budget in enumerate(('B15','B250')):
            ax=axes[i,j];parent=value(ds,65536,2,'parent',0,'heldout-65536',budget)
            for y,(arm,label) in enumerate(arms):
                z=0 if arm=='flat_continuation' else 3
                delta=value(ds,65536,2,arm,z,'heldout-65536',budget)-parent
                ax.barh(y,delta,color='#2471a3' if arm.startswith('teacher_') else '#d97706')
            ax.set_yticks(range(len(arms)),[label for _,label in arms]);ax.invert_yaxis();ax.axvline(0,color='black',lw=.8)
            ax.set_title(f'{NAMES[ds]} · {budget}');ax.set_xlabel('Difference from 65K parent (percentage points)')
    fig.suptitle('65K fine-level diagnosis on unseen points\nBlue: coordinate optimization plus insertion; orange: neural models',fontsize=14);save(fig,'small-mechanisms-and-teachers')
    fig,axes=plt.subplots(1,3,figsize=(12,5),sharey=True,layout='constrained')
    dimension=read(ROOT/'reports/openalex-parent-dimension-contrast-v1.json')['comparisons']
    entries=[r for r in dimension if r['training_rows']==2000000]
    for ax,budget in zip(axes,('B15','B250','B2000')):
        for y,r in enumerate(entries):
            b=r['budgets'][budget];mid=b['difference']*100;low,high=np.array(b['ci95'])*100
            ax.errorbar(mid,y,xerr=[[mid-low],[high-mid]],fmt='o',color='#2471a3',capsize=3)
        ax.axvline(0,color='black',lw=.8);ax.set_title(budget);ax.set_xlabel('3D parent − 2D parent (percentage points)')
    axes[0].set_yticks(range(len(entries)),['Fixed 1M unseen','8M unseen','10M mixed']);axes[0].invert_yaxis()
    fig.suptitle('OpenAlex dimension benefit is separate from the zoom residual\nAccepted common-recipe 2M parents, one paired seed',fontsize=14);save(fig,'parent-dimension')
    fig,axes=plt.subplots(1,3,figsize=(12,5),sharey=True,layout='constrained')
    entries=[(panel,z) for panel in ('heldout-1000000','projection-8000000','mixed-10000000') for z in (2,3)]
    for ax,budget in zip(axes,('B15','B250','B2000')):
        for y,(panel,z) in enumerate(entries):
            b=compare('openalex-denseon',2000000,3,z,panel)['budgets'][budget]
            mid=b['difference']*100;low,high=np.array(b['ci95'])*100
            ax.errorbar(mid,y,xerr=[[mid-low],[high-mid]],fmt='o' if z==2 else 's',color='#2471a3',capsize=3)
        ax.axvline(0,color='black',lw=.8);ax.set_title(budget);ax.set_xlabel('Ghost − voxel only (percentage points)')
    panel_labels={'heldout-1000000':'Fixed 1M unseen','projection-8000000':'8M unseen','mixed-10000000':'10M mixed'}
    axes[0].set_yticks(range(len(entries)),[f'{panel_labels[p]} · {"middle" if z==2 else "fine"}' for p,z in entries]);axes[0].invert_yaxis()
    fig.suptitle('Matched 2M voxel adaptation on OpenAlex\n3D outputs; paired 95% query-family development intervals',fontsize=14);save(fig,'voxel-effects')
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for i,ds in enumerate(DATASETS):
        for j,(budget,z) in enumerate((('B15',3),('B250',2))):
            ax=axes[i,j]
            for arm,color,label,offset in [('tile_only','#2471a3','Tile coordinates',-.035),('ghost','#d97706','Ghost coordinates',.035)]:
                for x,n in enumerate((65536,262144)):
                    key=f'{ds}-{n}-N2-teacher_{arm}-s42';control=f'{ds}-{n}-N2-s42-parent'
                    matches=[c for c in comparisons if c['candidate_key']==key and c['control_key']==control and c['candidate_level']==z]
                    assert len(matches)==1,(key,z,len(matches));b=matches[0]['budgets'][budget]
                    mid=b['difference']*100;low,high=np.array(b['ci95'])*100
                    ax.errorbar(x+offset,mid,yerr=[[mid-low],[high-mid]],fmt='o',color=color,capsize=4,label=label if x==0 else None)
            ax.axhline(0,color='black',lw=.8);ax.set_xticks([0,1],['65K / 65K','262K / 262K']);ax.set_xlim(-.3,1.3)
            ax.set_xlabel('Training / unseen reference rows');ax.set_ylabel('Gain over matched parent (pp)')
            ax.set_title(f'{NAMES[ds]} · {budget} · {"fine" if z==3 else "middle"}');ax.legend(frameon=False)
    fig.suptitle('Fixed-tile coordinate optimization: bounded 262K replication\n65K uses 1,024 development families; 262K uses 4,096. Source-anchor insertion is separate from neural inference.',fontsize=13)
    save(fig,'coordinate-replication')
    fig,axes=plt.subplots(1,3,figsize=(12,6),sharey=True,layout='constrained')
    ablation=read(ROOT/'reports/coordinate-insertion-control-readout-v1.json')['coordinate_learning_comparisons']
    for ax,budget in zip(axes,('B15','B250','B2000')):
        for y,r in enumerate(ablation):
            b=r['budgets'][budget];mid=b['difference']*100;low,high=np.array(b['ci95'])*100
            ax.errorbar(mid,y,xerr=[[mid-low],[high-mid]],fmt='o' if r['candidate_level']==2 else 's',
                color='#2471a3' if r['dataset']==DATASETS[0] else '#d97706',capsize=3)
        ax.axvline(0,color='black',lw=.8);ax.set_title(budget);ax.set_xlabel('Trained − unchanged training coordinates (pp)')
    labels=[f"{NAMES[r['dataset']]} · {'ghost' if 'teacher_ghost' in r['candidate_key'] else 'tile'} · z{r['candidate_level']}" for r in ablation]
    axes[0].set_yticks(range(len(ablation)),labels);axes[0].invert_yaxis()
    fig.suptitle('Does learning training coordinates help beyond insertion alone?\n65K; both sides use identical source anchors, fixed owners and iterative insertion',fontsize=14)
    save(fig,'insertion-control')
    return outputs

def run(mode='final'):
    global OUT
    assert mode in ('final','preview')
    if mode=='preview':OUT=ROOT/'delivery-preview'
    absolute,comparisons,views=collect();plots=figures(absolute,comparisons,views)
    write(OUT/'artifacts.json',dict(status='preview' if mode=='preview' else 'complete',evidence=bind(OUT/'evidence.json'),figures=plots,
        tables=read(OUT/'evidence.json')['tables'],created_utc=now(),
        scope='Visual review only; parent/control viewport tables may be incomplete.' if mode=='preview' else 'Complete registered result tables and figures.'))
    print('Delivery tables and figures complete',len(absolute),'budget rows',len(comparisons),'paired comparisons')

if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'final')
