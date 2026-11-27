"""Readable analytical diagnostics and reproducible fidelity figure."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS
import numpy as np
import sys,time
REG=ROOT/'registrations/diagnostic-publication-v1.json'
OUT=ROOT/'reports/diagnostic-publication-v1.json'
NAMES={'openalex-denseon':'OpenAlex','jina-fineweb-en':'FineWeb','monet-dino-full':'MONET / full DINO'}


def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-diagnostic-publication-v1',created_utc=now(),source=bind(__file__),role='Publish all three existing analytical profile completions with exact target/fit scope. No new experiment, fit, gate or selection.',forecast=dict(cpu_wall=180,threads=2,host_gib=4,new_disk_gib=.02)))
    deps=[dict(path=str(ROOT/'reports'/f'{kind}-{ds}.json'),status='complete') for ds in DATASETS for kind in ['teacher-coordinate-oracle','objective-audit','propagation-target-profile']]
    enqueue(spec('27b-diagnostic-publication-v1',MODULE+'.diagnostic_publication',['run'],threads=2,memory=4,seconds=180,disk=.02,outputs=[OUT],card='shared',experiment='BDS-R2-diagnostic-publication-v1',registration=REG,sources=[__file__,Path(__file__).with_name('common.py')],category='closeout'),deps)


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from threadpoolctl import threadpool_limits
    started=time.monotonic();data={};lines=['# Analytical diagnostics — target fidelity and fitting constraints','','**Machine:** GSV',f'**Assets:** `gsv:{ROOT}`','','These diagnostics add no training. They use existing targets, predictions and query rosters. All query uncertainty is conditional on this fixed experiment; training-row bootstrap does not certify complete identity families or unseen-row transfer.','','## Overlapping teacher coordinates','','The weighted mean exactly minimizes the registered coordinate MSE component; clipping to the original movement box gives its constrained minimum. Uncovered rows stay native. Students also optimize relational and anchor terms, and can move uncovered rows, so the coordinate-error gap does not uniquely identify capacity or optimization. These coordinate tables are fitted-row oracles, not unseen-row projectors.','','| Dataset | Native coordinate MSE | Uniform mean | Weighted minimum | Box-constrained minimum | Frame student | Frame + anchor student |','|---|---:|---:|---:|---:|---:|---:|']
    for ds in DATASETS:
        o=read(ROOT/'reports'/f'teacher-coordinate-oracle-{ds}.json');b=read(ROOT/'reports'/f'objective-audit-{ds}.json');p=read(ROOT/'reports'/f'propagation-target-profile-{ds}.json');data[ds]=dict(teacher=o,bounds=b,target=p);m=o['coordinate_mse'];keys=['native','uniform_mean','weighted_mean','weighted_mean_bounded','student_frame','student_frame_anchor'];lines.append('|'+NAMES[ds]+'|'+'|'.join(f'{m[k]:.5f}' for k in keys)+'|')
    lines += ['', '| Dataset / fitted coordinate table | B15 | B250 | B2000 |','|---|---:|---:|---:|']
    for ds,d in data.items():
        for name,p in d['teacher']['profiles'].items():lines.append('|'+NAMES[ds]+' / '+name+'|'+'|'.join(f'{v:.4f}' for v in p['means'][:3])+'|')
    lines += ['', '## Movement-box lower bound for propagation','','At each fitted bias, independent pairs are allowed any distance reachable inside the per-coordinate movement box. This optimistic bound ignores global geometric consistency. A high lower bound can explain failure at that bias; a low lower bound does not establish feasibility. The bias is held fixed and is not optimized by this diagnostic.','','| Dataset / time | Optimistic KL / constant | Actual fitted KL / constant | Target fraction outside reachable probabilities | Residual components near the box boundary |','|---|---:|---:|---:|---:|']
    for ds,d in data.items():
        for level,v in d['bounds']['fitted_bound_diagnostics']['cal_distinct_bias'].items():lines.append(f"|{NAMES[ds]} / {16 if level=='0' else 1}|{v['lower_bound_over_constant']:.3f}|{v['actual_KL']/v['constant_KL']:.3f}|{v['fraction_target_outside_fixed_bias_reachable_probability']:.3f}|{v['fraction_residual_components_near_bound']:.3f}|")
    lines += ['', '| Dataset | Native teacher-control expected positive fraction | Native propagation-control pair positive fraction |','|---|---:|---:|']
    for ds,d in data.items():b=d['bounds'];lines.append(f"|{NAMES[ds]}|{b['teacher_native_expected_positive_fraction']:.4f}|{b['propagation_native_fixed_pair_positive_fraction']:.4f}|")
    lines += ['', 'The native training control uses a newly specified objective and sampling distribution. It is not equivalent to continuing incumbent training. Its degradation cannot make an alternative an incumbent improvement.', '', '## Direct propagation-target retrieval','','These are exact rankings of the original target probabilities over 65,536 references, with source and target-score ties retained. They distinguish source-neighbor fidelity from a student’s fit to the target. A denoising student could improve retrieval over this target, so the table is not a mathematical retrieval upper bound. Raw/calibration rounding effects are retained separately.','','| Dataset / direct target | B15 | B250 | B2000 | Zero B15 fraction |','|---|---:|---:|---:|---:|']
    for ds,d in data.items():
        native=d['target']['native_profile'];lines.append('|'+NAMES[ds]+' / native2|'+'|'.join(f'{x:.4f}' for x in native['means'][:3])+f"|{native['zero_fraction'][0]:.3f}|")
        for name,p in d['target']['profiles'].items():lines.append('|'+NAMES[ds]+' / '+name+'|'+'|'.join(f'{x:.4f}' for x in p['means'][:3])+f"|{p['zero_fraction'][0]:.3f}|")
    lines += ['', 'All six budgets, paired intervals, inverse tails, source excess, density strata, signature collisions and target-score boundary ties are in the full reports. Direct target distance is an affinity dissimilarity; it is not a Euclidean display radius.', '', '## Source reports','']
    for ds in DATASETS:
        lines += [f"- {NAMES[ds]}: [coordinate oracle]({ROOT}/reports/teacher-coordinate-oracle-{ds}.json), [objective bounds]({ROOT}/reports/objective-audit-{ds}.json), [direct target profiles]({ROOT}/reports/propagation-target-profile-{ds}.json)"]
    with threadpool_limits(limits=2):
        plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'});fig,ax=plt.subplots(2,3,figsize=(13,7));plotdata={}
        for j,ds in enumerate(DATASETS):
            d=data[ds];m=d['teacher']['coordinate_mse'];keys=['native','uniform_mean','weighted_mean','weighted_mean_bounded','student_frame','student_frame_anchor'];labels=['Native','Uniform','Weighted','Box min','Frame','Frame+anchor'];values=[m[k] for k in keys];ax[0,j].bar(np.arange(len(keys)),values,color=['#666666','#aaaaaa','#368458','#65a077','#2463a0','#4988bd']);ax[0,j].set_xticks(np.arange(len(keys)),labels,rotation=30,ha='right');ax[0,j].set_yscale('log');ax[0,j].set_ylabel('Coordinate MSE (log)');ax[0,j].set_title(NAMES[ds]);p=d['target'];budgets=np.asarray(p['native_profile']['actual_budgets'][0]);ix=np.argsort(budgets);curves={}
            for name,profile in [('Native2',p['native_profile']),('Target time1',p['profiles']['cal_t1']),('Target time16',p['profiles']['cal_t16'])]:
                y=np.asarray(profile['means']);ax[1,j].plot(budgets[ix],y[ix],marker='o',label=name);curves[name]=y.tolist()
            ax[1,j].set_xscale('log');ax[1,j].set_ylim(0,1);ax[1,j].set_xlabel('Actual retrieval budget (log)');ax[1,j].set_ylabel('Source recall@budget');ax[1,j].legend(fontsize=8);plotdata[ds]=dict(coordinate_labels=labels,coordinate_mse=values,budgets=budgets.tolist(),curves=curves)
        fig.suptitle('Separate the target’s attainable coordinate error from its retrieval fidelity');fig.text(.02,.01,'Top: exact coordinate-term minima; student mixed loss can trade off that component. Bottom: 256 fitted training queries vs 65,536 references. Full conditional intervals are in the linked profiles.',fontsize=8);fig.tight_layout(rect=(0,.04,1,.95));paths=[]
        for ext in ['png','svg']:
            p=ROOT/'figures'/('diagnostic-fidelity-v1.'+ext);fig.savefig(p,dpi=180);paths.append(bind(p))
        plt.close(fig)
    dp=ROOT/'figures/diagnostic-fidelity-v1.data.json';immutable(dp,plotdata);lines += ['',f'![Target fidelity and coordinate floors]({ROOT}/figures/diagnostic-fidelity-v1.png)',''];page=DOCS/'round2/diagnostics.md';page.write_text('\n'.join(lines));immutable(OUT,dict(status='complete',experiment_id='BDS-R2-diagnostic-publication-v1',registration=bind(REG),figure_files=paths,plot_data=bind(dp),page=bind(page),source_reports={ds:{name:bind(ROOT/'reports'/f'{name}-{ds}.json') for name in ['teacher-coordinate-oracle','objective-audit','propagation-target-profile']} for ds in DATASETS},elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
