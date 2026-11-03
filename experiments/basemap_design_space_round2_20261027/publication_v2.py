"""Reproducible scientific figures and durable numerical result pages."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS
import numpy as np
import sys,time
REG=ROOT/'registrations/publication-v2.json'
OUT=ROOT/'reports/publication-v2.json'
NAMES={'openalex-denseon':'OpenAlex','jina-fineweb-en':'FineWeb','monet-dino-full':'MONET / full DINO'}
QUESTIONS=['teacher','propagation','growth','serving']

def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-publication-v2',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),role='Publish fixed-roster scientific profiles, plots and data from synthesis-v2. No new fit, outcome selection or gate. Full machine artifacts remain authoritative; figures are summaries with explicit population/uncertainty.',forecast=dict(cpu_wall=600,threads=2,host_gib=6,new_disk_gib=.04),stopping='One reproducible publication pass; missing synthesis blocks publication rather than omitting a dataset.'))
    deps=[dict(path=str(ROOT/'reports'/f'synthesis-{q}-{d}-v2.json'),status='complete') for q in QUESTIONS for d in DATASETS]+[dict(path=str(ROOT/'reports'/f'teacher-truth-scope-{d}.json'),status='complete') for d in DATASETS]
    enqueue(spec('27-publication-v2',MODULE+'.publication_v2',['run'],threads=2,memory=6,seconds=600,disk=.04,outputs=[OUT],card='shared',experiment='BDS-R2-publication-v2',registration=REG,sources=[__file__,Path(__file__).with_name('common.py')],category='closeout'),deps)


def fmt(x):return f'{x:.3f}'
def pct(x):return f'{100*x:+.2f}'
def interval_text(v,k=0,adjusted=True):
    bounds=v['adjusted_ci' if adjusted else 'ci95'];return f"{pct(v['mean'][k])} [{pct(bounds[0][k])}, {pct(bounds[1][k])}]"
def link(path,label='Full numerical evidence'):return f'[{label}]({path})'
def errorbar(ax,values,labels,key=0,scale=100,offset=0,color=None,label=None):
    means=np.array([v['mean'][key] for v in values])*scale;lo=np.array([v['adjusted_ci'][0][key] for v in values])*scale;hi=np.array([v['adjusted_ci'][1][key] for v in values])*scale
    ax.errorbar(np.arange(len(values))+offset,means,yerr=np.vstack((means-lo,hi-means)),fmt='o',capsize=3,color=color,label=label);ax.set_xticks(np.arange(len(labels)),labels,rotation=25,ha='right');ax.axhline(0,c='0.7',lw=.7)


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'figures';folder.mkdir(exist_ok=True);docs=DOCS/'round2';(docs/'experiments').mkdir(exist_ok=True);data={q:{d:read(ROOT/'reports'/f'synthesis-{q}-{d}-v2.json')['results'] for d in DATASETS} for q in QUESTIONS};paths=[];pages=[]
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    def save(fig,name):
        fig.tight_layout(rect=(0,0.04,1,.95))
        for suffix in ['png','svg']:
            path=folder/(name+'.'+suffix);fig.savefig(path,dpi=180);paths.append(bind(path))
        plt.close(fig)
    with threadpool_limits(limits=2):
        fig,ax=plt.subplots(2,3,figsize=(13,7))
        for j,ds in enumerate(DATASETS):
            d=data['teacher'][ds];v=d['oracle'];values=[v['fitted']['local_teacher_minus_native'],v['fitted']['full_reference_teacher_minus_native'],v['dev_idw']['local_teacher_minus_native'],v['dev_idw']['full_reference_teacher_minus_native']];errorbar(ax[0,j],values,['Fit/local','Fit/full','Dev/local','Dev/full']);ax[0,j].set_title(NAMES[ds]);ax[0,j].set_ylabel('Teacher − native B15 (pp)')
            arms=['relational','frame','anchor','frame_anchor'];p=d['panels']['dev_queries--ref_heldout']['arms'];errorbar(ax[1,j],[p[a]['0']['versus_frozen_parent']['recall'] for a in arms],['Relation','Frame','Anchor','Both']);ax[1,j].set_ylabel('Student − frozen parent B15 (pp)')
        fig.suptitle('Local teacher quality, global placement and pointwise transfer')
        fig.text(.02,.01,'Top: 512 fitted contexts / 128 development anchors; 95% conditional intervals. Bottom: 1,024 dev queries vs 65,536 heldout references; 95% family intervals. Source top15 and B15 budget match in all local/full contexts.',fontsize=8)
        save(fig,'teacher-transfer-v1')
        fig,ax=plt.subplots(2,3,figsize=(13,7))
        for j,ds in enumerate(DATASETS):
            d=data['propagation'][ds];diag=d['target_diagnostics'];ext=d['matched_time_extension']['diagnostics'];x=np.arange(2)
            for off,label,values in [(-.24,'Training calibrated',[diag['fit_cal_t'+str(t)]['mean'] for t in [16,1]]),(0,'Original inserted',[diag['validation_cal_t'+str(t)]['mean'] for t in [16,1]]),(.24,'Matched time',[ext['cal_t'+str(t)]['mean'] for t in [16,1]])]:ax[0,j].bar(x+off,values,.24,label=label)
            ax[0,j].set_xticks(x,['Time 16','Time 1']);ax[0,j].set_ylim(0,1.05);ax[0,j].set_title(NAMES[ds]);ax[0,j].set_ylabel('Target mean');ax[0,j].legend(fontsize=7)
            values=[];labels=[]
            for a,label in [('raw_distinct','Raw'),('cal_distinct','Cal'),('cal_distinct_bias','Cal+bias')]:values.append([d['fixed_predictions_reassessed'][a][str(l)]['fitted']['kl']/d['fixed_predictions_reassessed'][a][str(l)]['fitted']['constant_kl'] for l in [0,1]]);labels.append(label)
            for a,f in d['free_coordinates'].items():values.append([f['fit']['checkpoints']['32768'][str(l)]['kl']/f['fit']['checkpoints']['32768'][str(l)]['constant_kl'] for l in [0,1]]);labels.append('Free '+a)
            val=np.array(values);xx=np.arange(len(val));ax[1,j].bar(xx-.18,val[:,0],.36,label='Time16');ax[1,j].bar(xx+.18,val[:,1],.36,label='Time1');ax[1,j].axhline(1,c='black',ls='--',lw=.8);ax[1,j].axhline(.9,c='green',ls=':',lw=.8);ax[1,j].set_yscale('log');ax[1,j].set_xticks(xx,labels,rotation=25,ha='right');ax[1,j].set_ylabel('Fitted KL / constant KL');ax[1,j].legend(fontsize=7)
        fig.suptitle('Propagation: insertion convention and fitted feasibility are separate questions')
        fig.text(.02,.01,'Fixed pair-roster descriptive means, one fit per arm. KL < 0.9× constant is the registered feasibility margin. Free coordinates have no unseen-row projector.',fontsize=8)
        save(fig,'propagation-mechanisms-v1')
        fig,ax=plt.subplots(2,3,figsize=(13,7))
        for j,ds in enumerate(DATASETS):
            d=data['growth'][ds];arms=['simultaneous','random_batches','coherent_batches'];labels=['Simultaneous','Random batches','Coherent batches']
            for row,cohort in enumerate(['new','old']):
                for k,color,offset in [(0,'#2463a0',-.15),(1,'#e68a22',0),(2,'#368458',.15)]:errorbar(ax[row,j],[d['profiles'][a]['cohorts'][cohort]['delta'] for a in arms],labels,k,100,offset,color,['B15','B250','B2000'][k])
                ax[row,j].set_ylabel(cohort.title()+' candidate − insertion (pp)');ax[row,j].legend(fontsize=7)
            ax[0,j].set_title(NAMES[ds])
        fig.suptitle('Hard-anchored growth: all old coordinates are exactly fixed')
        fig.text(.02,.01,'512 old + 1,024 new family queries vs all 2,065,536 references. 99.1667% conditional family intervals; broad budgets retain the same interval for visibility. Fitted maps, one arrival order per rule.',fontsize=8)
        save(fig,'anchored-growth-v1')
        fig,ax=plt.subplots(2,3,figsize=(13,7))
        colors={'flat-fp32':'#666666','flat-sq8':'#2463a0','ivf32-sq8':'#e68a22','ivf128-sq8':'#368458'}
        for j,ds in enumerate(DATASETS):
            d=data['serving'][ds]
            for row,width in enumerate([32,96]):
                cell=d['widths'][str(width)]
                for endpoint,cost in cell['balanced_cost'].items():
                    key='ivf-sq8' if endpoint.startswith('ivf') else endpoint;q=cell['probe128']['means'][1] if endpoint=='ivf128-sq8' else cell['initial']['results'][key]['means'][1];ax[row,j].scatter(cost['p95_ms'],q*100,c=colors[endpoint],s=55);ax[row,j].annotate(f"{endpoint}\n{cost['complete_reference_and_query_model_bytes']/1e6:.0f} MB",(cost['p95_ms'],q*100),xytext=(4,3),textcoords='offset points',fontsize=7)
                ax[row,j].set_xscale('log');ax[row,j].set_xlabel('Warm single-query p95 (ms, log)');ax[row,j].set_ylabel(f'{width}D B250 recall (%)');ax[row,j].grid(alpha=.15)
            ax[0,j].set_title(NAMES[ds])
        fig.suptitle('Compressed search with unchanged native display: measured quality, bytes and latency')
        fig.text(.02,.01,'1,024 exposed dev queries vs 1M references. Balanced timing: 64 queries × 3 passes, 4 CPU threads, k=4096. Labels include native-query-model bytes. Paired latency intervals and tails are in the data.',fontsize=8)
        save(fig,'serving-tradeoffs-v1')
    root_lines=['# Round 2 numerical results','', '**Machine:** GSV',f'**Assets:** `gsv:{ROOT}`','', 'These are exploratory results across three existing datasets. No seed replication, independent confirmation or promotion is claimed. Every registered initial arm and admitted diagnostic is retained. Figures summarize the linked full profiles; original gates and larger-family sensitivity intervals remain separate.','']
    for question in QUESTIONS:
        root_lines += [f'## {question.title()}','']
        figure={'teacher':'teacher-transfer-v1','propagation':'propagation-mechanisms-v1','growth':'anchored-growth-v1','serving':'serving-tradeoffs-v1'}[question]
        root_lines += [f'![{question} results]({ROOT}/figures/{figure}.png)','']
        for ds in DATASETS:
            d=data[question][ds];evidence=ROOT/'reports'/f'synthesis-{question}-{ds}-v2.json';lines=[f'# {NAMES[ds]} — {question}','', '**Machine:** GSV',f'**Assets:** `gsv:{ROOT}`','',link(evidence), '', 'Validity, mechanism, utility and promotion are separate. This page summarizes the fixed roster; the evidence file links complete tails, density, coverage, movement, per-query arrays and source identities. No confirmation or promotion was attempted.','']
            if question=='teacher':
                scope=read(ROOT/'reports'/f'teacher-truth-scope-{ds}.json');assert all(v['matched_truth_and_budget']==v['contexts'] for v in scope['panels'].values())
                lines += [link(ROOT/'reports'/f'teacher-truth-scope-{ds}.json','Complete source-truth scope audit'), '']
                lines += ['| Population | Local teacher − native B15, pp (95% CI) | Full-reference teacher − native B15, pp (95% CI) |','|---|---:|---:|']
                for pop,v in d['oracle'].items():lines.append(f"|{pop}|{interval_text(v['local_teacher_minus_native'])}|{interval_text(v['full_reference_teacher_minus_native'])}|")
                lines += ['',f"Training coverage: {100*d['training_coverage']:.1f}%. Overlap coordinate RMS / native RMS: {d['overlap_coordinate_rms_ratio']:.3f}. A separate complete identity audit proves identical source top15 and actualB15 in every local/full context. At B15, adding outside references therefore isolates a ranking-interference effect at fixed query/context coordinates. Broader and scaled local budgets can saturate; their direct differences retain different actual budgets. This later audit supersedes the conservative, unverified local-truth warning in synthesis-v2.",'','| Student | Dev B15 | Dev B250 | Dev B2000 | B15 vs matched native, pp (original 99.5% CI) | B15 vs frozen parent, pp (95% CI) |','|---|---:|---:|---:|---:|---:|']
                for arm,v in d['panels']['dev_queries--ref_heldout']['arms'].items():
                    x=v['0'];m=x['profile']['means'];lines.append(f"|{arm}|{fmt(m[0])}|{fmt(m[1])}|{fmt(m[2])}|{interval_text(x['versus_matched_native']['recall'])}|{interval_text(x['versus_frozen_parent']['recall'])}|")
                lines += ['', 'Both development reference panels and all training panels are retained in the evidence. The original registration did not designate one unique primary reference panel; no panel was chosen retrospectively. Supplemental 20-endpoint intervals are sensitivity results, not replacement gates.', '', '| Stitch control population | Teacher-average codebook − native codebook B15, pp (95% CI) |','|---|---:|']
                for name,v in d['stitch']['teacher_minus_native_idw'].items():lines.append(f'|{name}|{interval_text(v)}|')
                lines += ['', 'The stitch control holds source-aware interpolation fixed. It is an explanatory codebook comparison, with fitted training coordinates and inserted development/reference coordinates; it is not a compact learned projector.']
            elif question=='propagation':
                lines += ['| Arm / level | Fitted KL / constant | Original dev KL / constant | Matched-time dev KL / constant | Fitted mechanism margin met |','|---|---:|---:|---:|---|']
                for arm,levels in d['fixed_predictions_reassessed'].items():
                    for l,v in levels.items():
                        ratios=[v[k]['kl']/v[k]['constant_kl'] for k in ['fitted','original_dev','matched_dev']];lines.append(f"|{arm} / t{16 if l=='0' else 1}|{fmt(ratios[0])}|{fmt(ratios[1])}|{fmt(ratios[2])}|{v['fit_mechanism_pass']}|")
                lines += ['', 'These are descriptive fixed-pair means; pairs share endpoints. The native control did not optimize calibrated propagation KL. Changing the validation target does not change source retrieval.', '', '| Free-coordinate arm / level | Final fitted KL / constant | Source B15 | Source B250 | Source B2000 |','|---|---:|---:|---:|---:|']
                for arm,v in d['free_coordinates'].items():
                    for level,loss in v['fit']['checkpoints']['32768'].items():
                        m=v['score']['profiles'][level]['means'];lines.append(f"|{arm} / t{16 if level=='0' else 1}|{fmt(loss['kl']/loss['constant_kl'])}|{fmt(m[0])}|{fmt(m[1])}|{fmt(m[2])}|")
                lines += ['',f"Free-coordinate disposition: {d['ordering']['disposition']}",'', 'The bounded/unbounded contrast removes the pointwise function constraint. It does not isolate architecture from optimizer choice, and neither arm provides unseen-row inference. Full student source retrieval, distinct-versus-average effects, actual scale disagreement, bias effects and both development reference populations are linked in the evidence.']
            elif question=='growth':
                lines += ['| Arrival | New B15 delta, pp (99.1667% CI) | Old B15 delta, pp (99.1667% CI) | New B250 delta, pp | New B2000 delta, pp |','|---|---:|---:|---:|---:|']
                for arm,v in d['profiles'].items():lines.append(f"|{arm}|{interval_text(v['cohorts']['new']['delta'])}|{interval_text(v['cohorts']['old']['delta'])}|{pct(v['cohorts']['new']['delta']['mean'][1])}|{pct(v['cohorts']['new']['delta']['mean'][2])}|")
                q=d['qualification'];lines += ['', f"Old coordinates are bitwise unchanged in every arm. Active versus dense coordinate max error: {q['active_dense_coordinate_max_error']:.3g}. Timed 384-update active/dense stages: {q['benchmark384_seconds']['False']:.3f} / {q['benchmark384_seconds']['True']:.3f} seconds. Trainable coordinate-row fraction: {q['optimizer_coordinate_row_ratio']:.4f}.", '', 'All 2,065,536 references remain eligible. These are fitted-coordinate family queries, not unseen pointwise generalization. Arrival age changes exposure and optimizer history; one random and one coherent order were tested. Exact old immobility does not imply unchanged old rankings. Cohort/degree/isolate profiles and paired arrival differences are retained.']
            else:
                lines += ['| Width / endpoint | B15 | B250 | B2000 | Complete MB | Balanced p95 ms | p95 ratio vs flat FP32 (95% CI) |','|---|---:|---:|---:|---:|---:|---:|']
                for w,cell in d['widths'].items():
                    for endpoint,cost in cell['balanced_cost'].items():
                        key='ivf-sq8' if endpoint.startswith('ivf') else endpoint;m=cell['probe128']['means'] if endpoint=='ivf128-sq8' else cell['initial']['results'][key]['means'];ci=cost['p95_ratio_ci95'];lines.append(f"|{w} / {endpoint}|{fmt(m[0])}|{fmt(m[1])}|{fmt(m[2])}|{cost['complete_reference_and_query_model_bytes']/1e6:.1f}|{cost['p95_ms']:.2f}|{cost['p95_ratio']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]|")
                lines += ['', 'Display coordinates remain bitwise identical. Complete serving bytes include native query model, code/index, IDs, PCA and display cache. Warm index latency excludes embedding, transfer and UI. The full profiles retain original co-running timings, balanced timing samples, candidate truth coverage, zero tails, density cohorts, source excess, censored inverse recovery and all six budgets. Original 32-probe gates remain intact; 128 probes is a separate fixed continuation.']
            page=docs/'experiments'/f'{question}-{ds}.md';page.write_text('\n'.join(lines)+'\n');pages.append(bind(page));root_lines += [f'- [{NAMES[ds]} — complete numerical comparison](experiments/{page.name})']
        root_lines.append('')
    root_lines += ['## Scientific limits','', 'All results condition on the fixed rosters, inherited embeddings and this fit/arrival instance. The complete-family sensitivity intervals do not repair the original registrations retrospectively. Failed attempts and interrupted preparation remain in the resource ledger. Budget exhaustion, if any, is not a scientific rejection. The research report gives the interpretation and next distinguishing experiments.','']
    path=docs/'results.md';path.write_text('\n'.join(root_lines));pages.append(bind(path));dp=folder/'round2-figure-data-v1.json';immutable(dp,data)
    immutable(OUT,dict(status='complete',experiment_id='BDS-R2-publication-v2',registration=bind(REG),figures=paths,pages=pages,data=bind(dp),elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
