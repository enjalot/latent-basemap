"""Export completed evidence and descriptive figures without recomputing statistics."""
from .common import *
from .jobs import enqueue, spec
from .completion_audit import REQUIRED
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


REG = ROOT/'registrations/report-bundle-v1.json'
BASE = ROOT/'delivery/evidence-v1'
OUT = BASE/'manifest.json'
BUDGETS = ['B15', 'B250', 'B2000', 'FFR 0.01%', 'FFR 0.1%', 'FFR 1%']
COLORS = ['#2365a7', '#b24c2a', '#37845d', '#8154a5']


def register():
    names = list(dict.fromkeys(n for values in REQUIRED.values() for n in values))
    names.append('inherited-evidence-and-data-gaps-v1')
    immutable(REG, dict(status='registered', source=bind(__file__), required_reports=names,
        budgets=BUDGETS, figures=[
            'Six-budget neural support/update factorial means under completed cosine schedules.',
            'Neural schedule, continuation and sampler contrasts at B15 and FFR1%.',
            'Two-dataset UMAP fixed200k versus400k window contrasts at all six budgets.',
            'Two-dataset UMAP continuation, schedule-bundle and matched-event support contrasts at all six budgets.',
            'Fresh four-start, halving, density-halving and density-crossfit composition; all ten methods exported.',
            'Observed local request-stage costs for native and density maps.'],
        statistics='Copy stored means and intervals. No new fitting, bootstrapping, outcome selection or gate changes. Convert recall fractions to percentage points only for display.',
        interval_policy='B15 control figures retain each preregistered contrast family:99% for five neural schedule contrasts,98.333333% for three sampler contrasts,97.5% for two UMAP windows,99.166667% for six UMAP work contrasts. Other budgets use descriptive95% intervals. These are separate contrast families, not one global multiplicity correction.',
        completion='Wait for every required report. The bundle does not mark the research goal complete; review and evidence-linked synthesis remain required.',
        source_scope='Figures are research artifacts, not a deployed dashboard. CSV includes full six-budget means/contrasts and separate density diagnostics.', registered_utc=now()))
    enqueue(spec('final-evidence-bundle-v1', MODULE+'.report_bundle', ['run'],
        threads=2, memory=4, seconds=300, disk=.05, outputs=[OUT]),
        dependencies=[dict(path=str(ROOT/'reports'/f'{n}.json'),
            status='passed' if n=='umap-window-fit-review-v1' else 'complete') for n in names])


def load_reports(names):
    result = {}
    for name in names:
        path = ROOT/'reports'/f'{name}.json'
        value = read(path)
        assert value['status'] in ['complete', 'passed'], (name, value['status'])
        result[name] = value
    return result


def vector(value):
    result = np.asarray(value, dtype=np.float64)
    assert result.shape == (6,) and np.isfinite(result).all()
    return result


def interval(value, key):
    result = np.asarray(value[key], dtype=np.float64)
    assert result.shape == (2, 6) and np.isfinite(result).all()
    assert (result[0] <= result[1]).all()
    return result


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
        'axes.spines.top':False, 'axes.spines.right':False,
        'axes.titleweight':'bold', 'figure.facecolor':'white',
        'axes.facecolor':'white', 'savefig.facecolor':'white'})


def save_figure(fig, folder, stem, caption):
    folder.mkdir(parents=True, exist_ok=True)
    png, svg = folder/(stem+'.png'), folder/(stem+'.svg')
    assert not png.exists() and not svg.exists()
    fig.savefig(png, dpi=170, bbox_inches='tight')
    fig.savefig(svg, bbox_inches='tight', metadata={'Date':None})
    plt.close(fig)
    return dict(name=stem, png=bind(png), svg=bind(svg), caption=caption)


def factorial_figure(report, folder):
    values = {(c['cell']['support'], c['cell']['updates']):vector(c['recall']) for c in report['cells']}
    assert set(values) == {(n,u) for n in [2000000,4000000] for u in [323102,650874]}
    fig, axes = plt.subplots(2,3,figsize=(12,6.4),layout='constrained')
    for b, ax in enumerate(axes.flat):
        for i, support in enumerate([2000000,4000000]):
            y = [values[(support,u)][b]*100 for u in [323102,650874]]
            ax.plot([323102,650874], y, marker='o', color=COLORS[i], label=f'{support//1000000}M support')
            for x,v in zip([323102,650874],y):
                ax.annotate(f'{v:.3f}%',(x,v),xytext=(0,7 if i else -14),textcoords='offset points',ha='center',fontsize=9)
        ax.set_title(BUDGETS[b]);ax.set_xticks([323102,650874],['323,102','650,874'])
        ax.set_xlabel('Successful updates');ax.set_ylabel('Recall (%)');ax.margins(x=.23,y=.3)
        ax.grid(axis='y',alpha=.18)
    axes[0,0].legend(loc='best',frameon=False)
    fig.suptitle('Support size × completed training budget',fontsize=16)
    return save_figure(fig,folder,'neural-factorial',
        'All four cells use the same development4096/heldout1M identities. Each budget completes its own cosine schedule. The original relative rank window and epoch refresh policy vary with support. Means are descriptive; paired contrasts and separate mechanism controls accompany this figure.')


def forest(ax, rows, budget, primary_key, colors):
    for i,(label,value) in enumerate(rows):
        mean=vector(value['mean'])[budget]*100
        bounds=interval(value,primary_key(value) if budget==0 else 'ci95')[:,budget]*100
        color=colors[i]
        ax.plot(bounds,[i,i],color=color,lw=2)
        ax.plot([bounds[0],bounds[0]],[i-.08,i+.08],color=color)
        ax.plot([bounds[1],bounds[1]],[i-.08,i+.08],color=color)
        ax.plot(mean,i,'o',color=color,ms=5)
    ax.axvline(0,color='#777777',ls='--',lw=1)
    ax.set_yticks(range(len(rows)),[v[0] for v in rows]);ax.invert_yaxis()
    ax.set_xlabel('Recall change (percentage points)');ax.grid(axis='x',alpha=.15)
    ax.set_title(BUDGETS[budget])


def neural_controls(schedule, sampler, folder):
    labels = [
        ('2M: longer schedule at same updates','schedule_stretch_at2m'),
        ('4M: longer schedule at same updates','schedule_stretch_at4m'),
        ('2M: continue along the long schedule','continuation_at2m'),
        ('4M: continue along the long schedule','continuation_at4m'),
        ('4M − 2M: common-schedule prefix','support_at_common_prefix')]
    rows=[(a,schedule['contrasts'][b]) for a,b in labels]
    rows += [(a,sampler['contrasts'][b]) for a,b in [
        ('4M − 2M: fixed window / clock / force','support_fixed_window_clock_force'),
        ('1M − 500k window: fixed4M / clock / force','window_fixed_support_clock_force'),
        ('Epoch − step refresh: fixed4M / window','cadence_fixed_support_window_force')]]
    fig,axes=plt.subplots(1,2,figsize=(15,5.8),layout='constrained')
    for ax,budget in zip(axes,[0,5]):
        forest(ax,rows,budget,lambda v:'ci99' if 'ci99' in v else 'ci_bonferroni_three',
               [COLORS[0]]*5+[COLORS[1]]*3)
        ax.axhline(4.5,color='#cccccc',lw=1)
        if budget:ax.tick_params(axis='y',labelleft=False)
    fig.suptitle('Separating schedule, continuation and sampling effects',fontsize=16)
    return save_figure(fig,folder,'neural-controls',
        'B15 shows the prespecified within-family multiplicity-adjusted intervals:99% for schedule/prefix contrasts and98.333333% for sampler contrasts. FFR1% uses descriptive95% intervals. Fixed supports, graphs and seed; no unique causal-percentage interpretation.')


def umap_figure(report, folder, work=False):
    datasets=[('OpenAlex','openalex-denseon'),('Fineweb','jina-fineweb-en')]
    rows=[];colors=[]
    for i,(label,dataset) in enumerate(datasets):
        if work:
            for title,key in [('Continue200 − prefix101','continuation'),
                              ('Prefix101 − completed101','schedule_bundle'),
                              ('4M101 − 2M200 event work','nearly_matched_work_support')]:
                rows.append((label+': '+title,report['contrasts'][dataset+'-'+key]));colors.append(COLORS[i])
        else:
            rows.append((label,report['contrasts'][dataset+'-window-dev-heldout']));colors.append(COLORS[i])
    fig,axes=plt.subplots(2,3,figsize=(16 if work else 12,7.8 if work else 5.5),layout='constrained')
    for b,ax in enumerate(axes.flat):
        forest(ax,rows,b,lambda v:'ci_bonferroni_six' if work else 'ci975',colors)
        if work:ax.axhline(2.5,color='#cccccc',lw=1)
        if b%3:ax.tick_params(axis='y',labelleft=False)
    fig.suptitle('UMAP: optimization work and schedule' if work else 'UMAP:400k minus200k negative window at4M',fontsize=16)
    return save_figure(fig,folder,'umap-work' if work else 'umap-window',
        ('All six budgets on development queries versus fixed heldout1M references. B15 uses99.166667% intervals for six contrasts.4M101 matches2M200 scheduled positive/negative events within1%; schedule differences include the pinned optimizer/adaptation bundle.' if work else
         'All six budgets on development queries versus fixed heldout1M references. B15 uses97.5% intervals for two datasets; broader budgets use95%. Fit/initialization review is a required input. Fitted and reinserted panels remain in the tables.'))


def fresh_figure(report, folder):
    names=['native_four_start','native_halving','density_halving','density_crossfit195']
    labels=['Native: four starts','Native: halving','Density: halving','Density: halving + router']
    values=[vector(report['methods'][name]['recall']) for name in names]
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for b,ax in enumerate(axes.flat):
        ax.barh(range(4),[v[b]*100 for v in values],color=COLORS)
        ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set_title(BUDGETS[b])
        if b%3:ax.tick_params(axis='y',labelleft=False)
        ax.set_xlabel('Recall (%)');ax.grid(axis='x',alpha=.15)
        ax.set_xlim(0,min(100,max(v[b]*100 for v in values)*1.2))
        for i,v in enumerate(values):ax.text(v[b]*100+.3,i,f'{v[b]*100:.2f}',va='center',fontsize=9)
    fig.suptitle('Fresh family-disjoint confirmation: composition',fontsize=16)
    return save_figure(fig,folder,'fresh-composition',
        '4096 untouched audited query families and4M fitted references. These are the primary search and density/router composition methods; all ten frozen methods and all contrasts are exported. Recall is relative to source-space neighbors, not independent human relevance judgments.')


def costs_figure(report, folder):
    groups=[('Fermi64 placement',['fermi64_placement']),('Halving search',['halving_search']),
        ('Source lookups',['training_source_lookup','reference_source_lookup']),('Routing',['routing']),
        ('Read + rank',['tile_file_reads','loaded_union_ranking'])]
    labels=[v[0] for v in groups]+['Other + transport']
    matrix=[]
    for name in ['native','density']:
        d=report['summary'][name];parts=[sum(d['stages'][k]['mean'] for k in keys) for _,keys in groups]
        residual=d['warm_loopback']['mean']-sum(parts);assert residual>=0
        matrix.append([v*1000 for v in [*parts,residual]])
    matrix=np.array(matrix);fig,ax=plt.subplots(figsize=(12,3.7),layout='constrained')
    left=np.zeros(2);palette=['#2365a7','#8154a5','#b24c2a','#37845d','#a78b20','#a7adb4']
    for i,label in enumerate(labels):
        ax.barh([0,1],matrix[:,i],left=left,label=label,color=palette[i]);left+=matrix[:,i]
    ax.set_yticks([0,1],['Native map','Density map']);ax.invert_yaxis()
    ax.set_xlabel('Mean local embedding-to-JSON latency (ms)');ax.set_xlim(0,max(left)*1.16)
    for i,v in enumerate(left):ax.text(v+4,i,f'{v:.1f} ms',va='center')
    ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.20),frameon=False)
    ax.set_title('Where the measured request time goes')
    return save_figure(fig,folder,'local-request-cost',
        'Three process restarts per map;64 fixed identities in forward and reverse order. Actual localhost HTTP and one local pread per selected tile. Warm initialized service with16-owner caches; OS page cache not flushed. Excludes text embedding, wide-area transport and browser rendering.')


def export_tables(reports, folder):
    means=[];contrasts=[];density=[]
    def mean_rows(suite,condition,value,query='dev',reference='heldout1M'):
        for budget,x in zip(BUDGETS,vector(value)):
            means.append(dict(suite=suite,condition=condition,query=query,reference=reference,budget=budget,recall=float(x)))
    factorial=reports['support-update-factorial-v1']
    for c in factorial['cells']:
        x=c['cell'];mean_rows('neural_factorial',f"n{x['support']//1000000}m-u{x['updates']}",c['recall'])
    schedule=reports['common-horizon-prefix-v3']
    for name,binding in schedule['scores'].items():
        if name.startswith('prefix'):
            value=read(checked(binding));mean_rows('neural_common_horizon',name,value['means'])
    for c in reports['rank-sampling-controls-v1']['cells']:
        mean_rows('neural_sampler',c['condition'],c['recall'])
    for suite,report_name in [('umap_window','umap-window-evaluation-v1'),('umap_work','umap-work-evaluation-v1')]:
        for c in reports[report_name]['cells']:
            mean_rows(suite,c['condition'],c['recall'],c.get('query',c.get('query_placement')),c.get('panel',c.get('reference_panel')))
    for name,c in reports['fresh-primary-confirmation-v2']['methods'].items():
        mean_rows('fresh_confirmation',name,c['recall'],'fresh4096','fitted4M')
    for suite,name,adjusted in [
        ('neural_factorial','support-update-factorial-v1','ci99'),
        ('neural_schedule','common-horizon-prefix-v3','ci99'),
        ('neural_sampler','rank-sampling-controls-v1','ci_bonferroni_three'),
        ('umap_window','umap-window-evaluation-v1','ci975'),
        ('umap_work','umap-work-evaluation-v1','ci_bonferroni_six'),
        ('fresh_confirmation','fresh-primary-confirmation-v2',None)]:
        for condition,c in reports[name]['contrasts'].items():
            for interval_key in ['ci95']+([adjusted] if adjusted and c.get(adjusted) is not None else []):
                bounds=interval(c,interval_key)
                for b,(budget,x) in enumerate(zip(BUDGETS,vector(c['mean']))):
                    contrasts.append(dict(suite=suite,contrast=condition,budget=budget,mean=float(x),
                        interval=interval_key,low=float(bounds[0,b]),high=float(bounds[1,b]),
                        registered_primary=(b==0 and (condition=='halving_minus_four_start' if suite=='fresh_confirmation'
                            else c.get(adjusted) is not None))))
    for suite,name in [('neural','neural-control-density-v1'),('umap','umap-control-density-v1')]:
        for c in reports[name]['cells']:
            for role,value in c['scores'].items():
                density.append(dict(suite=suite,condition=c['condition'],role=role,support=c['support'],
                    spearman=value['primary']['spearman'],zero_radius_count=value['zero_radius_count'],
                    evidence=value['report']['path']))
    result={}
    for name,rows in [('recall-means',means),('recall-contrasts',contrasts),('density',density)]:
        path=folder/(name+'.csv');assert rows and not path.exists()
        with path.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        result[name]=dict(file=bind(path),rows=len(rows))
    return result


def preview():
    style();names=['fresh-primary-confirmation-v2','local-request-costs-v1'];reports=load_reports(names)
    folder=ROOT/'delivery/evidence-preview-v2';assert not folder.exists()
    figures=[fresh_figure(reports[names[0]],folder),costs_figure(reports[names[1]],folder)]
    immutable(folder/'manifest.json',dict(status='preview',source=bind(__file__),figures=figures,
        inputs=[bind(ROOT/'reports'/f'{n}.json') for n in names],completed_utc=now()))
    print(json.dumps(dict(preview=str(folder),figures=[v['name'] for v in figures])))


def run():
    r=read(REG);assert r['source']==bind(__file__);reports=load_reports(r['required_reports'])
    assert not BASE.exists();BASE.mkdir(parents=True);style()
    figures=[factorial_figure(reports['support-update-factorial-v1'],BASE),
        neural_controls(reports['common-horizon-prefix-v3'],reports['rank-sampling-controls-v1'],BASE),
        umap_figure(reports['umap-window-evaluation-v1'],BASE),
        umap_figure(reports['umap-work-evaluation-v1'],BASE,True),
        fresh_figure(reports['fresh-primary-confirmation-v2'],BASE),
        costs_figure(reports['local-request-costs-v1'],BASE)]
    tables=export_tables(reports,BASE)
    immutable(OUT,dict(status='complete',registration=bind(REG),source=bind(__file__),figures=figures,tables=tables,
        inputs={name:bind(ROOT/'reports'/f'{name}.json') for name in r['required_reports']},
        matplotlib_version=matplotlib.__version__,numpy_version=np.__version__,
        statistics_unchanged=True,final_human_synthesis_and_completion_audit_still_required=True,completed_utc=now()))
    print(json.dumps(dict(manifest=str(OUT),figures=len(figures),tables=tables)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
