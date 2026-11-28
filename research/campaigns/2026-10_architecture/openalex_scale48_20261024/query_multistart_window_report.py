"""Retain every four-start/window combination and matched six-budget effect."""
from .common import *
from . import query_multistart_window_composition as study
from . import query_multistart as original
from . import support_reference_transfer as matched
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']
DISPLAY=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']


def run():
    master=read(study.MASTER);inputs=[bind(study.MASTER)];states=[];metrics=[];effects=[];costs=[]
    roster=list(master['cases'])
    for support in [2,4]:
        c=matched.paths(support,4000000)
        for kind,name in [('occupancy',c['occupancy']),('portfolio',study.prior.case(f'support{support}m-b0010')['name'])]:
            roster.append(dict(key=f'support{support}m-{kind}',source_support_rows=support*1000000,map_kind=kind,name=name))
    for row in roster:
        is_new=row['map_kind'] in study.windows.MODES
        if is_new:
            gp=study.case_paths(row['key'])[3];gate=read(gp) if gp.exists() else None
            if gate:assert gate['composition_registration']==bind(study.MASTER);inputs.append(bind(gp))
            states.append(dict(key=row['key'],support_rows=row['source_support_rows'],family=row['map_kind'],
                complete=gate is not None,gate_passed=None if gate is None else gate['composition_gate_passed']))
            cp=ROOT/'reports'/(study.case_paths(row['key'])[1]+'-comparison-v1.json')
            comparison_paths=[('within-map',cp)]+[(f'vs-{control}',study.BASE/(row['key']+'-vs-'+control+'.json')) for control in ['occupancy','portfolio']]
            for comparison,p in comparison_paths:
                if not p.exists():continue
                result=read(p);assert result['status']=='complete';inputs.append(bind(p))
                for record in result['records']:
                    for label,delta,ci in zip(DISPLAY,record['differences'],record['ci95']):
                        effects.append(dict(scope=comparison,support_rows=row['source_support_rows'],family=row['map_kind'],
                            candidate=record['name'],budget=label,difference=delta,ci95_low=ci[0],ci95_high=ci[1],report=str(p)))
        methods=[original.BASELINE,*original.METHODS] if is_new else [original.PRIMARY]
        for method in methods:
            for view,folder in [('global','scores'),('tile','tile-scores')]:
                p=ROOT/folder/row['name']/method/'projection-4000000/summary.json'
                if not p.exists():continue
                r=read(p);assert r['status']=='complete';inputs.append(bind(p))
                labels=np.load(r['arrays']['budget_labels']['path']);assert labels.tolist()==LABELS
                values=r['global_recall'] if view=='global' else np.load(r['arrays']['recall']['path']).mean(0).tolist()
                record=dict(key=row['key'],support_rows=row['source_support_rows'],reference_rows=4000000,
                    family=row['map_kind'],method=method,view=view,score=str(p),**dict(zip(LABELS,map(float,values))))
                if view=='tile':
                    record.update(mean_loaded_references=r['loaded_references']['mean'],
                        mean_source_coverage=float(np.load(r['arrays']['coverage']['path']).mean()))
                metrics.append(record)
    for family in study.windows.MODES:
        p=study.BASE/('support-'+family+'.json')
        if not p.exists():continue
        r=read(p);assert r['status']=='complete';inputs.append(bind(p))
        for record in r['records']:
            for label,delta,ci in zip(DISPLAY,record['differences'],record['ci95']):
                effects.append(dict(scope='support2m-to4m',support_rows=4000000,family=family,candidate=record['name'],
                    budget=label,difference=delta,ci95_low=ci[0],ci95_high=ci[1],report=str(p)))
    for p in sorted((ROOT/'jobs').glob('r19-window-*/receipt.json')):
        r=read(p);inputs.append(bind(p));costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for key,rows in [('metrics',metrics),('effects',effects),('costs',costs)]:
        buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or ['status'])
        writer.writeheader();writer.writerows(rows);p=ROOT/'delivery'/('four-start-window-'+key+'.csv');p.write_text(buf.getvalue());tables[key]=bind(p)
    plot=[]
    for r in metrics:
        if r['view']!='global' or r['method']!=original.PRIMARY:continue
        t=next((v for v in metrics if v['key']==r['key'] and v['view']=='tile' and v['method']==original.PRIMARY),None)
        if t:plot.append(dict(r,mean_loaded_references=t['mean_loaded_references']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    colors=dict(occupancy='#4d4d4d',portfolio='#2166ac',flow='#d6604d',extended='#1b9e77')
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    for ax,metric,title in zip(axes,['B15','fraction_0.1pct','fraction_1pct'],['B15','FFR 0.1%','FFR 1%']):
        for r in plot:
            support=r['support_rows']//1000000
            ax.scatter(r['mean_loaded_references']/1000,r[metric],color=colors[r['family']],marker='o' if support==4 else 's',s=48)
        ax.set(xlabel='Mean loaded references (thousands)',title=title);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.18)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],marker='o',linestyle='none',color=color,label=family) for family,color in colors.items()]
    handles += [Line2D([],[],marker=mark,linestyle='none',color='black',label=f'{support}M support') for support,mark in [(2,'s'),(4,'o')]]
    fig.legend(handles=handles,loc='outside lower center',ncol=6,frameon=False)
    fig.suptitle('Four-start retrieval versus tile loading at fixed 4M references\nCompleted conditions only; loading is not candidate work or latency',fontsize=11)
    figures={}
    for ext in ['png','svg']:
        p=ROOT/'delivery'/('four-start-window-loading.'+ext);fig.savefig(p,dpi=150,bbox_inches='tight');figures[ext]=bind(p)
    plt.close(fig)
    lines=['# Four-start query search with flow and union windows','',f'Observed {now()}. '+
        'The same established query inserter is applied to all four completed flow/union maps: actual 2M and 4M support, each with the identical 4M projection-reference population. '+
        'Both two-start and four-start checkpoints are retained; four is primary. No reference position, source anchor, window boundary, owner or query-search parameter changes.', '',
        'This extends the original R19 composition study. Its related-literature connection remains farthest-first covering from Gonzalez (1985), '+
        'used to choose dispersed source-positive starts; no clustering approximation bound is claimed for retrieval. All four maps remain in the roster regardless of their individual outcomes.', '',
        '| Support | Window family | Four-start versus own two-sweep baseline |','|---:|---|---|']
    for r in states:lines.append(f"| {r['support_rows']:,} | {r['family']} | "+('Pending' if not r['complete'] else 'Pass' if r['gate_passed'] else 'Fail')+' |')
    lines+=['', 'The original R19 gate checks B15 gain and its positive paired lower bound, B2000, FFR 0.1%, FFR 1%, and tile B15. '+
        'B250 and FFR 0.01% remain reported diagnostics; they are not retroactively added to that gate. '+
        'Loading and coverage must be identical before and after query search within each fixed window. Across different window maps they can differ.', '',
        '| Support | Family | Query rule | B15 | B250 | B2000 | FFR 0.01% | FFR 0.1% | FFR 1% |',
        '|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for r in metrics:
        if r['view']=='global':lines.append(f"| {r['support_rows']:,} | {r['family']} | {r['method']} | "+' | '.join(f'{100*r[k]:.4f}%' for k in LABELS)+' |')
    lines+=['', '![Retrieval and loading at matched support/reference sizes](four-start-window-loading.png)', '',
        'The primary four-start result is also compared with its own support-matched occupancy and METIS/PageRank b0010 controls. '+
        'A separate contrast doubles support from 2M to 4M within each family while holding reference and query identities fixed. '+
        'Every comparison exports all six budgets and paired intervals. These two-support comparisons are descriptive effects, not fitted scaling laws.', '',
        'The [window-only transfer](window-actual-support-results.md) already shows small B15 changes and an FFR 0.1% loss at 2M support. '+
        'This experiment tests whether the four-start gain and window-load saving coexist; passing one within-map search gate does not establish dominance over the occupancy parent.', '',
        f'Completed incremental work totals {sum(r["charged_cpu_seconds"] for r in costs)/3600:.4f} CPU core-hours and '+
        f'{sum(r["gpu_stage_seconds"] for r in costs)/3600:.4f} GPU-stage hours. '+
        'The cost ledger includes placement and exact evaluation; reference fitting and reused anchor preparation remain with their original experiments. Shared two/four-start work is counted once. This is not an isolated end-to-end latency measurement.', '',
        'Pointwise identity-family intervals condition on fixed public-development maps and do not adjust for adaptive research selection, multiple comparisons, optimizer seeds or datasets. Protected/test numerical outcomes remain closed.', '',
        '[All metrics](four-start-window-metrics.csv) · [All paired effects](four-start-window-effects.csv) · [Incremental costs](four-start-window-costs.csv) · '+
        '[Original ten compositions](round19-query-multistart-compositions.md) · [Metric definitions](metric-card.md)','']
    doc=ROOT/'delivery/four-start-windows.md';doc.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/four-start-window-deliveries'/(stamp+'.json')
    immutable(out,dict(status='complete',registration=bind(study.MASTER),source=bind(Path(__file__)),inputs=inputs,
        states=states,metrics=metrics,effects=effects,costs=costs,document=bind(doc),csv=tables,figures=figures,observed_utc=now()))
    write(ROOT/'reports/four-start-window-delivery-latest.json',dict(report=bind(out),document=bind(doc),csv=tables,figures=figures))
    print('Four-start/window delivery:',sum(r['complete'] for r in states),'of4 gates;',len(metrics),'metric views.',flush=True)


if __name__=='__main__':run()
