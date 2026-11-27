"""Complete machine-readable profile/cost table and fixed scientific figures."""
from .durable_common import *
from . import contrasts
from experiments.universality_capacity_20261028 import capacity_enrichment
import csv,sys,time

REG=ROOT/'registrations/phase-a-execution-v1.json'


def run():
    started=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    out=ROOT/'phase-a/report';out.mkdir(parents=True,exist_ok=True);rows=[];inputs=[]
    science=read(ROOT/'registrations/phase-a-science-v1.json')
    for cell in science['profiles']:
        p=contrasts.score_path(cell['dataset'],cell['support'],cell['width'],cell['update'],cell['policy'],cell['references'])
        s=read(p);assert s['status']=='complete';inputs.append(bind(p));costs=capacity_enrichment.endpoint(s)
        if s['training_n']==2000000:
            fit=read(checked(s['fit']));segments=[]
            for receipt_path in (ROOT/'jobs').glob('*/receipt.json'):
                receipt=read(receipt_path);spec=read(checked(receipt['spec']))
                if spec.get('is_fit') and fit['cell']['id'] in spec['argv']:
                    segments.append(dict(receipt=bind(receipt_path),status=receipt['status'],gpu_stage_seconds=receipt['gpu_stage_seconds'],charged_cpu_seconds=receipt['charged_cpu_seconds']))
            assert segments and any(v['status']=='complete' for v in segments)
            costs['parent_fit_stage_seconds']=None
            costs['final_fit_segment_seconds']=fit['fit_seconds']
            costs['cumulative_fit_occupied_gpu_seconds']=sum(v['gpu_stage_seconds'] for v in segments)
            costs['cumulative_fit_charged_cpu_seconds']=sum(v['charged_cpu_seconds'] for v in segments)
            costs['fit_stage_receipt_paths']=' | '.join(v['receipt']['path'] for v in segments)
            costs['fit_cost_scope']='Final fit_seconds covers its execution segment only. Cumulative charge-once fit receipts include failures, source loading, checkpoints and resume work; graph/projection/scoring remain separate in the resource ledger.'
        for role,g in s['groups'].items():
            row=dict(dataset=s['dataset'],training_rows=s['training_n'],width=s['width'],native_dimension=2,updates=s['update'],
                reference_policy=s['reference_policy'],reference_rows=s['reference_rows'],query_role=role,profile=str(p),
                **capacity_enrichment.quality(g),**costs)
            row.update({f'density_{k}':v for k,v in s['density'].items() if isinstance(v,(str,int,float))})
            rows.append(row)
    columns=sorted(set().union(*(set(row) for row in rows)))
    with (out/'capacity-table.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none'})
    figures=[]
    for ds in ['openalex','monet']:
        fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
        budgets=capacity_enrichment.BUDGET_ORDER
        for ax,budget in zip(axes.flat,budgets):
            for refs,style in [(1000000,'-'),(4000000,'--')]:
                for w,color in [(1024,'#2878b5'),(2048,'#d65a31')]:
                    selected=sorted([v for v in rows if v['dataset']==ds and v['width']==w and v['updates']==650874 and v['reference_policy']=='clean' and v['reference_rows']==refs and v['query_role']=='dev'],key=lambda v:v['training_rows'])
                    assert len(selected)==3
                    x=[v['training_rows']/1e6 for v in selected];y=[100*v[budget+'_mean_recall'] for v in selected]
                    low=[max(0,y[i]-100*v[budget+'_ci95_low']) for i,v in enumerate(selected)];high=[max(0,100*v[budget+'_ci95_high']-y[i]) for i,v in enumerate(selected)]
                    ax.errorbar(x,y,yerr=[low,high],color=color,linestyle=style,marker='o',capsize=2,label=f'w{w}, references {refs//1000000}M')
            ax.set_title(budget);ax.set_xlabel('Training support (millions)');ax.set_ylabel('Source-neighbor recovery (%)');ax.set_xticks([1,2,4]);ax.grid(alpha=.2)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f'{ds}:650,874 updates;4096 exposed dev queries;clean references\nPointwise conditional family intervals; fractional budgets inspect different counts at1M/4M')
        path=out/f'support-profile-{ds}.svg';fig.savefig(path);plt.close(fig);figures.append(bind(path))
    immutable(out/'capacity-table.json',dict(status='complete',registration=bind(REG),profiles=inputs,profile_count=len(inputs),rows=len(rows),table=bind(out/'capacity-table.csv'),figures=figures,
        coverage='All96 common-work profiles and all reported query roles; full six-budget quality/tails/coverage, model/exposure/serving costs and scalar density. Detailed source-region and joint per-query arrays remain in linked profiles.',
        uncertainties='Pointwise paired-family intervals are conditional on fixed models/support, not independent fit/draw or multiplicity-adjusted promotion evidence.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
