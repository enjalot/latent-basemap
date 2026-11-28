"""Descriptive operating ranges of retained2D models, with no new success gate."""
from .common import *
from .jobs import spec,enqueue
import csv,sys,time
REG=ROOT/'registrations/operating-range-v1.json'
BUDGETS=['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']
LEVELS=[.25,.5,.75,.9]

def register():
    inputs=sorted((PREV/'density-scores').glob('*.json'));assert len(inputs)==60
    immutable(REG,dict(status='registered',experiment_id='UC-B2-U6-operating-range-v1',campaign=bind(ROOT/'campaign.json'),source=bind(__file__),created_utc=now(),inputs=[bind(p) for p in inputs],
        question='For the retained2D models, how do training support, network capacity and mapped population jointly change the measured resolution profile?',
        population='All60 completed batch1 density profiles. Two encoders, support1M/4M, widths1024/2048, fixed650874 updates, separate clean/serving roles.1024 fixed density-dev queries; qualified CPUFP32 map andCPUFP64 source-truth path.',
        outputs='One wide CSV with all six budget means, conditional intervals, tails/zeros, coverage, distance severity, inverse-budget quantiles, collision/radius summaries and bound source profile; descriptive recovery contours at25/50/75/90percent and fixedB250/B2000/0.1percent reference budgets. No interpolation across unmeasured reference sizes.',
        contour='For each level, report largest testedR with mean at least level, and separately largest testedR whose marginal95percent lower bound reaches level. These are exploratory pointwise contour summaries, not a simultaneous operating guarantee, application gate, or monotonicity assumption. Non-monotonic crossings are explicitly retained.',
        scope='Reanalysis of exposed existing outcomes. No new scientific measurements, new confirmation, model selection or threshold tuning. Source15 recovery within a large candidate fraction is not broad semantic/global topology preservation.',
        resources=dict(cpu_threads=2,wall_seconds_bound=300,host_gib=2,new_disk_gib=.02)))
    enqueue(spec('08-operating-range-2d',MODULE+'.operating_range',['run'],threads=2,memory=2,seconds=300,disk=.02,outputs=[ROOT/'reports/operating-range-v1.json'],card='U6',experiment='UC-B2-U6-operating-range-v1',registration=REG,sources=[__file__]),[])

def run():
    started=time.monotonic();r=read(REG);checked(r['source']);records=[(checked(b),read(checked(b))) for b in r['inputs']]
    rows=[];groups={}
    for p,v in records:
        assert v['status']=='complete' and v['dimension']==2 and v['update']==650874
        c=v['readouts']['current'];f=v['readouts']['fixed_1m_targets'];fit=read(checked(v['fit']))
        row=dict(dataset=v['dataset'],support=v['training_n'],parameters=fit['parameter_count'],width=v['width'],updates=v['update'],reference_policy=v['reference_policy'],references=v['reference_rows'],query_count=c['queries'],query_families=c['recall_uncertainty']['families'],source_profile=str(p),fit=str(v['fit']['path']),inherited_fit_seconds=fit['fit_seconds'],mean_coverage=c['mean_coverage'],mean_excluded_mass=c['mean_excluded_mass'],false_neighbor_mean_excess=c['distance_excess_top15']['mean'],false_neighbor_p95_excess=c['distance_excess_top15']['p95'],collision_rows=v['density']['collision_rows'],map_rms_radius=v['density']['rms_radius'])
        for j,b in enumerate(BUDGETS):
            x=c['budgets'][b];row.update({b+'_mean':x['mean_recall'],b+'_lo95':c['recall_uncertainty']['ci95_percentile'][j][0],b+'_hi95':c['recall_uncertainty']['ci95_percentile'][j][1],b+'_p05':x['p05_recall'],b+'_p50':x['p50_recall'],b+'_p95':x['p95_recall'],b+'_zero':c['zero_recovery_fraction'][j],b+'_fixed1M_targets_mean':f['budgets'][b]['mean_recall']})
        for qi,q in enumerate(c['inverse_budget']['quantile_levels']):
            for ti,target in enumerate(c['inverse_budget']['targets']):row[f'inverse_recall{target:g}_query_quantile{q:g}']=c['inverse_budget']['quantiles'][qi][ti]
        rows.append(row);key=(v['dataset'],v['training_n'],v['width'],v['reference_policy']);groups.setdefault(key,[]).append(row)
    rows.sort(key=lambda x:(x['dataset'],x['support'],x['width'],x['reference_policy'],x['references']))
    csv_path=DOCS/'operating-range-2d.csv'
    with csv_path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    contours=[]
    for key,items in sorted(groups.items()):
        items.sort(key=lambda x:x['references'])
        for budget in ['B250','B2000','fraction_0.1pct']:
            for level in LEVELS:
                mean=[x['references'] for x in items if x[budget+'_mean']>=level];lower=[x['references'] for x in items if x[budget+'_lo95']>=level]
                statuses=[x[budget+'_mean']>=level for x in items]
                contours.append(dict(dataset=key[0],support=key[1],width=key[2],reference_policy=key[3],budget=budget,recovery_level=level,largest_tested_R_mean_reaches=max(mean) if mean else None,largest_tested_R_pointwise_lower_reaches=max(lower) if lower else None,all_tested_references=[x['references'] for x in items],all_mean_crossings=statuses,has_nonmonotonic_mean_crossing=any(not statuses[i] and statuses[j] for i in range(len(statuses)) for j in range(i+1,len(statuses)))))
    out=DOCS/'operating-range-contours.csv'
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(contours[0]));writer.writeheader();writer.writerows(contours)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8));colors={1000000:'#0072B2',4000000:'#D55E00'}
    for col,ds in enumerate(['monet','openalex']):
        for row,(budget,title) in enumerate([('B250','250 map neighbors'),('fraction_0.1pct','0.1% of mapped references')]):
            ax=axes[row,col]
            for n in [1000000,4000000]:
                for w in [1024,2048]:
                    items=groups[(ds,n,w,'clean')];ax.plot([x['references'] for x in items],[100*x[budget+'_mean'] for x in items],marker='o',ls='-' if w==2048 else '--',color=colors[n],label=f'{n//1000000}M training / width{w}')
            ax.set_xscale('log');ax.set_ylim(0,100);ax.set_title(ds+' / '+title);ax.set_xlabel('Clean unseen reference population');ax.set_ylabel('Source15 recovery (%)');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.tight_layout();figdir=DOCS/'figures';figdir.mkdir(exist_ok=True);fig.savefig(figdir/'retained2d-operating-range.svg');plt.close(fig)
    lines=['# What population and resolution do the existing2D maps support?','', '[Full six-budget profiles](operating-range-2d.csv) · [Descriptive recovery contours](operating-range-contours.csv) · [Figure](figures/retained2d-operating-range.svg)','',
      'These are all60 retained density profiles, not newly trained results. Each map is frozen as reference size grows. Training support and mapped population remain separate axes. Clean references exclude the reserved training-family union; serving references can include training members. All results use the same1024 fixed development queries and the registered CPU arithmetic path.','',
      'The table gives the largest measured clean population for each model. B250 is source15 recovery among250 map neighbors; fraction0.1% uses a neighborhood that grows with the population. The second measure can remain high while fixed-budget detail collapses; it does not establish globally faithful semantics or topology.','',
      '| Space / training support / width | Parameters | Largest cleanR | B250 %,95%CI | B2000 % | 0.1% budget recovery % | Zero B15 % |','|---|---|---|---|---|---|---|']
    for key,items in sorted(groups.items()):
        if key[-1]!='clean':continue
        x=max(items,key=lambda v:v['references']);lines.append(f"| {key[0]} / {key[1]:,} / {key[2]} | {x['parameters']:,} | {x['references']:,} | {100*x['B250_mean']:.2f} [{100*x['B250_lo95']:.2f},{100*x['B250_hi95']:.2f}] | {100*x['B2000_mean']:.2f} | {100*x['fraction_0.1pct_mean']:.2f} | {100*x['B15_zero']:.2f} |")
    lines+=['','The contour CSV reports25/50/75/90% recovery levels without fitting a new gate. It lists the largest **tested** reference tier reaching each level by mean and by marginal interval lower bound, and retains every crossing. It does not interpolate, establish a universal maximum population, or supply simultaneous95% coverage across models and thresholds.','',
      '**Validity:** Retained exact role, source/model and numerical contracts. **Mechanism:** Separates larger training support, larger network and denser competitors; current versus fixed1M targets remain in the full CSV. **Utility:** Fine-detail loss and larger-neighborhood retention must be read with tails, coverage, density, cost and the separate broad-geometry panel. **Promotion:** Not assessed.','',
      '**What did we test?** Reorganized the completed2D evidence around population and resolution. **What changed?** Presentation and an explicit operating-range table, not measurements or thresholds. **What did we learn?** A fixed map can retain source-neighborhood information at larger candidate fractions while losing practical fixed-budget detail. **How certain?** Conditional query-family intervals for these models and populations; no independent-fit/draw guarantee. **Unanswered:** Whether native3D, selection or sampling extends either range. **Distinguishing observation:** Their matched profiles at the same reference tiers and explicit resolution budgets.']
    (DOCS/'operating-range.md').write_text('\n'.join(lines)+'\n')
    immutable(ROOT/'reports/operating-range-v1.json',dict(status='complete',registration=bind(REG),profiles=len(rows),contours=len(contours),table=bind(csv_path),contour_table=bind(out),figure=bind(figdir/'retained2d-operating-range.svg'),source_inputs=r['inputs'],new_model_outcomes=False,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
