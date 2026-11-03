"""Local update scaling, with fixed owners and no population-average claim."""
from .common import *
from . import tile_update_scaling as experiment
import csv
import math
import numpy as np


def run():
    experiment.validate();registration=read(experiment.MASTER);records=[];cases=[];inputs=[]
    labels=['B15','B250','B2000','local_FFR_0.01pct','local_FFR_0.1pct','local_FFR_1pct']
    for n in registration['reference_counts']:
        root=ROOT if n==1000000 else experiment.case(n)['root']
        path=root/'reports/round05-tile-update-readout-v2.json'
        row=dict(global_reference_prefix=n,status='pending',report=str(path))
        if path.exists():
            r=read(path);assert r['status']=='complete' and len(r['records'])==24
            if n!=1000000:assert r['scaling_registration']==bind(experiment.MASTER)
            inputs.append(bind(path));row['status']='complete'
            for value in r['records']:
                size=value['old_count']+value['incoming_count']
                rec=dict(global_reference_prefix=n,coarse_support_rows=2000000,
                    cell=value['cell'],arm=value['arm'],hardware=value['hardware'],
                    old_count=value['old_count'],incoming_count=value['incoming_count'],episode_population=size,
                    query_count=value['query_count'],query_families=value['query_families'],
                    source_radius_spearman=value['local_radius_spearman_sample'],
                    old_points_changed_fraction=value['changed_old_fraction'],
                    changed_point_payload_bytes=value['patch_point_bytes'],whole_tile_point_payload_bytes=value['whole_tile_point_bytes'],
                    changed_payload_fraction=value['patch_point_bytes']/value['whole_tile_point_bytes'],
                    load_and_fit_seconds=value['timing']['load_and_compute_seconds'],
                    optimize_and_pack_seconds=value['timing']['optimization_and_packing_seconds'],
                    stochastic_anchor_passes=32768/size if value['arm']=='restricted512' else None,
                    stochastic_candidate_pairs=32768*size if value['arm']=='restricted512' else None,
                    CPU_optimizer_iterations={'warm250':250,'cold1000':1000}.get(value['arm']),
                    report=str(path),fit=value['fit']['path'],score=value['score']['path'])
                for j,label in enumerate(labels):
                    rec[label]=value['queries'][j]
                    rec[label+'_delta']=value['query_delta_from_frozen_insertion'][j]
                    rec[label+'_delta_ci_low'],rec[label+'_delta_ci_high']=value['query_paired_family_ci95'][j]
                    for group in ['fitted_old','fitted_incoming','fitted_population_weighted']:
                        rec[label+'_'+group]=value[group][j]
                for key,val in zip(['min','median','p95','max'],value['old_movement']):
                    rec['old_movement_over_prior_map15_radius_'+key]=val
                records.append(rec)
        cases.append(row)
    table=ROOT/'delivery/tile-update-reference-scaling.csv'
    with table.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    slopes=[];index={(r['global_reference_prefix'],r['cell'],r['arm']):r for r in records}
    for lo,hi in [(1000000,2000000),(2000000,4000000)]:
        for cell in registration['fixed_selection']['cells']:
            for arm in ['frozen_insert','warm250','cold1000','restricted512']:
                if (lo,cell,arm) not in index or (hi,cell,arm) not in index:continue
                a,b=[index[n,cell,arm] for n in [lo,hi]]
                for metric in ['load_and_fit_seconds','optimize_and_pack_seconds','changed_point_payload_bytes']:
                    if arm=='frozen_insert' and metric.endswith('seconds'):continue
                    assert a[metric]>0 and b[metric]>0
                    slopes.append(dict(cell=cell,arm=arm,metric=metric,
                        smaller_global_prefix=lo,larger_global_prefix=hi,
                        smaller_episode_population=a['episode_population'],larger_episode_population=b['episode_population'],
                        smaller_value=a[metric],larger_value=b[metric],
                        adjacent_log_slope=math.log(b[metric]/a[metric])/math.log(b['episode_population']/a['episode_population'])))
    st=ROOT/'delivery/tile-update-reference-scaling-slopes.csv'
    with st.open('w',newline='') as f:
        keys=list(slopes[0]) if slopes else ['cell','arm','metric','smaller_global_prefix','larger_global_prefix','smaller_episode_population','larger_episode_population','smaller_value','larger_value','adjacent_log_slope']
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(slopes)
    complete=sum(c['status']=='complete' for c in cases);figures=[]
    if complete>1:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
        fig,axes=plt.subplots(2,3,figsize=(14,8))
        views=[('B15_delta',100,'Local B15 change','Percentage points vs frozen insertion'),
            ('local_FFR_1pct_delta',100,'Local FFR1% change','Percentage points vs frozen insertion'),
            ('source_radius_spearman',1,'Local density ordering','Source/map radius Spearman'),
            ('load_and_fit_seconds',1,'Per-owner load and fitting time','Seconds; logarithmic scale'),
            ('changed_payload_fraction',100,'Changed-point payload','Percent of whole-tile point payload'),
            ('old_movement_over_prior_map15_radius_p95',1,'Old-point movement: within-owner p95','Previous map15 radii')]
        styles=[('frozen_insert','Frozen insertion','.5'),('warm250','Warm250 CPU','#35699a'),
            ('cold1000','Cold1000 CPU','#23856c'),('restricted512','Restricted512 GPU','#b4732d')]
        for ax,(metric,multiplier,title,ylabel) in zip(axes.flat,views):
            for arm,label,color in styles:
                if arm=='frozen_insert' and (metric.endswith('_delta') or metric=='load_and_fit_seconds'):continue
                xx=[];values=[]
                for c in cases:
                    if c['status']!='complete':continue
                    n=c['global_reference_prefix'];a=[index[n,cell,arm][metric]*multiplier for cell in registration['fixed_selection']['cells']]
                    xx.append(n/1000000);values.append(a)
                a=np.asarray(values);ax.plot(xx,np.median(a,axis=1),'o-',color=color,label=label)
                ax.fill_between(xx,a.min(1),a.max(1),color=color,alpha=.10)
                ax.scatter(np.repeat(xx,a.shape[1]),a.ravel(),color=color,s=7,alpha=.4)
            ax.set_title(title);ax.set_ylabel(ylabel);ax.set_xlabel('Global projection-reference prefix (millions)')
            ax.set_xticks([1,2,4],[str(c['global_reference_prefix']//1000000)+(' (pending)' if c['status']!='complete' else '') for c in cases])
            ax.grid(axis='y',alpha=.16)
            if metric=='load_and_fit_seconds':ax.set_yscale('log')
            elif metric.endswith('_delta'):ax.axhline(0,color='.5',linewidth=.7)
            elif metric=='source_radius_spearman':ax.set_ylim(-1,1)
            elif metric=='changed_payload_fraction':ax.set_ylim(0,105)
        handles,legend=axes[0,2].get_legend_handles_labels()
        fig.legend(handles,legend,loc='upper center',ncol=4,bbox_to_anchor=(.5,.95),frameon=False)
        fig.suptitle('The same six tiles at larger reference populations',y=.995,fontsize=15)
        fig.text(.06,.025,'Dots: individual selected owners. Lines: their median. Bands: their range, not confidence intervals.\n'
            'Fixed 2M coarse support; fixed owners and 128 heldout query IDs per owner; 10% arrivals; same update schedules.\n'
            'Local source truth and FFR denominators change with episode population. CPU/GPU and concurrent timing remain separate.',fontsize=9)
        fig.subplots_adjust(left=.065,right=.985,top=.86,bottom=.18,wspace=.3,hspace=.45)
        for ext in ['png','svg']:
            path=ROOT/'delivery'/('tile-update-reference-scaling.'+ext);fig.savefig(path,dpi=160,bbox_inches='tight');figures.append(bind(path))
        plt.close(fig)
    lines=['# Update cost as fixed tiles acquire more references','',
        f'{complete}/3 reference-prefix scales complete at {now()}; all four update arms and all six owners remain in scope.', '',
        'The 1M experiment supplies the fixed owner selection. The 2M/4M extensions retain those owners and the same 128 public '
        'heldout query IDs per owner. Coarse source support stays at 2M; each prefix has its own cold reference layout. '
        'Each episode adds the first 10% additional same-owner projection members. This changes population and the fitted parent map together.', '',
        '| Global reference prefix | Status | Selected old-tile populations | Owner/arm conditions |',
        '|---:|---|---:|---:|']
    for c in cases:
        n=c['global_reference_prefix'];a=[r['old_count'] for r in records if r['global_reference_prefix']==n]
        sizes=f'{min(a):,}–{max(a):,}' if a else 'Pending'
        lines.append(f'| {n:,} | {c["status"]} | {sizes} | {len(a)}/24 |')
    if all(c['status']=='complete' for c in cases):
        lines+=['', 'At the4M prefix, the median local B15 changes over the same six selected owners are+.9375 percentage points for warm250,+1.2760 for cold1000, and+.1563 for restricted512. The corresponding median local FFR1 changes are+.4427,+.7813 and0 points. Individual uncertainty remains substantial: positive B15 lower bounds occur in2/6,0/6 and1/6 owners, respectively. These selected-owner medians are descriptive, with no population-wide confidence claim.', '',
            'Median per-owner load/fit times at4M are16.15s CPU for warm250,64.82s CPU for cold1000 and2.29s GPU for restricted512; these hardware and concurrent-workload measurements are separate. Warm/cold rewrite the whole point payload. Restricted512 rewrites a median17.08%, changes8.78% of old points, and reaches source-radius Spearman.4122 versus.4054 for frozen insertion; warm/cold reach.4816/.4969.', '',
            'The fixed restricted schedule samples a median17.79 anchors per local point at1M,8.91 at2M and4.51 at4M. Its flat recall gain therefore mixes population growth with decreasing optimization exposure. Matching anchor passes before extrapolating this method is a specific follow-up; these runs do not establish that a larger update budget would recover the CPU relayout gains.']
    lines+=['', 'Every scale retains fixed insertion, warm250, cold1000 and restricted512. The restricted arm adapts nonlinear '
        'subdomain correction by moving arrivals and their nearest old anchors while keeping the rest fixed. Its 512×64 stochastic '
        'anchor draws are fixed, so passes per local point fall and full-tile candidate interactions grow with population. '
        'CPU iteration counts are fixed too; equal update counts do not imply equal compute or convergence.', '',
        'The CSV includes all six local retrieval budgets, within-scale paired family intervals versus frozen insertion, old/new fitted '
        'strata, local density, displacement, point payload and component timing. Source-neighbor truth and fractional denominators '
        'refer to each local episode; these are not global 1M/4M benchmark FFR values. Density uses the same old/new anchor sample '
        'within each scale; anchor IDs can differ across scales. The unchanged R5 query inserter is used for every arm.', '',
        'Adjacent log slopes use each owner\'s actual episode population and positive time/payload values. They are descriptive ratios '
        'of two observations, not fitted scaling laws. CPU/GPU and concurrent workloads remain distinct; preparation and query placement '
        'are excluded from per-owner fit timers. The near-zero frozen timer is omitted from timing slopes. No pooled confidence interval '
        'treats six purposively selected owners as a representative sample.', '',
        '[All outcomes](tile-update-reference-scaling.csv) · [Adjacent descriptive slopes](tile-update-reference-scaling-slopes.csv) · '
        '[Original update experiment](tile-update-tradeoffs.md)', '']
    if figures:lines+=['![Fixed-owner update scaling](tile-update-reference-scaling.png)','', '[SVG](tile-update-reference-scaling.svg)','']
    doc=ROOT/'delivery/tile-update-reference-scaling.md';doc.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');rp=ROOT/'reports/tile-update-scaling-deliveries'/(stamp+'.json')
    immutable(rp,dict(status='complete' if complete==3 else 'partial',registration=bind(experiment.MASTER),
        completed_scales=complete,cases=cases,inputs=inputs,records=records,descriptive_slopes=slopes,
        document=bind(doc),csv=bind(table),slopes_csv=bind(st),figures=figures,source=bind(Path(__file__)),observed_utc=now()))
    write(ROOT/'reports/tile-update-scaling-delivery-latest.json',dict(report=bind(rp),document=bind(doc),csv=bind(table)))
    print(f'Fixed-owner update ladder: {complete}/3 scales; {len(records)} conditions; {len(slopes)} descriptive slopes.',flush=True)


if __name__=='__main__':run()
