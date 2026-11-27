"""Keep original IID and whole-owner density intervals side by side."""
from .common import *
from . import density_owner_bootstrap as experiment
import csv
import io


def run():
    experiment.validate();intent=read(experiment.INTENT);bindings=[bind(experiment.INTENT),bind(experiment.REG),bind(experiment.QUAL)]
    states=[];rows=[];costs=[];plots=[];primary={}
    for directory in ['density-transport-evaluation','density-transport-scaling/evaluation','linear-density-flow-evaluation']:
        for p in (ROOT/'reports'/directory).glob('**/*-density-comparison.json'):
            r=read(p)
            if not all(k in r for k in ['control','candidate','paired']):continue
            primary[(r['control']['path'],r['candidate']['path'])]=(p,r)
    for c in intent['cases']:
        p=experiment.BASE/c['key']/'summary.json';states.append(dict(case=c['key'],complete=p.exists()))
        if not p.exists():continue
        r=read(p);assert r['registration']==bind(experiment.REG);bindings.append(bind(p))
        for v in r['comparisons']:
            key=tuple(c['models'][v[name]]['density']['path'] for name in ['control','candidate'])
            pp,old=primary[key];bindings.append(bind(pp));old_ci=old['paired']['interval95'][2]
            assert abs(v['estimate']-old['paired']['estimates'][2])<2e-14
            ci=v['interval95'];jk=v['leave_owner_out_range']
            rows.append(dict(case=c['key'],support_rows=c['support_rows'],reference_rows=c['reference_rows'],
                control=v['control'],candidate=v['candidate'],difference=v['estimate'],
                original_IID_low=None if old_ci is None else old_ci[0],original_IID_high=None if old_ci is None else old_ci[1],
                owner_cluster_low=None if ci is None else ci[0],owner_cluster_high=None if ci is None else ci[1],
                interval_width_ratio=None if ci is None or old_ci is None or old_ci[1]<=old_ci[0] else (ci[1]-ci[0])/(old_ci[1]-old_ci[0]),
                delete_owner_min=None if jk is None else jk[0],delete_owner_max=None if jk is None else jk[1],
                maximum_absolute_delete_owner_shift=v['maximum_absolute_leave_owner_out_shift'],
                anchors=r['anchors'],owners=r['observed_owners'],defined_bootstrap_draws=v['defined_bootstrap_draws'],
                total_bootstrap_draws=v['total_bootstrap_draws'],cluster_report=str(p),original_IID_report=str(pp)))
    for p in (ROOT/'jobs').glob('density-owner-bootstrap-*/receipt.json'):
        r=read(p);bindings.append(bind(p));costs.append(dict(job=p.parent.name,status=r['status'],
            wall_seconds=r['wall_seconds'],charged_cpu_seconds=r['charged_cpu_seconds'],receipt=str(p)))
    tables={}
    for key,records in [('comparisons',rows),('costs',costs)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(records[0]) if records else ['status']);w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/('density-owner-bootstrap-'+key+'.csv');p.write_text(buf.getvalue());tables[key]=bind(p)
    def interval(a,b):return 'Unavailable' if a is None else f'[{a:+.6f}, {b:+.6f}]'
    lines=['# Density sensitivity to whole-tile resampling','',f'Observed {now()}. '+str(sum(v['complete'] for v in states))+'/4 matched cells complete.', '',
        'The original density estimates and IID-anchor bootstrap intervals remain primary. This secondary audit repeats the same density comparisons while drawing whole observed owners with replacement. Every selected owner retains all its anchors, including duplicate owner selections. The source and all map ranks are recomputed with those integer multiplicities; there is no second resampling of anchors inside a tile.', '',
        'The connection to [Field and Welsh (2007)](https://doi.org/10.1111/j.1467-9868.2007.00593.x) is their cluster-resampling scheme. The learned tiles here need not be independent or identically distributed, and the density anchors form a fixed deterministic panel. These percentile intervals therefore show sensitivity to a resampling unit; they do not establish calibrated confidence coverage or account for optimizer seeds, datasets, adaptive selection or multiple comparisons.', '',
        'The roster was frozen after the original density outcomes: all three heat-flow comparisons in every matched support/reference cell, plus all four linear-flow comparisons in the initial cell. All 16 contrasts are retained. Each cell uses 4,096 paired owner draws. If any required draw is undefined, the interval is unavailable and the draw count stays visible. No original advancement gate changes.', '',
        '| Cell: support / references | Comparison | Difference | Original IID-anchor 95% interval | Whole-owner 95% sensitivity interval | Largest delete-owner shift |','|---|---|---:|---|---|---:|']
    for r in rows:
        lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['candidate']} − {r['control']} | {r['difference']:+.6f} | "+
            interval(r['original_IID_low'],r['original_IID_high'])+' | '+interval(r['owner_cluster_low'],r['owner_cluster_high'])+' | '+
            ('Unavailable' if r['maximum_absolute_delete_owner_shift'] is None else f"{r['maximum_absolute_delete_owner_shift']:.6f}")+' |')
    if rows:
        main=[r for r in rows if r['control']=='native' and r['candidate']=='diffusion_radius' and r['interval_width_ratio'] is not None]
        if main:
            widths=[r['interval_width_ratio'] for r in main]
            lines+=['',f"For heat radius versus native, the owner intervals are {min(widths):.2f}–{max(widths):.2f} times the original widths; "+
                f"{sum(r['owner_cluster_low']>0 for r in main)}/{len(main)} retain a positive lower bound. This does not alter the mean-gain threshold or establish calibrated interval coverage.",'']
        for r in rows:
            if r['original_IID_low'] is not None and r['owner_cluster_low'] is not None and r['original_IID_low']>0 and r['owner_cluster_low']<=0<=r['owner_cluster_high']:
                lines+=['The '+f"{r['support_rows']//1000000}M-support / {r['reference_rows']//1000000}M-reference {r['candidate']} versus {r['control']} interval includes zero under whole-owner resampling, although its original IID-anchor lower bound was positive.",'']
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.lines import Line2D
        short={'native':'native','diffusion_radius':'heat radius','diffusion_uniform':'heat uniform','linear_radius':'linear radius','linear_uniform':'linear uniform'}
        fig,ax=plt.subplots(figsize=(13.5,max(5.8,.42*len(rows)+2.7)))
        for j,r in enumerate(rows):
            for prefix,color,offset in [('original_IID','#347e77',.12),('owner_cluster','#bd763b',-.12)]:
                low,high=r[prefix+'_low'],r[prefix+'_high']
                if low is None:continue
                y=j+offset;ax.plot([low,high],[y,y],color=color,lw=1.8)
                ax.plot(r['difference'],y,'o',color=color,ms=4)
        labels=[f"{r['support_rows']//1000000}M / {r['reference_rows']//1000000}M · {short[r['candidate']]} − {short[r['control']]}" for r in rows]
        ax.set_yticks(np.arange(len(rows)),labels);ax.invert_yaxis();ax.axvline(0,color='.5',lw=.8)
        ax.set_xlabel('Paired change in exact density Spearman');ax.grid(axis='x',alpha=.17);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        fig.legend(handles=[Line2D([],[],color='#347e77',marker='o',label='Original IID-anchor interval'),
            Line2D([],[],color='#bd763b',marker='o',label='Whole-owner sensitivity interval')],loc='upper center',bbox_to_anchor=(.65,.935),ncol=2,frameon=False)
        fig.suptitle('Density uncertainty when resampling whole tiles',fontsize=15,y=.99)
        fig.text(.035,.025,'Same point estimates, original anchors and paired maps. 4,096 whole-owner draws per cell; ranks recomputed after resampling.\n'
            'Learned owners need not be independent. This post-outcome sensitivity audit does not replace original gates or include seed/selection uncertainty.\n'
            'Cell labels give source support / references. Heldout 1M and projection 4M are different reference populations.',fontsize=9,color='.3')
        fig.subplots_adjust(left=.37,right=.98,top=.86,bottom=.17)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('density-owner-bootstrap.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');plots.append(bind(p))
        plt.close(fig);lines+=['','![Original and whole-owner intervals](density-owner-bootstrap.png)','']
    lines+=['','The leave-one-owner-out calculation removes each observed tile once and reranks the remaining anchors. Its largest shift and full min/max range measure influence, not a confidence interval. Owner-size imbalance and the realized number of anchors in each bootstrap draw remain in each receipt.','',
        'The frequency-weighted ranks pass 120 literal expanded-row fixtures, including cutoff ties, zero weights and negative correlations. Balanced and unbalanced cluster fixtures replay 256 whole-cluster samples and every delete-owner sample. All 14 original density estimates replay before any new cluster results are opened.','',
        f"Completed audit jobs consumed {sum(r['charged_cpu_seconds'] for r in costs)/3600:.5f} charged CPU core-hours; this is evaluation overhead, with no new coordinates or source distances.",'',
        '[All intervals, widths and influences](density-owner-bootstrap-comparisons.csv) · [Audit costs](density-owner-bootstrap-costs.csv) · [Matched density results](density-transport-scaling.md) · [Density decomposition](density-owner-decomposition.md)','']
    p=ROOT/'delivery/density-owner-bootstrap.md';p.write_text('\n'.join(lines));stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report=ROOT/'reports/density-owner-bootstrap-deliveries'/(stamp+'.json')
    immutable(report,dict(status='complete',source=bind(Path(__file__)),inputs=bindings,states=states,comparisons=rows,
        costs=costs,tables=tables,plots=plots,document=bind(p),observed_utc=now()))
    write(ROOT/'reports/density-owner-bootstrap-delivery-latest.json',dict(report=bind(report),document=bind(p),tables=tables))
    print('Owner-bootstrap delivery:',sum(v['complete'] for v in states),'of4 cells,',len(rows),'of16 comparisons.',flush=True)


if __name__=='__main__':run()
