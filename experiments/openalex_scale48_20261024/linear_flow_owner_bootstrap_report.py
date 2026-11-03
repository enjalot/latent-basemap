"""Whole-owner and original anchor intervals for every linear-flow contrast."""
from .common import *
from . import linear_flow_owner_bootstrap as extension
from . import density_owner_bootstrap as original
import csv
import io


def run():
    extension.validate();bindings=[bind(extension.REG),bind(extension.QUAL),bind(extension.INTENT)]
    rosters=[(original.REG,original.BASE,read(original.INTENT)['cases'][0]),
        *[(extension.REG,extension.BASE,c) for c in read(extension.INTENT)['cases']]]
    lookup={}
    for folder in ['linear-density-flow-evaluation','linear-density-flow-scaling/evaluation']:
        for p in (ROOT/'reports'/folder).glob('**/*-density-comparison.json'):
            d=read(p);lookup[(d['control']['path'],d['candidate']['path'])]=(p,d)
    rows=[];states=[]
    for reg,base,c in rosters:
        p=base/c['key']/'summary.json';states.append(dict(case=c['key'],complete=p.exists()))
        if not p.exists():continue
        d=read(p);assert d['registration']==bind(reg);bindings.append(bind(p))
        for v in d['comparisons']:
            if not v['candidate'].startswith('linear_'):continue
            key=tuple(c['models'][v[k]]['density']['path'] for k in ['control','candidate']);pp,old=lookup[key];bindings.append(bind(pp))
            oldci=old['paired']['interval95'][2];assert abs(old['paired']['estimates'][2]-v['estimate'])<2e-14
            ci=v['interval95'];jk=v['leave_owner_out_range']
            rows.append(dict(case=c['key'],support_rows=c['support_rows'],reference_rows=c['reference_rows'],control=v['control'],candidate=v['candidate'],
                difference=v['estimate'],original_IID_low=oldci[0],original_IID_high=oldci[1],owner_low=None if ci is None else ci[0],owner_high=None if ci is None else ci[1],
                interval_width_ratio=None if ci is None else (ci[1]-ci[0])/(oldci[1]-oldci[0]),
                delete_owner_min=None if jk is None else jk[0],delete_owner_max=None if jk is None else jk[1],
                maximum_delete_owner_shift=v['maximum_absolute_leave_owner_out_shift'],anchors=d['anchors'],owners=d['observed_owners'],
                defined_bootstrap_draws=v['defined_bootstrap_draws'],total_bootstrap_draws=v['total_bootstrap_draws'],original_report=str(pp),owner_report=str(p)))
    b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(rows[0]) if rows else ['status']);w.writeheader();w.writerows(rows)
    cp=ROOT/'delivery/linear-flow-owner-bootstrap.csv';cp.write_text(b.getvalue());figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        fig,axes=plt.subplots(1,2,figsize=(11,4.7),constrained_layout=True)
        for ax,control,title in zip(axes,['native','diffusion_radius'],['Linear radius − native','Linear radius − heat radius']):
            selected=[r for r in rows if r['candidate']=='linear_radius' and r['control']==control]
            for i,r in enumerate(selected):
                for key,color,offset in [('original_IID','#777777',-.09),('owner','#2978ab',.09)]:
                    if r[key+'_low'] is None:continue
                    ax.plot([r[key+'_low'],r[key+'_high']],[i+offset]*2,color=color,lw=2)
                    ax.plot(r['difference'],i+offset,'o',color=color,ms=4)
            ax.set_yticks(range(len(selected)),[f"{r['support_rows']//1000000}M / {r['reference_rows']//1000000}M" for r in selected])
            ax.invert_yaxis();ax.axvline(0,color='.5',lw=1);ax.set_title(title);ax.set_xlabel('Paired density Spearman change');ax.grid(axis='x',alpha=.15)
        fig.legend(handles=[Line2D([],[],color='#777777',marker='o',label='Original IID-anchor interval'),Line2D([],[],color='#2978ab',marker='o',label='Whole-owner sensitivity interval')],
            loc='outside upper center',ncol=2,frameon=False)
        axes[1].ticklabel_format(axis='x',style='sci',scilimits=(0,0),useMathText=True)
        fig.supxlabel('Rows: actual source support / references. Fixed maps and 4,096 whole-owner draws; original gates remain.',fontsize=9)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('linear-flow-owner-bootstrap.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Linear density-flow uncertainty across whole owners','',f'Observed {now()}. '+str(len(rows))+'/16 paired linear-flow contrasts complete.','',
        'This extends the [original whole-owner audit](density-owner-bootstrap.md) to all three new R32 scale cells. It retains both radius and uniform targets against native and matched heat controls, regardless of their original gate results. No fit, source neighborhood, anchor mask, metric or gate changes.','',
        'The same 4,096 owner draws and seed are applied to every map within a cell. All anchors belonging to a sampled owner travel together; repeated owners contribute integer multiplicities. Source and map ranks are recomputed for every draw. The original IID-anchor intervals remain primary, and undefined draws are counted without silently dropping them. Every point estimate and owner assignment replays before the extension is admitted.','',
        '| Support / references | Comparison | Density change | Original IID interval | Whole-owner interval | Width ratio |','|---|---|---:|---|---|---:|']
    for r in rows:
        owner='Undefined' if r['owner_low'] is None else f"[{r['owner_low']:+.6f}, {r['owner_high']:+.6f}]"
        ratio='Undefined' if r['interval_width_ratio'] is None else f"{r['interval_width_ratio']:.3f}"
        lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['candidate']} − {r['control']} | {r['difference']:+.6f} | [{r['original_IID_low']:+.6f}, {r['original_IID_high']:+.6f}] | {owner} | {ratio} |")
    if figures:lines+=['','![Density uncertainty by sampling unit](linear-flow-owner-bootstrap.png)','']
    main=[r for r in rows if r['candidate']=='linear_radius' and r['control']=='native']
    if main:lines+=['The radius-target gain over native retains a positive owner-resampling lower bound in '+str(sum(r['owner_low'] is not None and r['owner_low']>0 for r in main))+'/'+str(len(main))+' cells. The2M-support/4M-reference cell still fails its original minimum mean-gain requirement; positive uncertainty bounds do not override that threshold.','']
    lines+=['The audit follows the same cluster-resampling interpretation documented in the parent report. Learned owners need not be independent, and anchors are a deterministic panel. These intervals measure sensitivity to the sampling unit; they do not establish calibrated coverage or include optimizer seeds, dataset shifts, multiple comparisons or adaptive research selection. Delete-owner ranges and influence remain in the CSV.','',
        '[All intervals and influence](linear-flow-owner-bootstrap.csv) · [Matched query, density and transport results](linear-density-flow-scaling.md) · [Original owner audit](density-owner-bootstrap.md) · [Extension intent](../registrations/linear-flow-density-owner-bootstrap-intent-v1.json) · [Qualification](../reports/linear-flow-density-owner-bootstrap-qualification-v1.json)','']
    p=ROOT/'delivery/linear-flow-owner-bootstrap.md';p.write_text('\n'.join(lines))
    write(ROOT/'reports/linear-flow-owner-bootstrap-delivery-latest.json',dict(status='complete',source=bind(__file__),inputs=bindings,
        states=states,comparison_count=len(rows),table=bind(cp),figures=figures,document=bind(p),observed_utc=now()))
    print('Linear-flow owner uncertainty report',len(rows),'of16 comparisons.',flush=True)


if __name__=='__main__':run()
