"""Present secondary owner intervals beside unchanged query-family intervals."""
from .common import *
from . import routing_owner_sensitivity as audit
import csv
import io


def run():
    audit.validate();rows=[];cells=[];bindings=[bind(audit.INTENT),bind(audit.REG),bind(audit.QUAL)]
    protocols=[bind(audit.REG)]
    if (ROOT/'registrations/mixed-owner-sensitivity-v1.json').exists():
        from . import mixed_owner_sensitivity as mixed
        mixed.validate();bindings.extend([bind(mixed.INTENT),bind(mixed.REG),bind(mixed.QUAL)])
        protocols.append(bind(mixed.REG))
    if (ROOT/'registrations/priced-owner-sensitivity-v1.json').exists():
        from . import priced_owner_sensitivity as priced
        priced.validate();bindings.extend([bind(priced.INTENT),bind(priced.REG),bind(priced.QUAL)])
        protocols.append(bind(priced.REG))
    if (ROOT/'registrations/pseudocount-owner-sensitivity-v1.json').exists():
        from . import pseudocount_owner_sensitivity as pseudocount
        pseudocount.validate();bindings.extend([bind(pseudocount.INTENT),bind(pseudocount.REG),bind(pseudocount.QUAL)])
        protocols.append(bind(pseudocount.REG))
    for p in sorted(audit.BASE.glob('*/*/summary.json')):
        s=read(p);assert s['status']=='complete' and s['no_primary_score_gate_or_transfer_change']
        assert s['protocol'] in protocols
        bindings.append(bind(p));cells.append(dict(family=s['family'],key=s['key'],support=s['source_support_rows'],
            references=s['reference_count'],owners=s['observed_owners'],query_families=s['public_query_families'],
            owner_sizes=s['owner_query_count_quantiles'],families_crossing_owners=s['families_crossing_owners'],
            comparisons=len(s['records']),cpu_seconds=s['cpu_seconds']))
        for r in s['records']:
            for j,label in enumerate(s['metric_order']):
                a=r['query_family'];b=r['original_owner'];wa=a['ci95'][1][j]-a['ci95'][0][j];wb=b['ci95'][1][j]-b['ci95'][0][j]
                rows.append(dict(family=s['family'],key=s['key'],support=s['source_support_rows'],references=s['reference_count'],
                    candidate=r['candidate'],control=r['control'],metric=label,mean=a['mean'][j],
                    query_family_low=a['ci95'][0][j],query_family_high=a['ci95'][1][j],
                    owner_low=b['ci95'][0][j],owner_high=b['ci95'][1][j],
                    owner_to_family_interval_width=wb/wa if wa>0 else None,
                    leave_owner_out_minimum=r['leave_owner_out_minimum'][j],leave_owner_out_maximum=r['leave_owner_out_maximum'][j],
                    maximum_delete_owner_shift=r['maximum_absolute_leave_owner_out_shift'][j],
                    greatest_influence_owner=r['greatest_influence_owner'][j],summary=str(p)))
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]) if rows else ['status']);w.writeheader();w.writerows(rows)
    table=ROOT/'delivery/routing-owner-sensitivity.csv';table.write_text(buf.getvalue())
    chosen=[('local-neighbor-routing','local_boundary025','boundary025_replay','Local025 − global025'),
        ('local-neighbor-routing','local_boundary050','boundary025_replay','Local050 − global025'),
        ('local-neighbor-routing','reciprocal_boundary025','boundary025_replay','Reciprocal025 − global025'),
        ('budgeted-tile-routing','budget_boundary050_u256','bulk12_replay','Budget050 − bulk12'),
        ('anchor-quadrant-routing','anchor_quadrant050','bulk12_replay','Quadrant050 − bulk12'),
        ('mixed-resolution-routing','mixed050_u256','anchor_quadrant050_replay','Mixed050 − quadrant050'),
        ('priced-fine-routing','priced_fine050','mixed050_replay','Fine050 − mixed050'),
        ('priced-fine-routing','priced_fine075','mixed050_replay','Fine075 − mixed050'),
        ('anchor-pseudocount-routing','posterior_tau2','priced_fine075_replay','Count tau2 − fine075')]
    figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        fig,axes=plt.subplots(2,2,figsize=(12,8));axes=axes.ravel()
        for ax,(support,refs) in zip(axes,[(2000000,1000000),(4000000,1000000),(2000000,4000000),(4000000,4000000)]):
            labels=[]
            for family,candidate,control,label in chosen:
                matches=[r for r in rows if r['support']==support and r['references']==refs and r['family']==family and
                    r['candidate']==candidate and r['control']==control and r['metric']=='FFR1pct']
                if not matches:continue
                r=matches[0];y=len(labels);labels.append(label)
                for delta,prefix,color in [(-.13,'query_family','#777777'),(.13,'owner','#286eae')]:
                    ax.hlines(y+delta,100*r[prefix+'_low'],100*r[prefix+'_high'],color=color,lw=2)
                    ax.scatter(100*r['mean'],y+delta,color=color,s=18,zorder=3)
            ax.set_yticks(range(len(labels)),labels,fontsize=8);ax.invert_yaxis()
            ax.axvline(0,color='.5',lw=.8);ax.grid(axis='x',alpha=.2)
            ax.set_title(f'{support//1000000}M support / {refs//1000000}M references')
            ax.set_xlabel('FFR1 paired change (percentage points)')
        fig.legend(handles=[Line2D([],[],color=c,lw=2,label=l) for c,l in [('#777777','Original query-family intervals'),('#286eae','Original-owner intervals')]],
            loc='upper center',ncol=2,bbox_to_anchor=(.5,.98),frameon=False)
        fig.suptitle('Sensitivity to resampling whole query owners',y=1.02)
        fig.text(.5,-.015,'Pointwise 95% intervals on the fixed public-development map. No gate changes; missing comparisons remain absent.',ha='center',fontsize=9,color='.3')
        fig.tight_layout(rect=[0,0,1,.93])
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('routing-owner-sensitivity.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Routing uncertainty under whole-owner resampling','',f'Observed {now()}. This secondary audit changes no score, gate or transfer decision.','',
        'Queries inside the same original owner share a fitted spatial region. The audit compares the original public query-family bootstrap with resampling complete original query owners. Every sampled owner contributes all of its queries; larger owners retain their query weight. All metrics and comparisons use paired draws. The inherited qualified bootstrap implementation is unchanged.','',
        'The [Cameron–Miller cluster-inference review](https://cameron.econ.ucdavis.edu/research/Cameron_Miller_JHR_2015.pdf) motivates examining within-cluster dependence and delete-cluster influence. Here there is no regression or wild-bootstrap claim. Each interval is an unadjusted percentile interval from 2,000 resamples. The original six recall estimates and query-family intervals must replay before publication.','',
        '| Routing family / cell | Observed owners | Owner query counts: min / median / p95 / max | Families spanning owners | Comparisons |',
        '|---|---:|---|---:|---:|']
    for c in cells:lines.append(f"| {c['family']} / {c['key']} | {c['owners']} | "+' / '.join(f'{v:g}' for v in c['owner_sizes'])+f" | {c['families_crossing_owners']} | {c['comparisons']} |")
    if figures:lines+=['','![Owner and query-family uncertainty](routing-owner-sensitivity.png)','']
    if (ROOT/'registrations/mixed-owner-sensitivity-v1.json').exists():
        lines+=['The [mixed-resolution extension](../registrations/mixed-owner-sensitivity-intent-v1.json) retains all original controls and adds the grouped-flat comparison.','']
    if (ROOT/'registrations/priced-owner-sensitivity-v1.json').exists():
        lines+=['The [deeper-grid extension](../registrations/priced-owner-sensitivity-intent-v1.json) retains all original controls and adds the coarse priced-selector comparison. Both extensions reuse the original numerical statistic unchanged.','']
    if (ROOT/'registrations/pseudocount-owner-sensitivity-v1.json').exists():
        lines+=['The [pseudo-count extension](../registrations/pseudocount-owner-sensitivity-intent-v1.json) retains every original control and the primary comparison with its mean-weight diagnostic. Its numerical statistic and primary gates are unchanged.','']
    lines+=['','The CSV retains every candidate against each original control, including zero self contrasts, all six retrieval budgets, source-neighbor coverage, loaded-reference differences and hierarchy-request differences. Quadrants also compare with their same-utility whole-owner control. Delete-owner ranges identify concentration of an effect in one original owner; they are not simultaneous confidence bounds.','',
        'These intervals remain conditional on the fitted map and observed public-development panel. Owners can interact through training and cross-owner routing, and query families can cross owners. Neither choice corrects adaptive experimentation, multiplicity, optimizer-seed variation or dataset generalization. Different support sizes have different owner partitions, so this audit does not subtract owner-bootstrap draws across supports.','',
        '[All metrics and influence estimates](routing-owner-sensitivity.csv) · [Frozen protocol](../registrations/routing-owner-sensitivity-intent-v1.json) · [Independent repeated-row qualification](../reports/routing-owner-sensitivity-qualification-v1.json) · [Primary local-routing results](local-neighbor-routing.md) · [Density owner sensitivity](density-owner-bootstrap.md)','']
    document=ROOT/'delivery/routing-owner-sensitivity.md';document.write_text('\n'.join(lines))
    write(ROOT/'reports/routing-owner-sensitivity-delivery-latest.json',dict(status='complete',source=bind(__file__),inputs=bindings,
        cells=cells,metric_records=len(rows),table=bind(table),figures=figures,document=bind(document),observed_utc=now()))
    print('Routing owner sensitivity report',len(cells),'cells',len(rows),'metric records',flush=True)


if __name__=='__main__':run()
