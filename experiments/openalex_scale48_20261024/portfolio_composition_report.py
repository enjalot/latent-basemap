"""A readable record of the completed hierarchy/query-placement composition."""
from .common import *
import csv
import io
import numpy as np


def run():
    rows=[];reports=[];all_results={}
    for count in [1000000,4000000]:
        tag=str(count//1000000)+'m';p=ROOT/'reports'/f'portfolio-querylines-transfer-{tag}-gate-v1.json'
        d=read(p);assert d['status']=='complete';reports.append(bind(p));all_results[count]=d
        for r in d['records']:
            assert r['primary_method']=='querylines8_s2'
            for kind in ['primary_own','primary_parent']:
                a=r[kind];assert bind(a['score']['path'])==a['score']
                for j,label in enumerate(d['budget_labels']):
                    rows.append(dict(source_support_rows=2000000,fitted_reference_count=count,
                        reference_population='heldout' if count==1000000 else 'projection-prefix',
                        root_recipe='256METISroots_to512nested_children',arm=r['arm'],budget=label,
                        comparison='same_hierarchy_geometry' if kind=='primary_own' else 'fixed_hierarchy_same_query_rule',
                        recall=a['means'][j],difference=a['differences'][j],ci_low=a['ci95'][j][0],ci_high=a['ci95'][j][1],
                        query_loading_ratio=r['loading_ratio_to_matched_parent'],coverage_difference=r['coverage_difference'],
                        insertion_gate=r['insertion_gate'],hierarchy_gate=r['hierarchy_gate']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=all_results[4000000];fig,axes=plt.subplots(1,2,figsize=(12,4.5),gridspec_kw={'width_ratios':[1,1.35]})
    colors=['#3269a8','#c67622'];labels=['0.05 pp source-loss budget','0.10 pp source-loss budget']
    for i,r in enumerate(d['records']):
        a=r['primary_own'];b=r['primary_parent'];x=100*r['loading_ratio_to_matched_parent']
        before=100*(a['means'][0]-a['differences'][0]);after=100*a['means'][0]
        axes[0].plot([x,x],[before,after],color=colors[i],lw=2)
        axes[0].scatter(x,before,marker='o',facecolors='white',edgecolors=colors[i],s=55,zorder=4)
        axes[0].scatter(x,after,color=colors[i],s=55,label=labels[i],zorder=4)
        delta=np.asarray(b['differences'])*100;ci=np.asarray(b['ci95'])*100;y=np.arange(6)+(i-.5)*.22
        axes[1].errorbar(delta,y,xerr=np.array([delta-ci[:,0],ci[:,1]-delta]),fmt='o',color=colors[i],capsize=3,markersize=4)
    r=d['records'][0];parent=100*(r['primary_parent']['means'][0]-r['primary_parent']['differences'][0])
    axes[0].scatter(100,parent,marker='D',color='#333333',s=50,label='Fixed hierarchy + two sweeps')
    axes[0].axhline(parent,color='#999999',ls=':',lw=1)
    axes[0].set(xlabel='Mean query-loaded references (% of fixed parent)',ylabel='Global B15 recall (%)',
                title='4M fitted references on 2M source support',xlim=(79,103))
    axes[0].legend(loc='lower right',fontsize=8,frameon=False)
    fig.text(.02,.025,'Open circles: same map, geometry query rule. Filled circles: two query-search sweeps. Intervals: paired public-query families.',fontsize=8)
    axes[1].axvline(0,color='#777777',ls=':',lw=1)
    axes[1].set(yticks=np.arange(6),yticklabels=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%'],xlabel='Difference versus fixed hierarchy + two sweeps (pp)',title='All six retrieval budgets, paired 95% intervals')
    axes[1].invert_yaxis()
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15)
    fig.tight_layout(rect=(0,.06,1,1));png=ROOT/'delivery/portfolio-querylines-composition.png';svg=png.with_suffix('.svg')
    fig.savefig(png,dpi=170);fig.savefig(svg);plt.close(fig)
    lines=['# Adaptive windows with independent query search','',
        'The 4M-reference composition reaches **28.50% B15 recall** while reducing mean query-loaded references by **12.16%**. The larger adaptive budget reaches **28.48%** with **17.33%** lower loading. Both use the existing **2M source-support teacher** and its nested 512-tile hierarchy. These are distinct from the canonical 4M training benchmarks and the newly registered actual-4M-support transfer.',
        '', 'The query search improves each adaptive map against its own geometry-only query control. Against the fixed hierarchy using the same query search, the B15 differences are small and their paired intervals include zero. Thus the useful result is a loading reduction with B15 within the registered tolerance.',
        '', '![Loading, B15, and all-budget paired differences](portfolio-querylines-composition.png)','',
        '| Reference population | Source-loss budget | B15 | Gain from query search (pp) | B15 difference from fixed hierarchy (pp; 95% interval) | Loading reduction | Source coverage change (pp) |',
        '| --- | ---: | ---: | ---: | --- | ---: | ---: |']
    for count,d in all_results.items():
        for r in d['records']:
            a,b=r['primary_own'],r['primary_parent'];ci=np.asarray(b['ci95'][0])*100
            population='1M heldout' if count==1000000 else '4M projection prefix'
            budget='.05 pp' if r['arm']=='b0005' else '.10 pp'
            lines.append(f"| {population} | {budget} | {100*a['means'][0]:.4f}% | {100*a['differences'][0]:+.4f} | {100*b['differences'][0]:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | {100*(1-r['loading_ratio_to_matched_parent']):.2f}% | {100*r['coverage_difference']:+.4f} |")
    lines+=['',
        'FFR remains a tradeoff. At 4M, FFR at 0.1% of the full eligible reference population falls by 0.1009 and 0.1546 percentage points versus the matched fixed hierarchy. Both intervals are below zero. B15 alone would miss this change. The CSV retains all six budgets and both comparisons.',
        '', 'The hierarchy-by-query-placement interaction intervals include zero. There is no resolved extra interaction beyond combining the two methods. Query search preserves reference coordinates, source coverage, tile ownership, and the reference density/shape/tissue outcomes of each adaptive geometry exactly. Density still needs comparison across different reference geometries.',
        '', 'Every development query is excluded from reference fitting and inserted independently. The 1M and 4M results use different reference populations and do not define a nested scaling slope. Intervals use 2,000 paired identity-family draws on public development queries; they do not account for earlier method selection, multiple comparisons, or optimizer-seed variation.',
        '', 'The next matched transfer uses direct 512-tile hierarchies at both 2M and 4M support. This avoids attributing the old nested-versus-direct hierarchy difference to support size. [All metric contrasts](portfolio-querylines-composition.csv).','']
    doc=ROOT/'delivery/portfolio-querylines-composition.md';doc.write_text('\n'.join(lines))
    cp=ROOT/'delivery/portfolio-querylines-composition.csv';stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);cp.write_text(stream.getvalue())
    write(ROOT/'reports/portfolio-querylines-composition-delivery-v1.json',dict(status='complete',inputs=reports,
        document=bind(doc),csv=bind(cp),figure=bind(png),svg=bind(svg),source=bind(Path(__file__)),completed_utc=now()))
    print('Composition report, all-six-budget CSV and standalone PNG/SVG written.',flush=True)


if __name__=='__main__':run()
