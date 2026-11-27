"""Display source-coverage ceilings against loading along frozen zoom paths."""
from .common import *
from . import hierarchy_coverage as audit
from . import support_reference_transfer as matched
from . import support_reference_evaluation as families
import csv
import io


def figure(results):
    lookup={r['labels']['model']:r for r in results};available=False
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8),sharey=True)
    colors=['#287b9b','#35895d','#ca8b32','#a35a91'];labels=['Cold','Occupancy','Portfolio 0.05%','Portfolio 0.1%']
    for i,(support,count) in enumerate([(2,1000000),(4,1000000),(2,4000000),(4,4000000)]):
        ax=axes.flat[i];seen=False
        for name,label,color in zip(families.names(matched.paths(support,count)),labels,colors):
            if name not in lookup:continue
            r=lookup[name];x=[d['mean_loaded_references'] for d in r['descriptions']];y=[d['mean_source_coverage'] for d in r['descriptions']]
            ax.plot(x,y,'o-',markersize=3,color=color,label=label);seen=available=True
        ax.set_xscale('log');ax.set_ylim(0,1.03);ax.set_title(f'{support}M support · {count//1000000}M '+('heldout' if count==1000000 else 'projection'))
        ax.set_xlabel('Mean references loaded');ax.set_ylabel('Mean source15 coverage ceiling')
        ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
        if not seen:ax.text(.5,.5,'Pending',transform=ax.transAxes,ha='center')
        if seen:ax.legend(fontsize=8,loc='lower right')
    if not available:plt.close(fig);return {}
    fig.suptitle('Zooming out through the fixed hierarchy restores coverage')
    fig.text(.5,.015,'Each point ascends one parent per query; irregular paths may reach root at different steps.\nCoverage is an eligibility ceiling, not measured retrieval. Loading is not candidate-search cost or latency.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.065,1,.96]);out={}
    for ext in ['png','svg']:
        p=ROOT/'delivery'/('hierarchy-coverage.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');out[ext]=bind(p)
    plt.close(fig);return out


def run():
    results=[];pending=[];steps=[];targets=[]
    for p in sorted((ROOT/'registrations/hierarchy-coverage').glob('*.json')):
        r=read(p);output=Path(r['output'])
        if not output.exists():pending.append(dict(input_registration=bind(p),labels=r['labels']));continue
        d=read(output);assert d['status']=='complete' and d['input_registration']==bind(p)
        assert d['registration']==bind(audit.REG) and d['exact_tile_and_global_endpoints_replayed']
        results.append(d)
        for v in d['descriptions']:
            row=dict(d['labels'],ancestor_steps=v['ancestor_steps'],mean_source_coverage=v['mean_source_coverage'],
                mean_loaded_references=v['mean_loaded_references'],at_root_fraction=v['at_root_fraction'],
                report=str(output))
            for unit,key in [('coverage','source_coverage_quantiles'),('loading','loaded_reference_quantiles')]:
                row.update({unit+'_'+q:x for q,x in zip(['min','p05','p50','p95','max'],v[key])})
            row.update({f'sufficient_for_{round(target*100)}pct_coverage_fraction':x for target,x in zip(d['targets'],v['fraction_queries_with_sufficient_coverage'])})
            steps.append(row)
        for v in d['first_sufficient_ancestors']:
            row=dict(d['labels'],source_coverage_target=v['source_coverage_target'],mean_loaded_references=v['mean_loaded_references'],
                already_sufficient_in_leaf_fraction=v['already_sufficient_in_leaf_fraction'],report=str(output))
            for unit,key in [('loading','loaded_reference_quantiles'),('ancestor_steps','ancestor_step_quantiles')]:
                row.update({unit+'_'+q:x for q,x in zip(['min','p05','p50','p95','max'],v[key])})
            targets.append(row)
    outputs={}
    for name,rows in [('steps',steps),('first-sufficient',targets)]:
        b=io.StringIO()
        if rows:
            w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
        p=ROOT/'delivery'/('hierarchy-coverage-'+name+'.csv');p.write_text(b.getvalue());outputs[name]=bind(p)
    figures=figure(results)
    lines=['# Source coverage while zooming out','',f'{len(results)}/{len(results)+len(pending)} registered reference maps have completed the hierarchy audit.','',
        'The diagnostic expands each query\'s fixed owner to its parent, then successive ancestors. It counts the actual reference rows in each subtree and the mass of global source15 neighbors inside it. Points and query coordinates stay fixed. Every result replays the existing leaf tile and whole-map endpoints, including stable-ID self-exclusion.','',
        'Coverage is the maximum source-neighbor mass this window could recover. It is distinct from achieved recall at a ranked candidate budget. The first ancestor sufficient for a target uses evaluation truth after fitting; it is an oracle diagnostic, not an available routing policy. Loading counts do not measure latency.','']
    if figures:lines+=['![Coverage and loading along ancestor windows](hierarchy-coverage.png)','']
    lines+=['Matched actual-support maps, measured at their original leaf windows:',
        '','| Support | References | Map | Mean coverage | Mean references loaded | Queries with at least 50% coverage | With at least 90% |',
        '| ---: | ---: | --- | ---: | ---: | ---: | ---: |']
    lookup={r['labels']['model']:r for r in results}
    for support,count in matched.CASES:
        for name,label in zip(families.names(matched.paths(support,count)),['Cold','Occupancy','Portfolio 0.05%','Portfolio 0.1%']):
            if name not in lookup:continue
            d=lookup[name]['descriptions'][0];f=d['fraction_queries_with_sufficient_coverage']
            lines.append(f"| {support:,}M | {count:,} | {label} | {100*d['mean_source_coverage']:.3f}% | {d['mean_loaded_references']:,.1f} | {100*f[1]:.2f}% | {100*f[3]:.2f}% |")
    lines+=['','The first sufficient ancestor exposes the loading tail. These counts use the true source neighbors to choose an ancestor after fitting; they are not costs achieved by a query router.',
        '','| Support | References | Map | Coverage target | Median references loaded | 95th percentile loaded |',
        '| ---: | ---: | --- | ---: | ---: | ---: |']
    for support,count in matched.CASES:
        for name,label in zip(families.names(matched.paths(support,count)),['Cold','Occupancy','Portfolio 0.05%','Portfolio 0.1%']):
            if name not in lookup:continue
            for d in lookup[name]['first_sufficient_ancestors']:
                if d['source_coverage_target'] not in [.5,.9]:continue
                q=d['loaded_reference_quantiles']
                lines.append(f"| {support:,}M | {count:,} | {label} | {100*d['source_coverage_target']:.0f}% | {q[2]:,.0f} | {q[3]:,.0f} |")
    lines+=['','The CSVs retain every completed map, all ancestor steps, distribution tails, the fraction of queries already at root, and the first sufficient ancestor for 25/50/75/90% source coverage. Steps are relative to each leaf, so irregular trees can contain different absolute depths at the same step. Curves compare observed loading as well as step count.','',
        'Support comparisons hold reference population fixed. The heldout-1M and projection-4M populations remain distinct. This is a secondary descriptive metric, with no new selection threshold, significance claim or scaling-law fit. Reference-coordinate changes inside unchanged owners cannot improve this coverage ceiling; a different window policy or hierarchy can change it.','',
        '[All ancestor steps](hierarchy-coverage-steps.csv) · [First sufficient ancestors](hierarchy-coverage-first-sufficient.csv) · [Candidate budgets](recall-budgets.md) · [Within-owner search fractions](tile-budget-denominators.md) · [Metric definitions](metric-card.md)','']
    doc=ROOT/'delivery/hierarchy-coverage.md';doc.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/hierarchy-coverage-deliveries'/(stamp+'.json')
    immutable(out,dict(status='complete',registration=bind(audit.REG),source=bind(Path(__file__)),
        completed_maps=len(results),pending_maps=pending,steps=steps,first_sufficient=targets,
        csv=outputs,figures=figures,document=bind(doc),observed_utc=now()))
    write(ROOT/'reports/hierarchy-coverage-delivery-latest.json',dict(report=bind(out),document=bind(doc),csv=outputs,figures=figures))
    print('Hierarchy coverage delivery:',len(results),'complete,',len(pending),'pending.',flush=True)


if __name__=='__main__':run()
