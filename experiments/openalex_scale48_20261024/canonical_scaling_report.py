"""Read-only view of the fixed-heldout benchmark across all registered scales."""
from .common import *
import csv
import io

NAMES={'jina-fineweb-en':'Fineweb','jina-multilingual':'Multilingual',
    'minilm-mix':'MiniLM mixed','minilm-wikipedia-en':'MiniLM Wikipedia',
    'monet-clip':'Image CLIP','monet-dino-full':'Image DINO',
    'monet-dino-pca768':'Image DINO PCA','openalex-denseon':'OpenAlex'}
COLORS={'N2':'#287b9b','U2-d':'#bb7838','U2-n60':'#37845a'}
SCALES=[524288,2000000,4000000]
LABELS=['B15','B250','B2000','FFR_0.01pct','FFR_0.1pct','FFR_1pct']


def figures(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    artifacts={}
    measures=[('B15','B15 recall',True),('FFR_0.1pct','FFR at 0.1% of references',True),
        ('density_spearman','Density Spearman',False),('budget50','Candidates needed for 50% recall',False)]
    for measure,title,percentage in measures:
        fig,axes=plt.subplots(2,4,figsize=(13.6,7.2))
        for ax,ds in zip(axes.flat,NAMES):
            observed4m=0;has_values=False
            for method,color in COLORS.items():
                cells={r['training_rows']:r for r in rows if r['dataset']==ds and r['method']==method}
                keys=['recall50_budget_p50','recall50_budget_p95'] if measure=='budget50' else [measure]
                observed4m+=all(cells[4000000].get(field) is not None for field in keys)
                for field,style in zip(keys,['-','--']):
                    # Missing points break a line instead of joining across an unobserved scale.
                    values=[cells[n].get(field) for n in SCALES]
                    has_values=has_values or any(x is not None for x in values)
                    ax.plot(SCALES,[float('nan') if x is None else x for x in values],
                        marker='o',markersize=3,color=color,linestyle=style,linewidth=1.2)
            ax.set_xscale('log',base=2);ax.set_xticks(SCALES,['512K','2M','4M']);ax.set_xlim(SCALES[0]/1.1,SCALES[-1]*1.1)
            ax.set_title(NAMES[ds]);ax.grid(alpha=.13)
            ax.set_xlabel('Fitted training rows')
            if percentage:
                ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(bottom=0)
            elif measure=='density_spearman':
                values=[r[measure] for r in rows if r.get(measure) is not None and r['method'] in COLORS]
                ax.set_ylim(min(-.15,min(values,default=0)-.05),1.02)
            else:ax.set_yscale('log');ax.set_ylim(5,1100000)
            ax.text(.98,.04,f'4M: {observed4m}/3',transform=ax.transAxes,ha='right',fontsize=8,color='.4')
            if not has_values:ax.text(.5,.5,'Pending',transform=ax.transAxes,ha='center',color='.5')
        for ax in axes[:,0]:ax.set_ylabel(title)
        handles=[Line2D([0],[0],color=color,label=method) for method,color in COLORS.items()]
        if measure=='budget50':handles += [Line2D([0],[0],color='.3',linestyle=s,label=l) for s,l in [('-','Median'),('--','95th percentile')]]
        fig.legend(handles=handles,ncol=len(handles),loc='upper center',bbox_to_anchor=(.5,.945),frameon=False)
        fig.suptitle(title+' at fixed 1M heldout references',fontsize=14,y=.99)
        extra='Recall axes vary across datasets.' if percentage else 'Density uses the same source-eligible anchor pool within each dataset.' if measure=='density_spearman' else 'Unconditional nearest-rank quantiles of per-query minimum budgets; counts are not latency.'
        fig.text(.06,.035,'Canonical 2D recipes; fixed public queries and heldout references within each dataset. Only completed measurements appear.\n'
            'Lines connect observed training sizes; they are not fitted scaling laws or confidence intervals. U2-n60 changes the negative-sampling rate.\n'+extra,fontsize=9,color='.3')
        fig.subplots_adjust(left=.065,right=.985,top=.86,bottom=.20,hspace=.45,wspace=.35)
        stem={'B15':'b15','FFR_0.1pct':'ffr01','density_spearman':'density','budget50':'budget50'}[measure]
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('canonical-scaling-'+stem+'.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');artifacts[stem+'_'+ext]=bind(p)
        plt.close(fig)
    return artifacts


def run():
    ip=read(ROOT/'reports/metric-inventory-v5-latest.json')['inventory'];assert bind(ip['path'])==ip
    inventory=read(ip['path']);roster=ROOT/'registrations/benchmark-compute-exposure-v1.json';registered=read(roster)
    lookup={};inverse={};bindings=[]
    for r in inventory['scores']:
        if r['family']!='canonical_benchmark' or r['query_role']!='dev_queries' or r['reference_panel']!='ref-heldout':continue
        assert r['reference_count']==1000000 and r['query_count']==4096 and r['exact_rank_witnesses_passed']
        key=(r['dataset'],r['model'],r['training_support_rows']);assert key not in lookup;lookup[key]=r
    for dataset in NAMES:
        cells=[r for (ds,_,_),r in lookup.items() if ds==dataset]
        assert len({r['query_ids_sha256'] for r in cells})==1
        assert len({r['reference_ids_set_sha256'] for r in cells})==1
    for rp in (ROOT/'registrations/recall-budgets').glob('*.json'):
        rr=read(rp)
        if rr['input']['view']!='global' or rr['input']['labels']['family']!='canonical_benchmark':continue
        p=Path(rr['output'])
        if not p.exists():continue
        d=read(p);assert d['status']=='complete' and d['input_registration']==bind(rp)
        inverse[rr['input']['score']['path']]=(d,bind(p))
    rows=[]
    for c in registered['conditions']:
        key=(c['dataset'],c['method'],c['rows']);r=lookup.get(key)
        row=dict(dataset=c['dataset'],method=c['method'],training_rows=c['rows'],reference_rows=1000000,
            query_role='dev_queries',query_rows=4096,retrieval_complete=r is not None,
            density_complete=False,geometry_complete=False,purity_complete=False,inverse_budget_complete=False,exposure_complete=False)
        if r:
            assert bind(r['summary']['path'])==r['summary'];bindings.append(r['summary'])
            row.update(dict(zip(LABELS,r['retrieval']['means'])))
            row.update(B15_zero_fraction=r['retrieval']['zero_fraction'][0],score_path=r['summary']['path'])
            if r['summary']['path'] in inverse:
                inv,binding=inverse[r['summary']['path']];assert inv['input']['score']==r['summary']
                target=next(x for x in inv['descriptions'] if x['target_recall']==.5)
                p50=target['quantile_levels'].index(.5);p95=target['quantile_levels'].index(.95)
                row.update(inverse_budget_complete=True,recall50_budget_p50=target['unconditional_budget_quantiles'][p50],
                    recall50_budget_p95=target['unconditional_budget_quantiles'][p95],recall50_attainable_fraction=target['attainable_fraction'])
                bindings.append(binding)
            if r.get('global_structure'):
                b=r['global_structure'];assert bind(b['path'])==b;d=read(b['path']);assert d['score']==r['summary']
                v=next(x for x in d['views'] if x['view']=='whole_reference')['family_summary']['mean']
                row.update(geometry_complete=True,broad_triplet_agreement=v[0],broad_triplet_margin_1pct=v[3],broad_distance_spearman=v[5]);bindings.append(b)
            if r.get('region_purity'):
                b=r['region_purity'];assert bind(b['path'])==b;d=read(b['path']);assert d['score']==r['summary']
                j=d['budget_labels'].index('B15')
                for i,vocab in enumerate(d['vocabularies']):row['B15_region_agreement_ratio_'+str(vocab)]=d['map_over_source'][j][i]
                row['purity_complete']=True;bindings.append(b)
        dp=Path(r['whole_reference_density']['path']) if r and r.get('whole_reference_density') else ROOT/'reports/benchmark-density'/c['key']/'ref_heldout.json'
        if dp.exists():
            d=read(dp);assert d['status']=='complete' and d['reference_count']==1000000
            s=read(d['source_radii']['path']);assert s['dataset']==c['dataset'] and s['role']=='ref_heldout'
            if r:assert r['reference_coordinates']==[d['coordinates']]
            primary=d['density']['0.001'];row.update(density_complete=True,density_status=primary.get('status','defined'),
                density_spearman=primary.get('spearman'),density_log_pearson=primary.get('pearson_log'),
                density_eligible_anchors=primary.get('n_anchors'),density_zero_map_radii=d['zero_map_radius_count'],density_path=str(dp))
            bindings.append(bind(dp))
        ep=Path(c['output'])
        if ep.exists():
            d=read(ep);assert d['status']=='complete' and d['condition']==c and d['registration']==bind(roster)
            exposure=d['exposure'];cost=d['measured_cost'];row.update(exposure_complete=True,fit_seconds=cost['reported_fit_seconds'],
                positive_activations_per_point=exposure.get('positive_activations_per_training_point'),
                negative_attempts_per_point=exposure.get('negative_attempts_per_training_point'),
                neural_positive_pairs_per_point=exposure.get('positive_pairs_per_training_point'))
            bindings.append(bind(ep))
        rows.append(row)
    assert len(rows)==76 and len({(r['dataset'],r['method'],r['training_rows']) for r in rows})==76
    assert len([r for r in rows if r['training_rows']==4000000])==26
    cp=ROOT/'delivery/canonical-scaling-metrics.csv';stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows);cp.write_text(stream.getvalue())
    images=figures(rows)
    counts={k:sum(r[k] for r in rows) for k in ['retrieval_complete','density_complete','geometry_complete','purity_complete','inverse_budget_complete','exposure_complete']}
    lines=['# Canonical training-size comparisons on fixed heldout references','',
        'This view retains all 76 registered dataset/method/scale conditions, including all 26 at 4M. It uses the same 1M heldout references and 4,096 independent public queries within each dataset. The reference-refitted tile experiments have a different training history and appear in their separate comparison.','',
        '| Available measurement | Complete conditions |','| --- | ---: |']
    for k,v in counts.items():lines.append('| '+k.replace('_complete','').replace('_',' ')+' | '+str(v)+'/76 |')
    lines+=['','![B15 by training size](canonical-scaling-b15.png)','',
        '![FFR by training size](canonical-scaling-ffr01.png)','',
        '![Density by training size](canonical-scaling-density.png)','',
        '![Median and tail candidate budgets](canonical-scaling-budget50.png)','',
        'The three main methods use 2D outputs. N2 is the corrected shared neural recipe; U2-d is default-rate UMAP; U2-n60 uses negative-sampling rate 60, with the same source-neighbor graph size. OpenAlex N3 and U3-d remain separate rows in the CSV and table below. Two support sizes estimate a doubling effect; three observations and a held-out-scale check provide limited descriptive evidence. Lines do not establish a power law.','',
        'Current 4M fixed-heldout measurements:',
        '','| Dataset | Method | B15 | FFR 0.1% | Density Spearman | 50% recall: median candidates | 50% recall: 95th percentile |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        if r['training_rows']!=4000000:continue
        def val(key,kind):
            x=r.get(key)
            status='density_complete' if key=='density_spearman' else 'inverse_budget_complete' if key.startswith('recall50_') else 'retrieval_complete'
            if x is None:return 'Pending' if not r[status] else 'Unavailable'
            return f'{100*x:.3f}%' if kind=='pct' else f'{x:.5f}' if kind=='rho' else f'{x:,.0f}'
        lines.append('| '+NAMES[r['dataset']]+' | '+r['method']+' | '+' | '.join(val(k,f) for k,f in [('B15','pct'),('FFR_0.1pct','pct'),('density_spearman','rho'),('recall50_budget_p50','int'),('recall50_budget_p95','int')])+' |')
    lines+=['','Missing measurements stay empty in the CSV and are not zero. The table does not infer fit review from a pending quality score. The CSV also retains all six recall/FFR budgets, zero-recall fractions, broad geometry, source-region agreement and method-specific compute exposure. Candidate budgets are per-query rank requirements, not tile loading or latency. Density correlation and retrieval may disagree. No composite score is formed.','',
        'The plots are descriptive single-fit observations. Paired query-family comparisons, density-anchor sensitivity, frozen forecasting errors and optimizer-seed limitations retain their existing scopes. Source-region agreement ratios above one can indicate excess separation. UMAP edge events and neural positive pairs are different compute units; their per-point counts do not make the methods compute matched.','',
        '[All 76 rows](canonical-scaling-metrics.csv) · [2M-to-4M metric changes](canonical-2m-to-4m-tradeoffs.md) · [Accepted recipe audit](canonical-recipe-comparison.md) · [Benchmark completion matrix](benchmark-progress.md) · [Frozen forecast ledger](benchmark-forecast-ledger.md) · [Metric definitions](metric-card.md) · [Compute exposure](benchmark-compute-exposure.md) · [Reference-refitted support comparisons](matched-support-reference.md)','']
    doc=ROOT/'delivery/canonical-scaling.md';doc.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/canonical-scaling-deliveries'/(stamp+'.json')
    immutable(out,dict(status='complete',source=bind(Path(__file__)),roster=bind(roster),inventory=ip,inputs=bindings,
        counts=counts,rows=rows,figures=images,document=bind(doc),csv=bind(cp),observed_utc=now()))
    write(ROOT/'reports/canonical-scaling-delivery-latest.json',dict(report=bind(out),document=bind(doc),csv=bind(cp),figures=images))
    print('Canonical fixed-reference scaling view:',counts,flush=True)


if __name__=='__main__':run()
