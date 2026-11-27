"""Metadata-only check of accepted 2M/4M recipes and realized work exposure."""
from .common import *
from .canonical_scaling_report import NAMES
import csv
import io


def flatten(value,prefix=''):
    result={}
    for key,item in value.items():
        name=prefix+key
        if isinstance(item,dict):result.update(flatten(item,name+'.'))
        else:result[name]=item
    return result


def run():
    registration=ROOT/'registrations/benchmark-compute-exposure-v1.json';roster=read(registration)
    lookup={(r['dataset'],r['method'],r['rows']):r for r in roster['conditions']};rows=[];details=[];bindings=[]
    allowed={'dataset_rows','edge_count','horizon_updates','kwargs.total_steps_estimate','kwargs.rankneg_window'}
    for condition in roster['conditions']:
        if condition['rows']!=4000000:continue
        ds,method=condition['dataset'],condition['method'];prior=lookup[(ds,method,2000000)]
        values=[read(c['output']) for c in [prior,condition]]
        for c,v in zip([prior,condition],values):
            assert v['status']=='complete' and v['condition']==c and v['registration']==bind(registration)
            assert bind(v['measured_cost']['fit']['path'])==v['measured_cost']['fit']
            assert bind(v['measured_cost']['review']['path'])==v['measured_cost']['review']
            assert read(v['measured_cost']['review']['path'])['status']=='passed';bindings.append(bind(c['output']))
        recipes=[v['measured_cost']['recipe'] for v in values];a,b=map(flatten,recipes)
        differences={k:dict(at2m=a.get(k),at4m=b.get(k)) for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)}
        neural=method.startswith('N');unexpected=sorted(set(differences)-(allowed if neural else set()))
        if neural:
            scale_valid=all(r['dataset_rows']==n and r['kwargs']['rankneg_window']==n//4 and
                r['kwargs']['total_steps_estimate']==r['horizon_updates'] for r,n in zip(recipes,[2000000,4000000]))
            exposure_key='positive_pairs_per_training_point';unit='successful positive pairs per point'
        else:
            scale_valid=values[0]['exposure']['epochs']==values[1]['exposure']['epochs']==200
            exposure_key='positive_activations_per_training_point';unit='scheduled positive edge activations per point'
        exposure=[v['exposure'][exposure_key] for v in values]
        row=dict(dataset=ds,method=method,matched_except_declared_scale_terms=not unexpected and scale_valid,
            changed_fields=';'.join(differences),unexpected_fields=';'.join(unexpected),declared_scale_rules_valid=scale_valid,
            positive_work_unit=unit,positive_work_per_point_2m=exposure[0],positive_work_per_point_4m=exposure[1],
            positive_work_per_point_ratio=exposure[1]/exposure[0])
        if not neural:
            neg=[v['exposure']['negative_attempts_per_training_point'] for v in values]
            row.update(negative_attempts_per_point_2m=neg[0],negative_attempts_per_point_4m=neg[1],negative_attempts_per_point_ratio=neg[1]/neg[0],
                effective_epochs_2m=values[0]['exposure']['epochs'],effective_epochs_4m=values[1]['exposure']['epochs'])
        rows.append(row);details.append(dict(dataset=ds,method=method,differences=differences,unexpected_fields=unexpected,
            accepted_fits=[v['measured_cost']['fit'] for v in values],accepted_fit_reviews=[v['measured_cost']['review'] for v in values]))
    assert len(rows)==26
    complete=sum(r['matched_except_declared_scale_terms'] for r in rows)
    csv_path=ROOT/'delivery/canonical-recipe-comparison.csv';buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows);csv_path.write_text(buf.getvalue())
    lines=['# Accepted canonical recipes at 2M and 4M','',f'{complete}/26 comparisons match after accounting for the explicitly scale-dependent neural fields. Observed {now()}.','',
        'This audit compares the hash-bound recipe metadata and compute-exposure records from both accepted fits. All original fit reviews must pass. For neural recipes, only row count, graph-edge count, update horizon, total-step estimate and the rank-negative window may change; the latter must equal one quarter of the training rows. Architecture, optimizer, loss, batch size, seeds and recipe/source hashes are compared as ordinary fields. UMAP recipe dictionaries must match exactly, with 200 realized epochs at both scales.','',
        '| Dataset | Method | Recipe check | Positive-work per-point ratio (4M / 2M) | Negative-attempt per-point ratio |','|---|---|---|---:|---:|']
    for r in rows:
        negative='—' if 'negative_attempts_per_point_ratio' not in r else f"{r['negative_attempts_per_point_ratio']:.5f}"
        lines.append(f"| {NAMES[r['dataset']]} | {r['method']} | {'Match' if r['matched_except_declared_scale_terms'] else 'Review differences'} | {r['positive_work_per_point_ratio']:.5f} | {negative} |")
    lines+=['','Neural successful positive pairs and UMAP scheduled edge events are different work units. UMAP negative attempts are scheduled candidates, not a count of nonzero forces or coordinate changes. These ratios therefore describe each recipe across sizes; they do not make neural and UMAP work equivalent.','',
        'Matching recipe metadata rules out these recorded configuration changes as an explanation for a score reversal. It does not prove a causal explanation for the reversal, convergence of each optimizer, equivalent graph geometry, equal physical initialization, or fixed total compute. Spectral initialization, graph size and optimization trajectories change with the data. Source-neighbor search audits and reload/insertion checks remain in the original reviews.','',
        '[Exact changed fields and exposure ratios](canonical-recipe-comparison.csv) · [Metric changes](canonical-2m-to-4m-tradeoffs.md) · [Realized exposure](benchmark-compute-exposure.md) · [Metric definitions](metric-card.md)','']
    doc=ROOT/'delivery/canonical-recipe-comparison.md';doc.write_text('\n'.join(lines))
    report=ROOT/'reports/canonical-recipe-comparison-latest.json';write(report,dict(status='passed' if complete==26 else 'review_required',
        comparisons=26,matches=complete,rows=rows,details=details,inputs=bindings,registration=bind(registration),source=bind(__file__),
        document=bind(doc),csv=bind(csv_path),metadata_only=True,source_vectors_opened=False,observed_utc=now()))
    print('Canonical recipe matches',complete,'/26',flush=True)
    for d in details:
        if d['unexpected_fields']:print(d['dataset'],d['method'],d['unexpected_fields'],flush=True)


if __name__=='__main__':run()
