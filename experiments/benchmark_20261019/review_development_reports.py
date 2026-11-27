"""Independent arithmetic/cluster-bootstrap review of registered batch reports.

Bootstrap draws sum cluster totals and sizes, avoiding the reporter's expanded
query-index construction. Saved scorer arrays are inputs; no scoring helper is
called and no model, source vector, or test query is opened.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
UNKNOWN = {'','unknown','__unknown__','none','null','n/a','na'}
BOOT_CACHE = {}


@lru_cache(None)
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8 << 20), b''): h.update(chunk)
    return h.hexdigest()


def bound(path, digest):
    assert sha(str(path)) == digest, str(path)
    return Path(path)


def load_json(path, digest):
    return json.loads(bound(path,digest).read_text())


def close(actual, expected):
    if expected is None:
        assert actual is None, (actual,expected)
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True)


def bootstrap(delta, groups):
    delta=np.asarray(delta,dtype=np.float64)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    key=hashlib.sha256(delta.tobytes()+inverse.tobytes()).hexdigest()
    if key in BOOT_CACHE: return BOOT_CACHE[key]
    sums=np.bincount(inverse, weights=delta); m=len(counts)
    random=np.random.default_rng(20261019); draws=[]
    for start in range(0,2000,100):
        chosen=random.integers(0,m,size=(min(100,2000-start),m))
        draws.append(sums[chosen].sum(axis=1)/counts[chosen].sum(axis=1))
    answer=np.quantile(np.concatenate(draws),[.025,.975])
    BOOT_CACHE[key]=answer
    return answer


def check_effect(report, left, right, groups):
    a,b=float(left.mean()),float(right.mean()); delta=left-right
    close(report['method_a_mean_recall'],a); close(report['method_b_mean_recall'],b)
    close(report['method_a_minus_b_percentage_points'],100*(a-b))
    close(report['method_a_over_b_ratio'],a/b if b else None)
    intervals=bootstrap(delta,groups)
    for field,scale in [('paired_difference',1),('paired_difference_percentage_points',100)]:
        r=report[field]
        assert r['bootstrap_replicates']==2000 and r['seed']==20261019 and r['unit']=='group'
        assert r['n_queries']==len(delta) and r['n_resampling_units']==len(np.unique(groups))
        close(r['mean_difference'],scale*delta.mean()); close(r['ci95_percentile'],scale*intervals)


def check_method(report, arrays, groups, labels, with_excess=True, with_uncertainty=True):
    assert report['queries']==len(groups)==4096
    cov=arrays['coverage']; rec=arrays['recall']; cond=arrays['conditional_recall']
    assert rec.shape==cond.shape==(4096,6)
    budget_labels=list(map(str,arrays['budget_labels']))
    assert set(report['budgets'])==set(budget_labels) and len(budget_labels)==6
    close(report['mean_coverage'],cov.mean())
    close(report['rank_category_masses'],arrays['categories_15_250_2000_beyond_excluded'].mean(axis=0))
    assert report['rank_category_names']==['recovered_by_15','newly_recovered_16_to_250','newly_recovered_251_to_2000','eligible_beyond_2000','excluded']
    for j,label in enumerate(budget_labels):
        item=report['budgets'][label]; values=rec[:,j]; conditional=cond[:,j]; valid=np.isfinite(conditional)
        close(item['mean_unconditional_recall'],values.mean())
        close(item['mean_conditional_recall_query_mean'],conditional[valid].mean() if valid.any() else None)
        close(item['mean_conditional_recall_mass_weighted'],values.sum()/cov.sum() if cov.sum() else None)
        assert item['undefined_conditional_query_count']==(~valid).sum()
        for name,q in [('p05',.05),('p50',.5),('p95',.95),('p99',.99)]:
            close(item['query_recall_'+name],np.quantile(values,q))
        close(item['mean_requested_B_over_full_reference_count'],arrays['requested_budget_over_full_reference_count'][:,j].mean())
        close(item['mean_actual_B_over_eligible_reference_count'],arrays['actual_budget_over_eligible_reference_count'][:,j].mean())
    if with_uncertainty:
        _,counts=np.unique(groups,return_counts=True); uncertainty=report['uncertainty']
        assert uncertainty['seed']==20261019 and uncertainty['bootstrap_replicates']==2000
        assert uncertainty['query_count']==4096 and uncertainty['family_count']==len(counts) and uncertainty['largest_family_query_count']==counts.max()
    if with_excess:
        excess=arrays['top15_source_distance_excess']; finite=excess[np.isfinite(excess)]; er=report['false_neighbor_source_distance_excess']
        assert er['finite_values']==len(finite); close(er['mean'],finite.mean() if len(finite) else None)
        for label,q in [('p50',.5),('p95',.95),('p99',.99)]:close(er[label],np.quantile(finite,q) if len(finite) else None)
    if labels is None:
        assert 'cohorts' not in report
        return
    rows=report['cohorts']; assert {r['cohort'] for r in rows}==set(labels) and len(rows)==len(set(labels))
    for r in rows:
        mask=labels==r['cohort']; n=int(mask.sum()); assert r['queries']==n
        expected='unsupported_unknown' if r['cohort'].strip().lower() in UNKNOWN else 'unsupported_minimum_queries' if n<30 else 'scored'
        assert r['status']==expected
        if expected=='scored':
            close(r['mean_coverage'],cov[mask].mean()); close(r['mean_recall'],rec[mask].mean(axis=0)); close(r['p05_query_recall'],np.quantile(rec[mask],.05,axis=0))
        else:assert 'mean_recall' not in r


def panel_alias(panel, rows):
    size={524288:'512k',2000000:'2m',4000000:'4m'}[int(rows)]
    aliases={f'ref_train_{size}':f'ref-train-{size}',
             'ref-heldout':'ref_heldout_1000000',
             f'3x-train-{size}':'train_union_proj_3x',
             f'2x-train-{size}':'train_union_proj_3x'}
    canonical=aliases.get(panel,panel)
    assert canonical in {f'ref-train-{size}','ref_heldout_1000000','train_union_proj_3x'}
    return canonical


def bound_panel(summary, manifest, manifest_path):
    """Normalize names only after independently proving the source population."""
    identity=summary['comparison_identity']; n=int(identity['training_rows'])
    canonical=panel_alias(identity['reference_panel'],n)
    size={524288:'512k',2000000:'2m',4000000:'4m'}[n]
    train='train_'+size
    projected=[role for role,count in manifest['role_sizes'].items()
               if role.startswith('proj_') and count==2*n]
    assert len(projected)==1
    roles=([train] if canonical==f'ref-train-{size}' else ['ref_heldout']
           if canonical=='ref_heldout_1000000' else [train,projected[0]])
    source=summary['source_role_identity']
    assert source['manifest_id']==manifest['manifest_id']
    assert source['manifest_sha256']==sha(str(manifest_path))
    assert Path(source['manifest_path']).resolve()==Path(manifest_path).resolve()
    assert [item['role'] for item in source['reference_roles']]==roles
    all_ids=[]
    for role,item in zip(roles,source['reference_roles']):
        assert item['rows']==manifest['role_sizes'][role]
        for prefix,section,hashes in [('ids','role_id_arrays','role_id_sha256'),
                                      ('rows','role_arrays','role_array_sha256')]:
            p=Path(manifest[section][role]);p=p if p.is_absolute() else Path(manifest_path).parent/p
            assert Path(item[prefix+'_path']).resolve()==p.resolve()
            assert item[prefix+'_sha256']==manifest[hashes][role]
            bound(p,item[prefix+'_sha256'])
        all_ids.append(np.load(item['ids_path'],allow_pickle=False))
    ids=np.sort(np.concatenate(all_ids).astype(np.int64,copy=False))
    assert len(np.unique(ids))==len(ids)==identity['reference_count']
    digest=hashlib.sha256(str(ids.dtype).encode()+json.dumps(ids.shape).encode()+ids.tobytes()).hexdigest()
    assert digest==identity['reference_ids_set_sha256']
    return canonical


def audit(completion_path):
    completion=json.loads(completion_path.read_text())
    spec=load_json(completion['spec_path'],completion['spec_sha256'])
    assert completion['all_planned_executed'] and len(completion['method_reports'])==len(spec['scores'])==18
    registration=load_json(spec['reporting_registration_path'],spec['reporting_registration_sha256'])
    manifest=load_json(spec['role_manifest_path'],spec['role_manifest_sha256'])
    labels=np.load(bound(spec['cohort_labels_path'],spec['cohort_labels_sha256']),allow_pickle=False).astype(str)
    receipt=load_json(spec['cohort_receipt_path'],spec['cohort_receipt_sha256'])
    assert receipt['role_manifest_id']==manifest['manifest_id'] and receipt['role_manifest_sha256']==spec['role_manifest_sha256']
    assert receipt['outputs'][Path(spec['cohort_labels_path']).name]['sha256']==spec['cohort_labels_sha256']
    assert labels.shape==(4096,)
    def canonical_key(key):
        return (*key[:3],panel_alias(key[3],key[0]))
    expected_cells={canonical_key((x['training_rows'],x['method'],x['query_role'],x['reference_panel'])) for x in spec['planned_cells']}
    method_records={canonical_key(ast.literal_eval(k)):v for k,v in completion['method_reports'].items()}
    assert len(method_records)==len(completion['method_reports']) and expected_cells==set(method_records)
    loaded={}
    for entry in spec['scores']:
        key=tuple(entry[k] for k in ('training_rows','method','query_role','reference_panel'))
        p=bound(entry['summary_path'],entry['summary_sha256']); summary=json.loads(p.read_text())
        assert set(summary['arrays'])==set(entry['arrays_sha256'])
        arrays={name:np.load(bound(p.parent/filename,entry['arrays_sha256'][name]),allow_pickle=False)
                for name,filename in summary['arrays'].items()}
        groups=np.load(bound(entry['query_groups_path'],entry['query_groups_sha256']),allow_pickle=False)
        ids=np.load(entry['query_ids_path'],allow_pickle=False)
        normalized=np.ascontiguousarray(ids,dtype=np.int64)
        digest=hashlib.sha256(str(normalized.dtype).encode()+json.dumps(normalized.shape).encode()+normalized.tobytes()).hexdigest()
        assert digest==summary['comparison_identity']['query_ids_sha256']
        canonical=bound_panel(summary,manifest,Path(spec['role_manifest_path']))
        canonical_cell=(*key[:3],canonical)
        rec=method_records[canonical_cell]; report=load_json(rec['path'],rec['sha256'])
        if 'input_reference_panel' in rec:assert rec['input_reference_panel']==key[3]
        if 'canonical_reference_panel' in rec:
            assert rec['canonical_reference_panel']==canonical
            assert panel_alias(report['reference_panel'],key[0])==canonical
        elif 'reference_panel' in report:
            assert panel_alias(report['reference_panel'],key[0])==canonical
        binding=report['binding']
        assert binding.get('score_summary_sha256',binding.get('score_identity_sha256'))==entry['summary_sha256']
        for field,value in zip(('training_rows','method','query_role','reference_panel'),key):
            assert summary['comparison_identity'][field]==value
        check_method(report,arrays,groups,labels if entry['query_role']=='dev_queries' else None)
        normalized={**summary,'comparison_identity':{**summary['comparison_identity'],'reference_panel':canonical}}
        canonical_key=(*key[:3],canonical)
        assert canonical_key not in loaded
        loaded[canonical_key]=(arrays,groups,normalized)
    comparisons=load_json(completion['paired_comparisons_path'],completion['paired_comparisons_sha256'])
    expected={(524288,a,b,p,budget) for a,b in [('N2','U2-d'),('U2-n60','U2-d')]
              for p in {k[3] for k in loaded} for budget in [15,250,2000]}
    observed=set(); cohort_ci_count=0
    for comp in comparisons:
        n,a,b,p,budget=(comp[k] for k in ('training_rows','method_a','method_b','reference_panel','budget'))
        p=panel_alias(p,n)
        observed.add((n,a,b,p,budget)); aa,groups,sa=loaded[(n,a,'dev_queries',p)]; bb,gb,sb=loaded[(n,b,'dev_queries',p)]
        assert np.array_equal(groups,gb)
        for key,value in comp['comparison_identity'].items():
            if key=='reference_panel':value=panel_alias(value,n)
            assert sa['comparison_identity'][key]==sb['comparison_identity'][key]==value
        ja=int(np.flatnonzero(aa['budgets']==budget)[0]); jb=int(np.flatnonzero(bb['budgets']==budget)[0])
        left,right=aa['recall'][:,ja],bb['recall'][:,jb]
        check_effect(comp,left,right,groups)
        assert 'pilot' in comp['claim_scope'] and comp['query_role']=='dev_queries'
        rows=comp['cohort_comparisons']; assert len(rows)==len(set(labels)) and {r['cohort'] for r in rows}==set(labels)
        for row in rows:
            mask=labels==row['cohort']; count=int(mask.sum()); _,counts=np.unique(groups[mask],return_counts=True)
            assert row['query_count']==count and row['family_count']==len(counts) and row['largest_family_query_count']==counts.max()
            status='unsupported_unknown' if row['cohort'].strip().lower() in UNKNOWN else 'unsupported_minimum_queries' if count<30 else 'scored'
            assert row['status']==status
            if status=='scored':check_effect(row['effect'],left[mask],right[mask],groups[mask]); cohort_ci_count+=1
            else:assert 'effect' not in row
    assert observed==expected and len(comparisons)==len(expected)==18
    gaps=load_json(completion['fitted_unseen_descriptive_gaps_path'],completion['fitted_unseen_descriptive_gaps_sha256'])
    seen=set()
    for gap in gaps:
        key=tuple(gap[k] for k in ('training_rows','method','reference_panel'));assert key not in seen; seen.add(key)
        n,m,p=key;p=panel_alias(p,n); dev=loaded[(n,m,'dev_queries',p)][0]; fit=loaded[(n,m,'fitted_train_prefix4096',p)][0]
        assert np.array_equal(dev['budget_labels'],fit['budget_labels']) and set(gap['budgets'])==set(dev['budget_labels'])
        for j,label in enumerate(dev['budget_labels']):
            d,f=dev['recall'][:,j].mean(),fit['recall'][:,j].mean(); g=gap['budgets'][str(label)]
            close(g['dev_mean_recall'],d);close(g['fitted_prefix_mean_recall'],f);close(g['fitted_minus_dev_percentage_points'],100*(f-d))
    assert len(seen)==len(gaps)==9
    return {'completion':{'path':str(completion_path),'sha256':sha(str(completion_path))},'axis':spec['cohort_axis'],
            'method_reports_checked':18,'budgets_per_method':6,'paired_comparisons_checked':18,
            'cohort_paired_intervals_checked':cohort_ci_count,'fitted_descriptive_gaps':9,'status':'passed'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--completion',type=Path,action='append')
    a=p.parse_args()
    paths=a.completion or [ROOT/'reports/development'/f'openalex-rowwise512k-{axis}-batch-{version}/completion-manifest.json'
                          for axis,version in [('field','v5'),('type','v5')]]
    result={'schema':'manager-development-report-review-v1','status':'passed','reports':[audit(path) for path in paths],
            'reviewer':{'path':__file__,'sha256':sha(__file__)},'bootstrap_implementation':'cluster sums/counts with batched seed20261019 draws; 2000 replicates, pooled query mean, pointwise percentile95',
            'numeric_tolerance':1e-12,'test_queries_or_vectors_opened':False,
            'scope':'Only the explicitly listed completion manifests; raw-year reports do not fulfill the registered year-bin axis.'}
    with a.output.open('x') as f:json.dump(result,f,indent=2,sort_keys=True)
    print(json.dumps(result))
