"""Versioned test-report reviewer with exact panel names for 512K/2M/4M reports."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from .review_development_reports import ROOT, sha, bound, load_json, close, bootstrap, check_effect, check_method


def review(dataset=None, *, completion_path=None, expected_methods=None):
    cp=Path(completion_path) if completion_path is not None else ROOT/f'test-reports-v4/{dataset}/512k/completion-manifest.json'
    c=json.loads(cp.read_text())
    dataset=c['dataset_id'] if dataset is None else dataset
    spec=load_json(c['spec_path'],c['spec_sha256'])
    manifest=load_json(c['role_manifest_path'],c['role_manifest_sha256'])
    audit=load_json(c['role_audit_path'],c['role_audit_sha256'])
    assert audit['status']=='passed' and not audit.get('failures') and audit['manifest_sha256']==c['role_manifest_sha256']
    assert c['dataset_id']==dataset==manifest['dataset_id'] and c['query_count']==4096
    group=audit['query_identity_groups']['test_queries']
    groups=np.load(bound(group['path'],group['sha256']),allow_pickle=False)
    assert len(np.unique(groups))==c['family_count']
    loaded={}; methods=set(expected_methods) if expected_methods is not None else ({'N2','U2-d','U2-n60'} if dataset=='openalex-denseon' else {'N2'})
    n=int(c['training_rows']); sizes={524288:'512k',2000000:'2m',4000000:'4m'}
    assert n in sizes and methods
    freeze=load_json(ROOT/'registrations/evaluation-freeze-v1.json','794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09')
    for method in methods: assert {'dataset':dataset,'method':method,'training_size':n} in freeze['cells']
    panels={524288:{'ref-train-512k','ref_heldout_1000000','train_union_proj_3x'},2000000:{'ref_train_2m','ref_heldout_1000000','train_union_proj_3x_2m'},4000000:{'ref_train_4m','ref_heldout_1000000','train_union_proj_3x_4m'}}[n]
    assert len(c['scores'])==len(spec['scores'])==len(methods)*3
    for entry in spec['scores']:
        method,panel=entry['method'],entry['reference_panel'];key=(method,panel)
        assert key not in loaded and method in methods and panel in panels
        p=bound(entry['summary_path'],entry['summary_sha256']); summary=json.loads(p.read_text())
        assert set(entry['arrays_sha256'])==set(summary['arrays'])
        arrays={k:np.load(bound(p.parent/f,entry['arrays_sha256'][k]),allow_pickle=False) for k,f in summary['arrays'].items()}
        item=c['scores'][f'{method}-{panel}.json'];report=load_json(item['path'],item['sha256'])
        assert report['binding']['summary_sha256']==entry['summary_sha256']
        assert report['binding']['group_ids_path']==group['path'] and report['binding']['group_ids_sha256']==group['sha256']
        assert report['query_role']=='test_queries' and report['training_rows']==n
        assert summary['comparison_identity']['training_rows']==n
        assert summary['comparison_identity']['method']==method
        assert summary['comparison_identity']['reference_panel']==panel
        assert summary['comparison_identity']['query_role']=='test_queries'
        assert all(x['status']=='pending_metadata_labels' for x in report['cohorts'].values())
        cleaned={k:v for k,v in report.items() if k!='cohorts'}
        check_method(cleaned,arrays,groups,None,with_excess=False)
        for i,label in enumerate(arrays['budget_labels']):
            close(report['budgets'][str(label)]['absolute_recall_ci95_family_bootstrap'],bootstrap(arrays['recall'][:,i],groups))
        loaded[key]=(arrays,summary)
    pairs=load_json(c['paired_comparisons_path'],c['paired_comparisons_sha256'])
    registration=load_json(ROOT/'registrations/reporting-v1.json','59d55f7b5762fb23c07405301a9b117a3feeecada95fb55123185d7de7f3ca7c')
    expected={(r['candidate'],r['control'],p,budget) for r in registration['comparisons'] if r['candidate'] in methods and r['control'] in methods for p in panels for budget in registration['primary_budgets']}
    seen=set()
    for comp in pairs:
        a,b,p,budget=[comp[k] for k in ('method_a','method_b','reference_panel','budget')]
        assert (a,b,p,budget) not in seen;seen.add((a,b,p,budget))
        left,ls=loaded[(a,p)];right,rs=loaded[(b,p)]
        for k,value in comp['comparison_identity'].items():assert value==ls['comparison_identity'][k]==rs['comparison_identity'][k]
        ia=int(np.flatnonzero(left['budgets']==budget)[0]);ib=int(np.flatnonzero(right['budgets']==budget)[0])
        check_effect(comp,left['recall'][:,ia],right['recall'][:,ib],groups)
        assert comp['query_role']=='test_queries' and comp['training_rows']==n
        if n==524288: assert 'pilot' in comp['claim_scope']
    assert seen==expected
    return {'dataset':dataset,'status':'passed','completion':{'path':str(cp),'sha256':sha(str(cp))},
            'method_panels':len(loaded),'absolute_family_intervals':len(loaded)*6,'paired_family_intervals':len(pairs),
            'queries':4096,'families':len(np.unique(groups)),'cohorts':'pending separate metadata report'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--completion',type=Path,action='append');p.add_argument('--methods',nargs='+');a=p.parse_args()
    if a.completion and not a.methods: p.error('--completion requires an explicit expected --methods set')
    reviews=([review(completion_path=path,expected_methods=a.methods) for path in a.completion]
             if a.completion else [review(d) for d in ['openalex-denseon','minilm-wikipedia-en']])
    result={'schema':'manager-test-report-review-v2','status':'passed','reports':reviews,
            'reviewer':{'path':__file__,'sha256':sha(__file__)},
            'bootstrap_reviewer':{'path':str(Path(__file__).with_name('review_development_reports.py')),'sha256':sha(str(Path(__file__).with_name('review_development_reports.py')))},
            'source_vectors_or_test_coordinates_opened':False,'saved_test_scores_read':True,
            'scope':'Summary arithmetic, all six absolute recall intervals per panel and all registered primary paired intervals; independent cluster sums/counts; fixed-model pointwise uncertainty.'}
    with a.output.open('x') as f:json.dump(result,f,indent=2,sort_keys=True)
    print(json.dumps(result))
