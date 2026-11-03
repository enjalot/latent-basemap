"""Audit the combined OpenAlex recipe replacement against its historical run."""
import json
from pathlib import Path
import sys
import numpy as np
from .bootstrap import ROOT, OLD, sha, write
from .compare_ranking import reviewed_panels, bound_array, effect
from .evidence import old_arrays
from experiments.benchmark_20261019.metrics import _canonical_reference_panel


def run(key):
    panels,review=reviewed_panels(key)
    fit_path=ROOT/'correction'/key/'fit_receipt.json'
    fit=json.loads(fit_path.read_text())
    n=fit['binding']['train_rows'];method=f"N{fit['binding']['dimension']}"
    inventory_path=OLD/'reports/accepted-results/2m-2d-final-v1/export-v8/evidence-inventory.json'
    inventory=json.loads(inventory_path.read_text())
    cohort_path=ROOT/'reports/research-cohort-registry-v1.json'
    cohort=next(r for r in json.loads(cohort_path.read_text()) if r['dataset']=='openalex-denseon')
    groups={r:bound_array(v['groups']) for r,v in cohort['query_roles'].items()}
    results=[]
    for (role,panel),(summary,arrays,bindings) in panels.items():
        candidates=[]
        for old in inventory['panels']:
            if (old['panel_kind']=='public' and old['dataset']=='openalex-denseon'
                    and old['training_rows']==n and old['method']==method
                    and _canonical_reference_panel(old['reference_panel'])==panel):
                path=Path(old['summary']['path']);assert sha(path)==old['summary']['sha256']
                s=json.loads(path.read_text())
                if s['comparison_identity']['query_role']==role:candidates.append((old,path,s))
        assert len(candidates)==1
        old,path,previous=candidates[0]
        for field in ('query_ids_sha256','reference_ids_set_sha256','truth_identity_sha256','reference_count','training_rows','map_dimensions'):
            assert summary['comparison_identity'][field]==previous['comparison_identity'][field]
        prior=old_arrays(old,path)
        np.testing.assert_array_equal(arrays['budget_labels'],prior['budget_labels'])
        new_ties=bound_array(bindings['score_array_files']['rank_tie_count'])
        new_weights=bound_array(bindings['score_array_files']['truth_weights'])
        results.append(dict(query_role=role,reference_panel=panel,old_summary=old['summary'],new_summary=bindings['summary'],
            budgets={label:effect(arrays['recall'][:,j],prior['recall'][:,j],groups[role]) for j,label in enumerate(arrays['budget_labels'].tolist())},
            true_neighbor_mass_in_map_distance_ties=dict(historical=float(prior['truth_weights'][prior['rank_tie_count']>1].sum()/prior['truth_weights'].sum()),
                                                        corrected=float(new_weights[new_ties>1].sum()/new_weights.sum()))))
    result=dict(schema='common-recipe-replacement-development-comparison-v1',status='complete',dataset='openalex-denseon',
                training_rows=n,method=method,fit_receipt=dict(path=str(fit_path),sha256=sha(fit_path)),
                corrected_score_review=review,inventory_sha256=sha(inventory_path),cohort_registry_sha256=sha(cohort_path),
                panels=results,realized_updates=fit['realized_positive_lr_updates'],fit_seconds=fit['fit_seconds'],
                interpretation='Combined recipe and inference-path correction; does not isolate training dose, sampler, learning rate, seed, or precision.',
                claim_scope='512K qualification only' if n==524288 else 'same-condition development comparison; not fresh sealed confirmation',
                bootstrap='2000 whole-query-family draws, seed20261019; 95% pointwise intervals conditional on trained models and fixed references',
                sealed_test_opened=False)
    output=ROOT/'reports'/f'{key}-historical-comparison.json'
    assert not output.exists()
    write(output,result)
    print(json.dumps({'status':'complete','panels':len(results),'output':str(output)}))


if __name__=='__main__':
    run(sys.argv[1])
