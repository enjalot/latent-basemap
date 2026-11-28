"""Paired development decisions with frozen query families and source cohorts."""
from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime
import sys
import numpy as np
from .bootstrap import ROOT, OLD, sha, write
from .evidence import old_arrays
from experiments.benchmark_20261019.metrics import _canonical_reference_panel
from experiments.benchmark_20261019.review_development_reports import bootstrap


def bound_array(record):
    assert sha(record['path']) == record['sha256']
    return np.load(record['path'], allow_pickle=False)


def reviewed_panels(key):
    path = ROOT/'reports/score-reviews'/key/'review.json'
    review = json.loads(path.read_text())
    assert review['status']=='passed' and not review['failures']
    panels={}
    for p in review['panels']:
        assert sha(p['summary']['path'])==p['summary']['sha256']
        summary=json.loads(Path(p['summary']['path']).read_text())
        ci=summary['comparison_identity']
        assert ci['query_role'] in ('dev_queries','fitted_train_prefix4096')
        arrays={n:bound_array(p['score_array_files'][n]) for n in ('recall','budget_labels','top15_source_distance_excess')}
        panels[(ci['query_role'],_canonical_reference_panel(ci['reference_panel']))]=(summary,arrays,p)
    return panels,dict(path=str(path),sha256=sha(path))


def effect(a,b,groups):
    interval=bootstrap(a-b,groups)
    return dict(candidate_mean=float(a.mean()),control_mean=float(b.mean()),
                difference_pp=float(100*(a-b).mean()),ci95_pp=(100*interval).tolist(),
                queries=len(a),families=len(np.unique(groups)))


def parent_effect(values,parent,groups,arm):
    result=effect(values,parent,groups)
    mean,parent_mean=result.pop('candidate_mean'),result.pop('control_mean')
    result.update({f'{arm}_mean':mean,'frozen_parent_mean':parent_mean})
    return result


def parent_panels(dataset, training_rows, fit_path):
    """Resolve the exact frozen parent, never the historical OpenAlex recipe."""
    fit_path = Path(fit_path)
    digest = sha(fit_path)
    if dataset == 'openalex-denseon':
        assert fit_path.parent.parent == ROOT/'correction'
        panels, evidence = reviewed_panels(fit_path.parent.name)
        for summary, _, _ in panels.values():
            assert summary['identity']['config']['user']['fit_receipt_sha256'] == digest
        return panels, evidence
    inventory_path = OLD/'reports/accepted-results/2m-2d-final-v1/export-v8/evidence-inventory.json'
    inventory = json.loads(inventory_path.read_text())
    panels = {}
    for p in inventory['panels']:
        if (p['panel_kind'] != 'public' or p['dataset'] != dataset
                or p['training_rows'] != training_rows or p['method'] != 'N2'):
            continue
        path = Path(p['summary']['path'])
        assert sha(path) == p['summary']['sha256']
        summary = json.loads(path.read_text())
        ci = summary['comparison_identity']
        assert ci['query_role'] in ('dev_queries', 'fitted_train_prefix4096')
        user = summary['identity']['config']['user']
        assert digest in (user.get('fit_receipt_sha256'), user.get('fit_complete_receipt_sha256'))
        key = ci['query_role'], _canonical_reference_panel(ci['reference_panel'])
        assert key not in panels
        panels[key] = summary, old_arrays(p, path), p
    assert len(panels) == 6
    return panels, dict(path=str(inventory_path), sha256=sha(inventory_path))


def run(candidate_key,control_key):
    candidate=json.loads((ROOT/'research'/candidate_key/'fit_receipt.json').read_text())
    control=json.loads((ROOT/'research'/control_key/'fit_receipt.json').read_text())
    a,b=candidate['binding'],control['binding']
    assert a['arm']=='source_verified_relative_ranking' and b['arm']=='matched_extra_training_control'
    for field in ('dataset','train_rows','constructor','parent_fit_sha256','parent_model_sha256',
                  'triplet_receipt_sha256','seed','additional_updates','role_manifest_sha256'):
        assert a[field]==b[field],f'unmatched arms: {field}'
    registry_path=ROOT/'reports/research-cohort-registry-v1.json'
    cohorts=next(x for x in json.loads(registry_path.read_text()) if x['dataset']==a['dataset'])
    assert cohorts['role_manifest']['sha256']==a['role_manifest_sha256']
    groups={role:bound_array(info['groups']) for role,info in cohorts['query_roles'].items()}
    labels={axis:bound_array(info['labels']) for axis,info in cohorts['cohorts'].items()}
    ap,ar=reviewed_panels(candidate_key);bp,br=reviewed_panels(control_key)
    pp,pr=parent_panels(a['dataset'],a['train_rows'],candidate['spec']['parent_fit'])
    assert ap.keys()==bp.keys()==pp.keys() and len(ap)==6
    assert all(p[2]['coordinate_identity']['status']=='passed' for p in [*ap.values(),*bp.values()])
    assert candidate['model_parameter_count']==control['model_parameter_count']
    results=[]
    for key in ap:
        sa,aa,_=ap[key];sb,ab,_=bp[key];sp,pa,_=pp[key]
        for field in ('query_ids_sha256','reference_ids_set_sha256','truth_identity_sha256','reference_count','training_rows','map_dimensions'):
            assert sa['comparison_identity'][field]==sb['comparison_identity'][field]==sp['comparison_identity'][field]
        np.testing.assert_array_equal(aa['budget_labels'],ab['budget_labels'])
        np.testing.assert_array_equal(aa['budget_labels'],pa['budget_labels'])
        budgets=aa['budget_labels'].tolist(); role,panel=key
        row=dict(query_role=role,reference_panel=panel,
                 budgets={label:effect(aa['recall'][:,j],ab['recall'][:,j],groups[role]) for j,label in enumerate(budgets)})
        row['candidate_vs_frozen_parent']={label:parent_effect(aa['recall'][:,j],pa['recall'][:,j],groups[role],'candidate') for j,label in enumerate(budgets)}
        row['control_vs_frozen_parent']={label:parent_effect(ab['recall'][:,j],pa['recall'][:,j],groups[role],'control') for j,label in enumerate(budgets)}
        idx=budgets.index('B250')
        row['zero_B250_query_fraction_change']=float((aa['recall'][:,idx]==0).mean()-(ab['recall'][:,idx]==0).mean())
        if role=='dev_queries':
            # Fixed source-radius cohorts use the same source truth for both maps.
            cutoff=Path(sa['truth_dir'])/'source-cutoff.f32.npy'
            assert sha(cutoff)==sa['identity']['truth_artifact_sha256'][str(cutoff)]
            radius=np.load(cutoff,allow_pickle=False)
            density=np.empty(len(radius),dtype='<U16')
            for q,positions in enumerate(np.array_split(np.argsort(radius,kind='stable'),5)):
                density[positions]=f'quintile_{q+1}'
            row['cohorts']=[]
            for axis,axis_labels in {**labels,'source_radius_quintile':density}.items():
                for value in np.unique(axis_labels):
                    mask=axis_labels==value;count=int(mask.sum())
                    unknown=str(value).strip().lower() in ('','unknown','__unknown__','none','null','n/a','na')
                    item=dict(axis=axis,value=str(value),queries=count,status='unsupported' if unknown or count<30 else 'scored')
                    if item['status']=='scored':
                        item['B250']=effect(aa['recall'][mask,idx],ab['recall'][mask,idx],groups[role][mask])
                        item['candidate_vs_frozen_parent_B250']=parent_effect(aa['recall'][mask,idx],pa['recall'][mask,idx],groups[role][mask],'candidate')
                    row['cohorts'].append(item)
        results.append(row)
    reg=json.loads((ROOT/'reports/flat-ranking-registration-v1.json').read_text())
    gates=reg['decision']
    primary=next(r for r in results if r['query_role']=='dev_queries' and r['reference_panel']=='ref_heldout_1000000')
    speed=candidate['forward_benchmark']['median_milliseconds']/control['forward_benchmark']['median_milliseconds']
    checks=dict(B250_gain=primary['budgets']['B250']['difference_pp']>=gates['minimum_B250_gain_pp'],
                B15_gain=primary['budgets']['B15']['difference_pp']>=gates['minimum_B15_gain_pp'],
                B250_positive_interval=primary['budgets']['B250']['ci95_pp'][0]>0,
                B2000_retention=primary['budgets']['B2000']['difference_pp']>=-gates['maximum_B2000_loss_pp'],
                supported_cohort_retention=all(c['B250']['difference_pp']>=-gates['maximum_supported_cohort_B250_loss_pp'] for c in primary['cohorts'] if c['status']=='scored'),
                zero_recovery_tail=primary['zero_B250_query_fraction_change']<=gates['maximum_zero_B250_query_fraction_increase'],
                inference_cost=speed<=gates['maximum_inference_latency_ratio'])
    fit_jobs=[json.loads((ROOT/'jobs'/k/'receipt.json').read_text()) for k in (candidate_key,control_key)]
    cpu_jobs=[]
    for k in (candidate_key,control_key):
        plan=json.loads((ROOT/'reports'/f'{k}-score-plan.json').read_text())
        job_ids=[json.loads(Path(p).read_text())['id'] for p in plan['jobs']]
        job_ids += [f'{k}-review',f'{k}-score-review-v1']
        cpu_jobs += [json.loads((ROOT/'jobs'/j/'receipt.json').read_text()) for j in job_ids]
    assert all(j['status']=='complete' for j in fit_jobs+cpu_jobs)
    first=min(datetime.fromisoformat(j['started_utc']) for j in fit_jobs)
    last=max(datetime.fromisoformat(j['ended_utc']) for j in fit_jobs+cpu_jobs)
    mined=json.loads(Path(candidate['spec']['triplet_receipt']).read_text())
    costs=dict(parent_fit_seconds=json.loads(Path(candidate['spec']['parent_fit']).read_text())['fit_seconds'],
               training_only_mining_seconds=mined['elapsed_seconds'],
               incremental_gpu_job_seconds=sum(j['gpu_stage_seconds'] for j in fit_jobs),
               cpu_evaluation_worker_seconds=sum(j['cpu_seconds'] for j in cpu_jobs),
               pair_started_utc=first.isoformat(),pair_reviewed_utc=last.isoformat(),
               pair_elapsed_wall_seconds=(last-first).total_seconds(),
               wall_scope='First matched fit start through final score review; includes queueing and CPU/GPU overlap, excludes earlier pool preparation.',
               model_parameters=candidate['model_parameter_count'],
               max_peak_allocated_vram_bytes=max(candidate['torch_peak_allocated_bytes'],control['torch_peak_allocated_bytes']),
               auxiliary_calls=dict(candidate=candidate['auxiliary_calls'],control=control['auxiliary_calls']))
    out=ROOT/'reports'/f'{a["dataset"]}-{a["train_rows"]}-ranking-comparison-v1.json'
    assert not out.exists()
    write(out,dict(schema='flat-ranking-paired-development-comparison-v1',status='complete',
                   candidate=candidate_key,control=control_key,score_reviews=[ar,br],
                   frozen_parent=dict(fit_receipt=candidate['spec']['parent_fit'],fit_sha256=a['parent_fit_sha256'],evidence=pr),
                   cohort_registry_sha256=sha(registry_path),registration_sha256=sha(ROOT/'reports/flat-ranking-registration-v1.json'),
                   dataset=a['dataset'],training_rows=a['train_rows'],panels=results,
                   bootstrap=dict(replicates=2000,seed=20261019,unit='whole query family; query-weighted mean',
                                  interval='95% pointwise percentile, conditional on trained models and fixed references'),
                   primary_panel_checks=checks,all_primary_checks_passed=all(checks.values()),
                   decision_scope='numerical qualification only' if a['train_rows']==524288 else 'single-condition development result; inspect all reference panels before advancing',
                   inference_latency_ratio=speed,
                   incremental_fit_seconds=dict(candidate=candidate['fit_seconds'],control=control['fit_seconds']),
                   measured_costs=costs,
                   training_coordinate_diagnostics=dict(candidate_coincident_triplet_fraction=candidate['auxiliary_coincident_triplet_fraction'],
                                                        control_coincident_triplet_fraction=control['auxiliary_coincident_triplet_fraction'],
                                                        coordinate_dtype=candidate['auxiliary_coordinate_dtype'],
                                                        candidate_final_model_precision_probe=candidate['training_pool_precision_probe'],
                                                        control_final_model_precision_probe=control['training_pool_precision_probe'],
                                                        note='Fraction of auxiliary triplets with all three model coordinates numerically equal during training; diagnostic only, no gate changed.'),
                   frozen_parent_cost_excluded_from_incremental_cost=True,sealed_test_opened=False))
    print(json.dumps({'dataset':a['dataset'],'rows':a['train_rows'],'checks':checks,'output':str(out)}))


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2])
