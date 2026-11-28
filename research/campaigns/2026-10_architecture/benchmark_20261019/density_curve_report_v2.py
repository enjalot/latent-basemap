"""Registered descriptive report for the fixed 2M OpenAlex density curve.

This adapter summarizes already-reviewed exact scorer outputs at three nested
projection prefixes. It does not score maps or pair distinct truth populations.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .metrics import paired_query_bootstrap
from .truth import array_sha256

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
EXPECTED_PREFIXES = (1_000_000, 2_000_000, 4_000_000)
EXPECTED_LABELS = ('B15', 'B250', 'B2000', 'fraction_0.01pct', 'fraction_0.1pct', 'fraction_1pct')
SEED, REPLICATES = 20261019, 2000

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8 << 20),b''): h.update(block)
    return h.hexdigest()

def bound_json(binding):
    path=Path(binding['path']).resolve()
    if file_sha(path)!=binding['sha256']: raise ValueError(f'JSON binding changed: {path}')
    return json.loads(path.read_text())

def array_digest(values):
    return array_sha256(np.asarray(values))

def load_bound_array(summary_path,binding,verify_hash=True):
    path=Path(binding['path'])
    path=(path if path.is_absolute() else Path(summary_path).parent/path).resolve()
    if verify_hash and file_sha(path)!=binding['sha256']: raise ValueError(f'array binding changed: {path}')
    arr=np.load(path,mmap_mode='r',allow_pickle=False)
    if list(arr.shape)!=binding.get('shape') or arr.dtype.str!=binding.get('dtype'):
        raise ValueError(f'array metadata mismatch: {path}')
    return arr,path

def _shared(spec):
    reg=bound_json(spec['registration'])
    density=reg.get('additional_density_panel',{})
    if (reg.get('schema')!='benchmark-development-reporting-v1'
        or density.get('model_training_rows')!=2_000_000 or density.get('fixed_model') is not True
        or density.get('reference_role')!='proj_4m'
        or tuple(density.get('nested_reference_counts',()))!=EXPECTED_PREFIXES
        or reg.get('uncertainty',{}).get('bootstrap_replicates')!=REPLICATES
        or reg.get('uncertainty',{}).get('seed')!=SEED
        or reg.get('cohorts',{}).get('minimum_queries')!=30):
        raise ValueError('reporting-v1 does not match the registered density curve')
    mp=Path(spec['role_manifest']['path']).resolve(); manifest=bound_json(spec['role_manifest'])
    if manifest.get('identity_status')!='verified' or manifest.get('dataset_id')!='openalex-denseon':
        raise ValueError('expected verified OpenAlex rowwise manifest')
    audit=bound_json(spec['role_audit'])
    if (audit.get('status')!='passed' or audit.get('failures')
        or audit.get('manifest_id')!=manifest.get('manifest_id')
        or audit.get('manifest_sha256')!=spec['role_manifest']['sha256']
        or Path(audit.get('manifest_path','')).resolve()!=mp):
        raise ValueError('role audit is not for the bound role manifest')
    cohort_audit=bound_json(spec['field_cohort_audit'])
    if cohort_audit.get('status')!='passed' or cohort_audit.get('failures'):
        raise ValueError('field cohort audit is not accepted')
    cohort_entries=[x for x in cohort_audit.get('receipts',[])
                    if x.get('dataset')=='openalex-denseon']
    if len(cohort_entries)!=1 or cohort_entries[0].get('receipt')!=spec['field_cohort_receipt']:
        raise ValueError('field cohort audit does not bind the exact OpenAlex cohort receipt')
    fit_review=bound_json(spec['fit_review'])
    coordinate_review=bound_json(spec['coordinate_review'])
    if (fit_review.get('status')!='passed' or fit_review.get('failures')
        or fit_review.get('test_queries_opened') is not False):
        raise ValueError('accepted N2 fit review required')
    if (coordinate_review.get('status')!='passed' or coordinate_review.get('failures')
        or coordinate_review.get('source_vectors_read') is not False
        or coordinate_review.get('dataset_id')!='openalex-denseon'
        or coordinate_review.get('method_id')!='N2'
        or coordinate_review.get('training_rows')!=2_000_000
        or coordinate_review.get('dimension')!=2
        or coordinate_review.get('query_role')!='dev_queries'):
        raise ValueError('accepted exact N2 coordinate review required')
    if (coordinate_review.get('fit_review')!=spec['fit_review']
        or coordinate_review.get('manifest',{}).get('sha256')!=spec['role_manifest']['sha256']
        or coordinate_review.get('role_audit',{}).get('sha256')!=spec['role_audit']['sha256']):
        raise ValueError('coordinate review is not bound to the accepted fit and role identities')
    def role_file(section,hashsection):
        p=Path(manifest[section]['dev_queries'])
        p=(p if p.is_absolute() else mp.parent/p).resolve()
        if file_sha(p)!=manifest[hashsection]['dev_queries']: raise ValueError(f'role artifact changed: {p}')
        return p
    ids_path=role_file('role_id_arrays','role_id_sha256')
    rows_path=role_file('role_arrays','role_array_sha256')
    ids=np.load(ids_path,mmap_mode='r',allow_pickle=False)
    rows=np.load(rows_path,mmap_mode='r',allow_pickle=False)
    if ids.shape!=(4096,) or rows.shape!=(4096,): raise ValueError('dev role must contain 4096 aligned rows')
    groups_binding=audit['query_identity_groups']['dev_queries']
    groups_path=Path(groups_binding['path']).resolve()
    if file_sha(groups_path)!=groups_binding['sha256']: raise ValueError('identity groups changed')
    groups=np.load(groups_path,mmap_mode='r',allow_pickle=False)
    if groups.shape!=(4096,) or len(np.unique(groups))!=groups_binding.get('components'):
        raise ValueError('identity-group sidecar metadata mismatch')
    cohort=bound_json(spec['field_cohort_receipt'])
    if (cohort.get('role_manifest',{}).get('manifest_id')!=manifest['manifest_id']
        or cohort.get('role_manifest',{}).get('sha256')!=spec['role_manifest']['sha256']
        or Path(cohort.get('role_manifest',{}).get('path','')).resolve()!=mp):
        raise ValueError('field labels are not bound to current role manifest')
    field_info=cohort['roles']['dev_queries']['dimensions']['field']['labels']
    field_path=Path(field_info['path']).resolve()
    if file_sha(field_path)!=field_info['sha256']: raise ValueError('field cohort labels changed')
    fields=np.load(field_path,mmap_mode='r',allow_pickle=False)
    if fields.shape!=(4096,): raise ValueError('expected one field label per dev query')
    return {'registration':reg,'manifest':manifest,'manifest_path':mp,
            'manifest_sha256':spec['role_manifest']['sha256'],'audit':audit,
            'fit_review':spec['fit_review'],'coordinate_review':spec['coordinate_review'],
            'coordinate_review_data':coordinate_review,
            'field_cohort_audit':spec['field_cohort_audit'],
            'ids_path':ids_path,'ids_file_sha':file_sha(ids_path),
            'ids_content_sha_int64':array_digest(ids.astype(np.int64,copy=False)),
            'rows_path':rows_path,'rows_file_sha':file_sha(rows_path),
            'groups_path':groups_path,'groups_sha':groups_binding['sha256'],
            'groups':groups,'field_path':field_path,'field_sha':field_info['sha256'],
            'fields':fields,'cohort_binding':spec['field_cohort_receipt']}

def _panel(spec_panel,prefix,shared,metadata_only=False):
    sp=Path(spec_panel['summary']['path']).resolve()
    summary=bound_json(spec_panel['summary'])
    review=bound_json(spec_panel['accepted_output_review'])
    if (review.get('schema')!='benchmark-density-score-manager-output-review-v1'
        or review.get('status')!='passed' or review.get('failures')
        or review.get('all_saved_array_hashes_and_headers_checked') is not True
        or review.get('summary',{}).get('path')!=str(sp)
        or review.get('summary',{}).get('sha256')!=spec_panel['summary']['sha256']):
        raise ValueError('score is not covered by a passing exact-output review')
    ident=summary['comparison_identity']
    coord=summary.get('coordinate_receipt',{})
    expected={'dataset_id':'openalex-denseon','method':'N2','training_rows':2_000_000,
              'map_dimensions':2,'query_role':'dev_queries','reference_role':'proj_4m',
              'reference_count':prefix,'reference_prefix_rows':prefix,
              'manifest_id':shared['manifest']['manifest_id'],
              'manifest_sha256':spec_panel['manifest_sha256'],
              'query_ids_sha256':shared['ids_content_sha_int64']}
    for key,value in expected.items():
        if ident.get(key)!=value: raise ValueError(f'density identity mismatch for {key}')
    coord_review=shared['coordinate_review_data']
    coordinate_sha=coord_review['fit_receipt']['sha256']
    expected_coordinate={'coordinate_receipt_sha256':coordinate_sha}
    for key,value in expected_coordinate.items():
        if ident.get(key)!=value: raise ValueError(f'density model-coordinate identity mismatch for {key}')
    if coord.get('sha256')!=coordinate_sha:
        raise ValueError('summary names a different accepted model coordinate receipt')
    if coord.get('path')!=coord_review['fit_receipt']['path']:
        raise ValueError('summary coordinate receipt path differs from accepted coordinate review')
    if file_sha(coord['path'])!=coord['sha256']:
        raise ValueError('fixed model coordinate receipt changed')
    qai=summary.get('query_artifact_identity',{})
    rai=summary.get('reference_artifact_identity',{})
    if qai.get('coordinate_sha256')!=coord_review['coordinates']['dev_queries']['sha256']:
        raise ValueError('query coordinates differ from the accepted fixed model')
    if rai.get('coordinate_sha256')!=coord_review['coordinates']['proj_4m']['sha256']:
        raise ValueError('reference coordinates differ from the accepted fixed model')
    if ident.get('reference_panel')!=f'proj_4m_prefix_{prefix}': raise ValueError('wrong density prefix')
    if summary.get('schema')!='benchmark-density-curve-score-v1' or summary.get('status')!='complete':
        raise ValueError('score summary is not complete')
    if summary.get('test_vectors_opened') is not False: raise ValueError('test vector access is prohibited')
    arrays={}
    for key,info in summary['array_artifacts'].items():
        arrays[key],_=load_bound_array(sp,info,verify_hash=not metadata_only)
    if tuple(map(str,arrays['budget_labels'].tolist()))!=EXPECTED_LABELS:
        raise ValueError('score budget labels differ from registration')
    if arrays['recall'].shape!=(4096,6) or arrays['coverage'].shape!=(4096,):
        raise ValueError('score array shape mismatch')
    if summary.get('cohort_receipt',{}).get('label_sha256')!=shared['field_sha']:
        raise ValueError('score used different field labels')
    if summary.get('role_audit',{}).get('sha256')!=spec_panel['role_audit_sha256']:
        raise ValueError('score used a different role audit')
    role_artifacts=summary.get('source_role_artifacts',{})
    if (role_artifacts.get('query_rows_sha256')!=shared['manifest']['role_array_sha256']['dev_queries']
        or role_artifacts.get('query_ids_sha256')!=shared['manifest']['role_id_sha256']['dev_queries']
        or role_artifacts.get('reference_rows_sha256')!=shared['manifest']['role_array_sha256']['proj_4m']
        or role_artifacts.get('reference_ids_sha256')!=shared['manifest']['role_id_sha256']['proj_4m']):
        raise ValueError('score role selectors or IDs are not bound to the current role manifest')
    p=Path(shared['manifest']['role_id_arrays']['proj_4m'])
    if not p.is_absolute(): p=shared['manifest_path'].parent/p
    proj_ids=np.load(p.resolve(),mmap_mode='r',allow_pickle=False)
    prefix_id_set=array_sha256(np.sort(np.asarray(proj_ids[:prefix],dtype=np.int64)))
    if ident.get('reference_ids_set_sha256')!=prefix_id_set:
        raise ValueError('score reference identity differs from the exact stable-ID prefix')
    if metadata_only:
        return {'summary_path':sp,'summary':summary,'arrays':arrays,
                'model_identity':{'coordinate_receipt_sha256':ident['coordinate_receipt_sha256'],
                                  'query_coordinates_sha256':qai['coordinate_sha256'],
                                  'reference_coordinates_sha256':rai['coordinate_sha256'],
                                  'dataset_id':ident['dataset_id'],'method':ident['method'],
                                  'training_rows':ident['training_rows'],'map_dimensions':ident['map_dimensions']}}
    return sp,summary,arrays

def _check_prefix_identities(panel_rows):
    if len(panel_rows)!=3:
        raise ValueError('exactly three prefix identities required')
    models=[x['model_identity'] for x in panel_rows]
    if len({json.dumps(x,sort_keys=True) for x in models})!=1:
        raise ValueError('density prefixes must use the same accepted fixed model coordinates')
    if len({x['truth_identity_sha256'] for x in panel_rows})!=3:
        raise ValueError('each reference population must have its own exact source truth')

def preflight_spec(spec):
    """Validate the real consumer path and array headers without reading score values."""
    shared=_shared(spec)
    entries=spec.get('panels',[])
    by_size={int(x['prefix_rows']):x for x in entries}
    if tuple(sorted(by_size))!=EXPECTED_PREFIXES or len(by_size)!=3 or len(entries)!=3:
        raise ValueError('exact three nested reference prefixes required')
    panels=[]
    for prefix in EXPECTED_PREFIXES:
        item=_panel(by_size[prefix],prefix,shared,metadata_only=True)
        panels.append({'prefix_rows':prefix,'summary_path':str(item['summary_path']),
                       'summary_sha256':by_size[prefix]['summary']['sha256'],
                       'array_headers_checked':len(item['arrays']),
                       'truth_identity_sha256':item['summary']['comparison_identity']['truth_identity_sha256'],
                       'model_identity':item['model_identity']})
    _check_prefix_identities(panels)
    return {'status':'passed','metadata_only':True,'query_count':4096,'prefixes':panels,
            'score_values_loaded':False,'source_vectors_opened':False,'test_values_opened':False}

def _absolute(values,groups):
    values=np.asarray(values,dtype=np.float64)
    boot=paired_query_bootstrap(values,np.zeros_like(values),n_boot=REPLICATES,seed=SEED,groups=groups)
    return {'mean_recall':float(values.mean()),'ci95_percentile':list(map(float,boot['ci95_percentile'])),
            'bootstrap_replicates':REPLICATES,'seed':SEED,
            'resampling_unit':'family' if len(np.unique(groups))<len(groups) else 'query',
            'query_count':len(values),'resampling_unit_count':boot['n_resampling_units']}

def build_report(spec):
    shared=_shared(spec)
    entries=spec.get('panels',[])
    by_size={int(x['prefix_rows']):x for x in entries}
    if tuple(sorted(by_size))!=EXPECTED_PREFIXES or len(by_size)!=3 or len(entries)!=3:
        raise ValueError('exact three nested reference prefixes required')
    result={'schema':'benchmark-openalex2m-fixed-density-curve-report-v2','status':'complete',
            'claim_scope':'descriptive fixed 2M N2 model density curve; each prefix has separate source truth',
            'not_claimed':['paired cross-prefix differences','training-seed variation','causal training-size effect'],
            'uncertainty':{'kind':'pointwise percentile intervals conditional on fitted model and fixed reference population',
                           'confidence':0.95,'bootstrap_replicates':REPLICATES,'seed':SEED,
                           'query_weighting':'pooled-query mean; resample whole identity families'},
            'identity':{'registration':spec['registration'],
                        'role_manifest':{'path':str(shared['manifest_path']),'sha256':shared['manifest_sha256'],
                                         'manifest_id':shared['manifest']['manifest_id']},
                        'role_audit':spec['role_audit'],'query_role':'dev_queries','query_count':4096,
                        'fit_review':shared['fit_review'],'coordinate_review':shared['coordinate_review'],
                        'field_cohort_audit':shared['field_cohort_audit'],
                        'query_ids_path':str(shared['ids_path']),'query_ids_file_sha256':shared['ids_file_sha'],
                        'query_ids_int64_content_sha256':shared['ids_content_sha_int64'],
                        'query_rows_path':str(shared['rows_path']),'query_rows_sha256':shared['rows_file_sha'],
                        'identity_groups_path':str(shared['groups_path']),'identity_groups_sha256':shared['groups_sha'],
                        'field_cohort_receipt':shared['cohort_binding'],'field_labels_path':str(shared['field_path']),
                        'field_labels_sha256':shared['field_sha']},'panels':[]}
    groups=np.asarray(shared['groups']); labels=np.asarray(shared['fields'])
    observed_prefixes=[]
    for prefix in EXPECTED_PREFIXES:
        sp,summ,arr=_panel(by_size[prefix],prefix,shared); recall=np.asarray(arr['recall'])
        identity=summ['comparison_identity']
        observed_prefixes.append({'truth_identity_sha256':identity['truth_identity_sha256'],
                                  'model_identity':{'coordinate_receipt_sha256':identity['coordinate_receipt_sha256'],
                                                    'query_coordinates_sha256':summ['query_artifact_identity']['coordinate_sha256'],
                                                    'reference_coordinates_sha256':summ['reference_artifact_identity']['coordinate_sha256'],
                                                    'dataset_id':identity['dataset_id'],'method':identity['method'],
                                                    'training_rows':identity['training_rows'],'map_dimensions':identity['map_dimensions']}})
        panel={'prefix_rows':prefix,'reference_panel':f'proj_4m_prefix_{prefix}',
               'score_summary':{'path':str(sp),'sha256':by_size[prefix]['summary']['sha256']},
               'accepted_score_review':by_size[prefix]['accepted_output_review'],
               'truth_identity_sha256':summ['comparison_identity']['truth_identity_sha256'],
               'identity_group_count':int(len(np.unique(groups))),
               'largest_identity_group_queries':int(np.unique(groups,return_counts=True)[1].max()),
               'coverage_mean':float(np.mean(arr['coverage'])),'budgets':{},'field_cohorts':[]}
        for j,label in enumerate(EXPECTED_LABELS):
            item=_absolute(recall[:,j],groups)
            cond=np.asarray(arr['conditional_recall'])[:,j]
            item.update({'mean_conditional_recall_query_mean':float(np.nanmean(cond)) if np.isfinite(cond).any() else None,
                         'mean_conditional_recall_mass_weighted':float(recall[:,j].sum()/np.sum(arr['coverage'])) if np.sum(arr['coverage']) else None,
                         'coverage_mean':float(np.mean(arr['coverage'])),
                         'mean_requested_B_over_full_reference_count':float(np.mean(arr['requested_budget_over_full_reference_count'][:,j])),
                         'mean_actual_B_over_eligible_reference_count':float(np.mean(arr['actual_budget_over_eligible_reference_count'][:,j])),
                         'mean_actual_budget':float(np.mean(arr['actual_budget'][:,j]))})
            panel['budgets'][label]=item
        for cohort in sorted(set(map(str,labels.tolist()))):
            mask=labels==cohort; n=int(mask.sum()); row={'field':cohort,'query_count':n}
            if cohort.strip().lower() in {'','unknown','__unknown__','__missing__','none','null','n/a','na'}:
                row['status']='unsupported_unknown'
            elif n<30:
                row['status']='unsupported_minimum_queries'
            else:
                row['status']='scored'; row['coverage_mean']=float(np.mean(arr['coverage'][mask]))
                row['budgets']={label:_absolute(recall[mask,j],groups[mask]) for j,label in enumerate(EXPECTED_LABELS)}
            panel['field_cohorts'].append(row)
        result['panels'].append(panel)
    _check_prefix_identities(observed_prefixes)
    return result

def run(spec_path,output_path):
    spec_path=Path(spec_path).resolve(); output_path=Path(output_path).resolve()
    result=build_report(json.loads(spec_path.read_text()))
    metrics=Path(__file__).with_name('metrics.py')
    result['execution']={'spec_path':str(spec_path),'spec_sha256':file_sha(spec_path),
                         'reporter_path':str(Path(__file__).resolve()),'reporter_sha256':file_sha(__file__),
                         'metrics_path':str(metrics.resolve()),'metrics_sha256':file_sha(metrics)}
    output_path.parent.mkdir(parents=True,exist_ok=True)
    with output_path.open('x') as f: json.dump(result,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--spec',required=True); p.add_argument('--output',required=True)
    p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args()
    if a.preflight_only:
        spec_path=Path(a.spec).resolve(); result=preflight_spec(json.loads(spec_path.read_text()))
        result['execution']={'spec_path':str(spec_path),'spec_sha256':file_sha(spec_path),
                             'reporter_path':str(Path(__file__).resolve()),'reporter_sha256':file_sha(__file__)}
        out=Path(a.output).resolve(); out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('x') as f: json.dump(result,f,indent=2,sort_keys=True); f.write('\n')
        print(json.dumps(result,sort_keys=True))
    else:
        print(json.dumps(run(a.spec,a.output),sort_keys=True))

if __name__=='__main__': main()
