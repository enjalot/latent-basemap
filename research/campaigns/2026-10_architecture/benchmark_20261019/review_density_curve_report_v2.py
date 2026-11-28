"""Independent source-array arithmetic and family-bootstrap review."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .review_development_reports import bootstrap
from .truth import array_sha256

LABELS=('B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct')
PREFIXES=(1_000_000,2_000_000,4_000_000)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def bound_json(binding):
    p=Path(binding['path']).resolve()
    if sha(p)!=binding['sha256']:raise ValueError(f'JSON digest mismatch: {p}')
    return json.loads(p.read_text())

def close(a,b):
    if b is None:
        if a is not None:raise AssertionError((a,b))
    else:np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12,equal_nan=True)

def review(report_path,spec_path):
    report_path,spec_path=Path(report_path).resolve(),Path(spec_path).resolve()
    report=json.loads(report_path.read_text());spec=json.loads(spec_path.read_text())
    if report.get('schema')!='benchmark-openalex2m-fixed-density-curve-report-v2' or report.get('status')!='complete':
        raise ValueError('not a completed registered density report')
    if report.get('execution',{}).get('spec_path')!=str(spec_path) or report['execution'].get('spec_sha256')!=sha(spec_path):
        raise ValueError('report does not bind this exact input spec')
    report_entries=report.get('panels',[]);request_entries=spec.get('panels',[])
    panels={int(p['prefix_rows']):p for p in report_entries}
    requested={int(p['prefix_rows']):p for p in request_entries}
    if (tuple(sorted(panels))!=PREFIXES or tuple(sorted(requested))!=PREFIXES
        or len(report_entries)!=3 or len(request_entries)!=3):
        raise ValueError('report/spec do not include the registered exact prefixes')
    if 'paired_comparisons' in report:
        raise ValueError('different reference populations cannot be reported as paired comparisons')
    audit=bound_json(spec['role_audit'])
    if (audit.get('status')!='passed' or audit.get('failures')
        or audit.get('manifest_sha256')!=spec['role_manifest']['sha256']):
        raise ValueError('role audit invalid')
    group_info=audit['query_identity_groups']['dev_queries']
    if sha(group_info['path'])!=group_info['sha256']:raise ValueError('audited group sidecar changed')
    groups=np.load(group_info['path'],allow_pickle=False)
    cohort=bound_json(spec['field_cohort_receipt'])
    cohort_audit=bound_json(spec['field_cohort_audit'])
    entries=[x for x in cohort_audit.get('receipts',[]) if x.get('dataset')=='openalex-denseon']
    if cohort_audit.get('status')!='passed' or cohort_audit.get('failures') or len(entries)!=1 or entries[0].get('receipt')!=spec['field_cohort_receipt']:
        raise ValueError('accepted field-cohort audit does not bind this exact cohort receipt')
    f_info=cohort['roles']['dev_queries']['dimensions']['field']['labels']
    if sha(f_info['path'])!=f_info['sha256']:raise ValueError('frozen field labels changed')
    fields=np.load(f_info['path'],allow_pickle=False)
    if groups.shape!=(4096,) or fields.shape!=(4096,):raise ValueError('query metadata shape mismatch')
    if report['identity']['identity_groups_sha256']!=group_info['sha256'] or report['identity']['field_labels_sha256']!=f_info['sha256']:
        raise ValueError('report identity sidecars differ from audited source')
    manifest_path=Path(spec['role_manifest']['path']).resolve()
    if sha(manifest_path)!=spec['role_manifest']['sha256']:
        raise ValueError('role manifest changed')
    manifest=json.loads(manifest_path.read_text())
    if (report['identity'].get('role_manifest')!={'path':str(manifest_path),'sha256':spec['role_manifest']['sha256'],
                                                  'manifest_id':manifest.get('manifest_id')}
        or audit.get('manifest_id')!=manifest.get('manifest_id')
        or report['identity'].get('query_role')!='dev_queries'
        or report['identity'].get('query_count')!=4096):
        raise ValueError('report role manifest identity mismatch')
    def role_array(section,hash_section):
        p=Path(manifest[section]['dev_queries']);p=(p if p.is_absolute() else manifest_path.parent/p).resolve()
        if sha(p)!=manifest[hash_section]['dev_queries']:raise ValueError(f'role sidecar changed: {p}')
        return np.load(p,mmap_mode='r',allow_pickle=False),p
    ids,ids_path=role_array('role_id_arrays','role_id_sha256')
    rows,rows_path=role_array('role_arrays','role_array_sha256')
    ids_sha=array_sha256(ids.astype(np.int64,copy=False))
    if (ids.shape!=(4096,) or rows.shape!=(4096,)
        or report['identity'].get('query_ids_path')!=str(ids_path)
        or report['identity'].get('query_ids_file_sha256')!=manifest['role_id_sha256']['dev_queries']
        or report['identity'].get('query_ids_int64_content_sha256')!=ids_sha
        or report['identity'].get('query_rows_path')!=str(rows_path)
        or report['identity'].get('query_rows_sha256')!=manifest['role_array_sha256']['dev_queries']):
        raise ValueError('report query selector/ID identity mismatch')
    for name in ('fit_review','coordinate_review','field_cohort_audit'):
        if report['identity'].get(name)!=spec[name]:raise ValueError(f'report did not retain {name} binding')
    reporter=spec['reporter']
    if (sha(reporter['path'])!=reporter['sha256']
        or report['execution'].get('reporter_sha256')!=reporter['sha256']
        or report['execution'].get('reporter_path')!=str(Path(reporter['path']).resolve())):
        raise ValueError('report execution is not bound to the reviewed reporter source')
    checked=0
    model_identities=[]
    truth_identities=[]
    for prefix in PREFIXES:
        inp=requested[prefix]; out=panels[prefix]
        sp=Path(inp['summary']['path']).resolve()
        if sha(sp)!=inp['summary']['sha256']:raise ValueError('score summary changed')
        summary=json.loads(sp.read_text())
        review=bound_json(inp['accepted_output_review'])
        if (review.get('status')!='passed' or review.get('failures')
            or review.get('all_saved_array_hashes_and_headers_checked') is not True
            or review.get('summary',{}).get('path')!=str(sp)
            or review.get('summary',{}).get('sha256')!=inp['summary']['sha256']):
            raise ValueError('score review does not cover summary')
        if out['score_summary']!={'path':str(sp),'sha256':inp['summary']['sha256']}:
            raise ValueError('report summary binding mismatch')
        arrays={}
        for name,entry in summary['array_artifacts'].items():
            p=Path(entry['path']);p=(p if p.is_absolute() else sp.parent/p).resolve()
            if sha(p)!=entry['sha256']:raise ValueError(f'score array changed: {p}')
            arr=np.load(p,mmap_mode='r',allow_pickle=False)
            if list(arr.shape)!=entry['shape'] or arr.dtype.str!=entry['dtype']:
                raise ValueError(f'score array header changed: {p}')
            arrays[name]=arr
        labels=tuple(map(str,arrays['budget_labels'].tolist()))
        if labels!=LABELS:raise ValueError('budget mapping differs from registration')
        if set(out.get('budgets',{}))!=set(LABELS):raise ValueError('report budget set differs from registration')
        rec=np.asarray(arrays['recall']); cond=np.asarray(arrays['conditional_recall'])
        if rec.shape!=(4096,6) or cond.shape!=(4096,6):raise ValueError('recall array shape mismatch')
        close(out['coverage_mean'],np.mean(arrays['coverage']))
        if out['truth_identity_sha256']!=summary['comparison_identity']['truth_identity_sha256']:
            raise ValueError('reference truth identity mismatch')
        ident=summary['comparison_identity']
        qai=summary['query_artifact_identity'];rai=summary['reference_artifact_identity']
        model={'coordinate_receipt_sha256':ident['coordinate_receipt_sha256'],
               'query_coordinates_sha256':qai['coordinate_sha256'],
               'reference_coordinates_sha256':rai['coordinate_sha256'],
               'dataset_id':ident['dataset_id'],'method':ident['method'],
               'training_rows':ident['training_rows'],'map_dimensions':ident['map_dimensions']}
        model_identities.append(model);truth_identities.append(ident['truth_identity_sha256'])
        coord_review=bound_json(spec['coordinate_review'])
        expected_model={'coordinate_receipt_sha256':coord_review['fit_receipt']['sha256'],
                        'query_coordinates_sha256':coord_review['coordinates']['dev_queries']['sha256'],
                        'reference_coordinates_sha256':coord_review['coordinates']['proj_4m']['sha256'],
                        'dataset_id':'openalex-denseon','method':'N2',
                        'training_rows':2_000_000,'map_dimensions':2}
        if model!=expected_model or summary.get('coordinate_receipt')!=coord_review['fit_receipt']:
            raise ValueError('source score does not use the accepted fixed fitted model')
        if (ident.get('manifest_id')!=manifest.get('manifest_id')
            or ident.get('manifest_sha256')!=spec['role_manifest']['sha256']
            or ident.get('query_role')!='dev_queries' or ident.get('query_ids_sha256')!=ids_sha
            or ident.get('reference_role')!='proj_4m'
            or ident.get('reference_count')!=int(prefix)
            or ident.get('reference_prefix_rows')!=int(prefix)):
            raise ValueError('source score selector or prefix identity differs from reviewed roles')
        if (out.get('identity_group_count')!=int(len(np.unique(groups)))
            or out.get('largest_identity_group_queries')!=int(np.unique(groups,return_counts=True)[1].max())):
            raise ValueError('reported identity-group statistics mismatch')
        for j,label in enumerate(LABELS):
            item=out['budgets'][label];values=rec[:,j]
            close(item['mean_recall'],values.mean())
            close(item['ci95_percentile'],bootstrap(values,groups))
            close(item['mean_conditional_recall_query_mean'],np.nanmean(cond[:,j]) if np.isfinite(cond[:,j]).any() else None)
            close(item['mean_conditional_recall_mass_weighted'],values.sum()/np.sum(arrays['coverage']))
            close(item['mean_actual_budget'],np.mean(arrays['actual_budget'][:,j]))
            close(item['mean_requested_B_over_full_reference_count'],np.mean(arrays['requested_budget_over_full_reference_count'][:,j]))
            close(item['mean_actual_B_over_eligible_reference_count'],np.mean(arrays['actual_budget_over_eligible_reference_count'][:,j]))
            if item['bootstrap_replicates']!=2000 or item['seed']!=20261019:
                raise ValueError('registered bootstrap parameters mismatch')
            group_count=int(len(np.unique(groups)))
            if (item.get('query_count')!=4096 or item.get('resampling_unit_count')!=group_count
                or item.get('resampling_unit')!=('family' if group_count<4096 else 'query')):
                raise ValueError('overall bootstrap identity-group metadata mismatch')
            checked+=1
        expected={str(x) for x in np.unique(fields)}
        actual={x['field'] for x in out['field_cohorts']}
        if expected!=actual:raise ValueError('field cohort set mismatch')
        for row in out['field_cohorts']:
            mask=fields==row['field'];n=int(mask.sum())
            if row['query_count']!=n:raise ValueError('field cohort count mismatch')
            unknown=row['field'].strip().lower() in {'','unknown','__unknown__','__missing__','none','null','n/a','na'}
            expected_status='unsupported_unknown' if unknown else 'unsupported_minimum_queries' if n<30 else 'scored'
            if row['status']!=expected_status:raise ValueError('field support status mismatch')
            if expected_status=='scored':
                close(row['coverage_mean'],np.mean(arrays['coverage'][mask]))
                if set(row['budgets'])!=set(LABELS):raise ValueError('field cohort budget set mismatch')
                for j,label in enumerate(LABELS):
                    item=row['budgets'][label];values=rec[mask,j];g=groups[mask]
                    close(item['mean_recall'],values.mean());close(item['ci95_percentile'],bootstrap(values,g))
                    if item['bootstrap_replicates']!=2000 or item['seed']!=20261019:
                        raise ValueError('cohort bootstrap parameters mismatch')
                    group_count=int(len(np.unique(g)))
                    if (item.get('query_count')!=n or item.get('resampling_unit_count')!=group_count
                        or item.get('resampling_unit')!=('family' if group_count<n else 'query')):
                        raise ValueError('cohort bootstrap identity-group metadata mismatch')
                    checked+=1
    if len({json.dumps(x,sort_keys=True) for x in model_identities})!=1:
        raise ValueError('report prefixes did not use the same accepted model/coordinates')
    if len(set(truth_identities))!=3:
        raise ValueError('each prefix must retain a separate exact truth identity')
    return {'schema':'benchmark-openalex2m-density-curve-report-independent-review-v1',
            'status':'passed','report':{'path':str(report_path),'sha256':sha(report_path)},
            'prefixes_checked':3,'budget_intervals_checked':checked,
            'query_count':4096,'identity_groups':int(len(np.unique(groups))),
            'source_vectors_opened':False,'test_values_opened':False}

def main():
    p=argparse.ArgumentParser();p.add_argument('--report',required=True);p.add_argument('--spec',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    result=review(a.report,a.spec);out=Path(a.output).resolve();out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(result,sort_keys=True))

if __name__=='__main__':main()
