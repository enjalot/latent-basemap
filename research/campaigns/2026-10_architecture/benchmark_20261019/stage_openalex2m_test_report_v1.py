"""Write-once staging for the 2M OpenAlex sealed report from accepted panels."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
HERE = Path(__file__).resolve().parent

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def bind(path):
    p=Path(path).resolve()
    return {'path':str(p),'sha256':sha(p)}

def write_once(path,obj):
    p=Path(path)
    if p.exists(): raise FileExistsError(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')

manifest=ROOT/'datasets/openalex-denseon/roles-rowwise-v1/manifest.json'
audit=ROOT/'reports/openalex-rowwise-role-independent-audit-v1.json'
cohort=ROOT/'datasets/openalex-denseon/cohorts-rowwise-v1/cohort-receipt.json'
freeze=ROOT/'registrations/evaluation-freeze-v1.json'
registration=ROOT/'registrations/reporting-v1.json'
methods=['N2','U2-d','U2-n60']
panels=['ref_train_2m','ref_heldout_1000000','train_union_proj_3x_2m']
summary_roots={
 'N2':ROOT/'scores-test-v2/openalex-denseon/2m/N2/test-request-v1',
 'U2-d':ROOT/'scores-test-v2/openalex-denseon/2m/U2-d/test-request-v1',
 'U2-n60':ROOT/'scores-test-v2/openalex-denseon/2m/U2-n60/test-request-v1',
}
# The U2-n60 union was a separately authorized retry; bind its accepted summary.
summary_paths={}
for method in methods:
  for panel in panels:
    p=summary_roots[method]/panel/'summary.json'
    if method=='U2-n60' and panel=='train_union_proj_3x_2m':
      p=ROOT/'scores-test-v2/openalex-denseon/2m/U2-n60/test-request-retry-v1/train_union_proj_3x_2m/summary.json'
    if not p.is_file(): raise FileNotFoundError(p)
    summary_paths[(method,panel)]=p

# Bind the three accepted per-method execution reviews, including the mixed U2-n60 retry closure.
accepted_reviews=[
 ROOT/'reports/score-reviews/larger-sealed-method-reviews-v2/openalex-denseon-2000000-N2-test-manager-execution-review.json',
 ROOT/'reports/score-reviews/larger-sealed-method-reviews-v2/openalex-denseon-2000000-U2-d-test-manager-execution-review.json',
 ROOT/'reports/score-reviews/openalex2m-U2-n60-mixed-publication-review-v1/manager-execution-review.json',
]
for p in accepted_reviews:
    d=json.loads(p.read_text())
    if d.get('status')!='passed' or d.get('failures'):
        raise ValueError(f'not an accepted execution review: {p}')

scores=[]
for method in methods:
  for panel in panels:
    sp=summary_paths[(method,panel)]
    summary=json.loads(sp.read_text())
    if summary.get('comparison_identity',{}).get('method')!=method or summary.get('comparison_identity',{}).get('reference_panel')!=panel:
        raise ValueError(f'method/panel mismatch in {sp}')
    arrays={k:sha(sp.parent/v) for k,v in summary['arrays'].items()}
    scores.append({'method':method,'reference_panel':panel,
                   'summary_path':str(sp.resolve()),'summary_sha256':sha(sp),
                   'arrays_sha256':arrays,
                   'reference_count':int(summary['comparison_identity']['reference_count'])})

code={str((HERE/'test_report_v2.py').resolve()):sha(HERE/'test_report_v2.py'),
      str((HERE/'report.py').resolve()):sha(HERE/'report.py'),
      str((HERE/'metrics.py').resolve()):sha(HERE/'metrics.py')}
out=ROOT/'reports/test-reports/openalex-denseon-2m-pooled-v1'
report_spec={
 'schema':'benchmark-test-report-spec-v2', 'dataset_id':'openalex-denseon','training_rows':2000000,
 'evaluation_freeze_path':str(freeze),'evaluation_freeze_sha256':sha(freeze),
 'reporting_registration_path':str(registration),'reporting_registration_sha256':sha(registration),
 'role_manifest_path':str(manifest),'role_manifest_sha256':sha(manifest),
 'role_manifest_id':json.loads(manifest.read_text())['manifest_id'],
 'role_audit_path':str(audit),'role_audit_sha256':sha(audit),
 'scores':scores,'reporter_code_sha256':code,'output_dir':str(out/'output-v1')}
spec_path=out/'openalex-denseon-2m-test-report-v1.spec.json'
write_once(spec_path,report_spec)

job={
 'schema':'benchmark-scheduled-job-v1','id':'openalex-denseon-2m-test-report-v1',
 'argv':['/data/latent-basemap/umap06dev-env/bin/python','-m','experiments.benchmark_20261019.test_report_v2','--spec',str(spec_path)],
 'threads':1,'memory_gib':2.0,'seconds':1800,'disk_gib':0.25,'gpu':False,'is_fit':False,
 'expected_outputs':[str(out/'output-v1/completion-manifest.json')],
}
job_path=ROOT/'jobs/specs/openalex-denseon-2m-test-report-v1.job.json'
write_once(job_path,job)
request={'schema':'benchmark-test-report-admission-request-v2','report_spec':bind(spec_path),
         'scheduler_spec':bind(job_path),'accepted_test_execution_reviews':[bind(p) for p in accepted_reviews],
         'source_scope':'sealed test report for accepted OA2M N2/U2-d/U2-n60 score panels; descriptive pooled and family-bootstrap comparisons only',
         'numerical_report_run':False}
request_path=out/'openalex-denseon-2m-test-report-v1.request.json'
write_once(request_path,request)

# Bind raw metadata labels for the subsequent cohort adapter. This is metadata-only and does not read score arrays.
receipt=json.loads(cohort.read_text()); manifest_obj=json.loads(manifest.read_text())
role_rows=Path(manifest_obj['role_arrays']['test_queries'])
role_ids=Path(manifest_obj['role_id_arrays']['test_queries'])
if not role_rows.is_absolute(): role_rows=manifest.parent/role_rows
if not role_ids.is_absolute(): role_ids=manifest.parent/role_ids
role_rows,role_ids=role_rows.resolve(),role_ids.resolve()
cohort_dir=out/'cohort-bindings'
axes={'raw field':'field','year bin':'year_bin5','work type':'work_type'}
bindings={}
for axis,dimension in axes.items():
    axisrec=receipt['roles']['test_queries']['dimensions'][dimension]
    labels=Path(axisrec['labels']['path']).resolve()
    binding={
      'schema':'benchmark-report-cohort-label-binding-v1','status':'complete',
      'dataset_id':'openalex-denseon','role_manifest_id':manifest_obj['manifest_id'],
      'role_manifest_sha256':sha(manifest),'role':'test_queries','dimension':dimension,
      'source_cohort_receipt':bind(cohort),'role_audit':bind(audit),
      'dev_role_path':str(role_rows),'dev_role_sha256':sha(role_rows),
      'ordered_ids_path':str(role_ids),'ordered_ids_sha256':sha(role_ids),
      'source_candidate_pool_complete_sha256':None,'source_vector_receipt_sha256':None,
      'outputs':{labels.name:{'sha256':sha(labels)}},
      'labels':{'path':str(labels),'sha256':sha(labels),'dtype':axisrec['labels']['dtype'],'shape':axisrec['labels']['shape']},
      'raw_counts':axisrec['raw_counts'],'minimum_queries':axisrec['minimum_queries'],
      'missing_label':axisrec.get('missing_label'),'unsupported_cohorts_are_missing':axisrec.get('unsupported_cohorts_are_missing'),
      'checks':receipt['checks'],'test_metadata_labels_accessed':True,'outcomes_opened':False,
      'policy':{'membership':receipt.get('membership_policy'),'dimension':dimension},
      'extractor_code_sha256':receipt.get('extractor_code_sha256')}
    bp=cohort_dir/f'{dimension}.test-binding-v1.json'; write_once(bp,binding); bindings[axis]=bind(bp)

plan={'schema':'benchmark-test-cohort-report-pending-base-v1','status':'awaiting_base_test_report_completion',
      'dataset_id':'openalex-denseon','training_rows':2000000,
      'base_report_spec':bind(spec_path),'base_completion_path':str(out/'output-v1/completion-manifest.json'),
      'base_completion_sha256':None,
      'axes':{axis:{'dimension':dim,'binding':bindings[axis],
                    'cohort_spec_path':str(cohort_dir/f'{dim}.cohort-report-v1.spec.json'),
                    'status':'must_bind_base_completion_sha_after_base_report_review'} for axis,dim in axes.items()},
      'source_cohort_receipt':bind(cohort),'numerical_cohort_reports_run':False}
plan_path=cohort_dir/'cohort-report-dependency-plan-v1.json'; write_once(plan_path,plan)
print(json.dumps({'report_spec':bind(spec_path),'scheduler_spec':bind(job_path),'request':bind(request_path),
                  'cohort_plan':bind(plan_path),'score_entries':len(scores),'cohort_bindings':bindings},indent=2))
