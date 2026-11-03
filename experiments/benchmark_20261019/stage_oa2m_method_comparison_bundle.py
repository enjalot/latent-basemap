"""Stage a non-executable OA2M N2/U2-d comparison input bundle."""
import hashlib, json
from pathlib import Path
ROOT=Path('/data2/latent-basemap-research/benchmark-20261019')
OUT=ROOT/'reports/method-comparison/input-bundles-2m-v1'
OUT.mkdir(parents=True,exist_ok=True)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def record(p): p=Path(p).resolve(); return {'path':str(p),'sha256':sha(p)}
def role_array(manifest, manifest_path, section, role):
    p=Path(manifest[section][role]); return (p if p.is_absolute() else manifest_path.parent/p).resolve()

cohort_path=ROOT/'datasets/openalex-denseon/cohorts-rowwise-v1/cohort-receipt.json'
cohort=load(cohort_path)
manifest_path=ROOT/'datasets/openalex-denseon/roles-rowwise-v1/manifest.json'
manifest=load(manifest_path)
assert manifest['identity_status']=='verified'
manifest_id=manifest['manifest_id']; manifest_sha=sha(manifest_path)
audit_path=ROOT/'reports/openalex-rowwise-role-independent-audit-v1.json'
audit=load(audit_path)
assert audit['status']=='passed' and audit['manifest_id']==manifest_id and audit['manifest_sha256']==manifest_sha
fitted_groups=ROOT/'reports/openalex-rowwise-role-independent-audit-v1.fitted-query-components.u64.npy'
methods={
  'N2': {'bundle':'reports/score-reviews/openalex-rowwise2m-N2-dev-fitted-bundle-review-v2.json',
         'execution':'reports/score-reviews/openalex-rowwise2m-N2-public-score-manager-execution-closure-v2.json',
         'summary_root':'scores-rowwise-v2/openalex-denseon/2m/N2-v2'},
  'U2-d': {'bundle':'reports/score-reviews/openalex-rowwise2m-U2-d-dev-fitted-bundle-review-v1.json',
           'execution':'reports/score-reviews/openalex-rowwise2m-U2-d-public-score-manager-execution-closure-v1.json',
           'summary_root':'scores-rowwise-v2/openalex-denseon/2m/U2-d-v2'},
}
cells=[]; refs=None
for method,meta in methods.items():
    bundle_path=ROOT/meta['bundle']; review=load(bundle_path)
    execution_path=ROOT/meta['execution']; execution=load(execution_path)
    assert review['status']=='passed' and not review.get('failures')
    assert execution['status']=='passed' and not execution.get('failures')
    panels=[]; refset=set()
    for rp in review['panels']:
        sp=Path(rp['summary']['path']).resolve(); summary=load(sp)
        ident=summary['comparison_identity']; user=summary['identity']['config']['user']
        assert ident['method']==method and ident['training_rows']==2_000_000
        assert ident['query_role'] in {'dev_queries','fitted_train_prefix4096'}
        ref=ident['reference_panel']; refset.add(ref)
        panels.append({'query_role':ident['query_role'],'reference_panel':ref,
                       'source_reference_panel':ref,
                       'summary':record(sp),'fit_receipt_sha256':user['fit_receipt_sha256']})
    assert len(panels)==6 and len(refset)==3
    assert all(sum(p['query_role']==q for p in panels)==3 for q in ('dev_queries','fitted_train_prefix4096'))
    if refs is None: refs=refset
    assert refs==refset
    roles={}
    for report_role, manifest_role in [('dev_queries','dev_queries'),('fitted_train_prefix4096','train_512k')]:
        ids=role_array(manifest,manifest_path,'role_id_arrays',manifest_role)
        rows=role_array(manifest,manifest_path,'role_arrays',manifest_role)
        group=Path(manifest['role_identity_component_arrays']['dev_queries']) if report_role=='dev_queries' else fitted_groups
        if not group.is_absolute(): group=(manifest_path.parent/group).resolve()
        roles[report_role]={'manifest_role':manifest_role,
          'prefix_rows':4096 if report_role=='fitted_train_prefix4096' else None,
          'ids':record(ids),'rows':record(rows),'groups':record(group)}
    axes={}
    for axis,entry in cohort['roles']['dev_queries']['dimensions'].items():
        labels=Path(entry['labels']['path']).resolve()
        axes[axis]={'receipt':record(cohort_path),'labels':record(labels)}
    cells.append({'dataset_id':'openalex-denseon','method':method,'training_rows':2_000_000,
      'manifest_id':manifest_id,'role_manifest':record(manifest_path),'role_audit':record(audit_path),
      'bundle_review':record(bundle_path),'execution_review':record(execution_path),
      'query_roles':roles,'cohorts':axes,'panels':panels})
out={'schema':'benchmark-method-comparison-input-bundle-v1','campaign_root':str(ROOT),
 'dataset_id':'openalex-denseon','training_rows':2_000_000,'methods':['N2','U2-d'],
 'reference_panels':sorted(refs),
 'reporting_registration':record(ROOT/'registrations/reporting-v1.json'),
 'cells':cells,'status':'draft_for_manager_review',
 'numerical_report_execution':'not authorized by this staging artifact'}
p=OUT/'openalex-denseon-2m-N2-U2-d-input-bundle-v1.json'
p.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(p,sha(p))
