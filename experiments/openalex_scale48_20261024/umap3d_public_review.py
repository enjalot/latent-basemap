"""Independent arithmetic, original roles and executed-code review for six panels."""
from .common import *
from .umap3d_public_scores import PANELS
import numpy as np
import sys


def run(dataset,method):
    from experiments.benchmark_20261019.truth_roles import _role_arrays
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019.truth import array_sha256
    c=next(v for v in read(ROOT/'reports/benchmark-matrix-initial-v1.json')['conditions'] if v['dataset']==dataset)
    mp=Path(c['role_manifest']['path']);assert bind(mp)==c['role_manifest'];manifest=read(mp)
    def ids(role):return np.asarray(_role_arrays(mp,manifest,role)[1],np.int64)
    checked=[]
    for qrole in ['dev_queries','train_512k']:
        qi=ids(qrole)[:4096]
        for panel,roles in PANELS.items():
            sp=ROOT/'inherited-benchmark-scores'/dataset/method/qrole/panel/'summary.json';s=read(sp)
            assert s['status']=='complete' and s['scalar_ranks_and_top15_passed'] and s['global_eligibility']
            assert s['coverage_equals_one'] and not s['sealed_test_opened'];ri=np.concatenate([ids(r) for r in roles])
            assert s['query_count']==len(qi) and s['reference_count']==len(ri)
            assert s['identity']['query_ids_sha256']==array_sha256(qi)
            assert s['identity']['reference_ids_set_sha256']==array_sha256(np.sort(ri))
            a={}
            for key,b in s['arrays'].items():assert bind(b['path'])==b;a[key]=np.load(b['path'])
            tb=s['identity']['truth'];assert bind(tb['path'])==tb;m,truth=_load_truth_panel(Path(tb['path']).parent)
            assert m['query_ids_sha256']==array_sha256(qi) and m['reference_ids_set_sha256']==array_sha256(np.sort(ri))
            assert m['manifest_file_sha256']==sha(mp) and m['reference_component_roles']==roles
            for key in ['ids','offsets','weights']:np.testing.assert_array_equal(a['truth_'+key],truth[key])
            eligible=len(ri)-np.isin(qi,ri,assume_unique=True).astype(np.int64)
            np.testing.assert_array_equal(a['full_reference_count_after_self_exclusion'],eligible)
            np.testing.assert_array_equal(a['eligible_reference_count'],eligible)
            requested=np.column_stack([np.full(len(qi),b,np.int64) for b in [15,250,2000]]+
                [np.floor(eligible*float(f)+.5).astype(np.int64) for f in a['scaled_fractions']])
            np.testing.assert_array_equal(a['requested_budget'],requested)
            np.testing.assert_array_equal(a['actual_budget'],np.minimum(requested,eligible[:,None]))
            rows=np.repeat(np.arange(len(qi)),np.diff(truth['offsets']));strict=a['rank_strictly_closer'];ties=a['rank_tie_count']
            assert (strict>=0).all() and (ties>=1).all() and (strict+ties<=eligible[rows]).all()
            expected=np.empty_like(a['recall'])
            for j in range(6):
                credit=truth['weights']*np.clip((a['actual_budget'][rows,j]-strict)/ties,0,1)
                expected[:,j]=np.bincount(rows,weights=credit,minlength=len(qi))/15
            np.testing.assert_allclose(expected,a['recall'],rtol=0,atol=2e-15)
            np.testing.assert_allclose(expected.mean(axis=0),s['global_recall'],rtol=0,atol=1e-14)
            np.testing.assert_array_equal(ri[a['map_top15_reference_positions']],a['map_top15_reference_ids'])
            assert not (a['map_top15_reference_ids']==qi[:,None]).any()
            assert np.isfinite(a['top15_source_distance_excess']).all() and (a['top15_source_distance_excess']>=0).all()
            for b in [s['identity']['fit'],s['identity']['fit_review'],s['truth_review'],s['rank_qualification'],s['source']]:assert bind(b['path'])==b
            jid=('benchmark-score-replay-'+qrole+'-'+panel+'-v2' if dataset=='openalex-denseon' and method=='N2'
                else 'inherited2m-'+dataset+'-'+method+'-score-'+qrole+'-'+panel)
            jp=ROOT/'jobs'/jid/'receipt.json';j=read(jp);assert j['status']=='complete' and j['returncode']==0
            rel=str(Path(s['source']['path']).relative_to(REPO));digest=s['source']['sha256']
            for key in ['source_snapshot_before','source_snapshot_after']:
                snap=read(j[key]['path']);assert snap['files'][rel]==digest
                assert sha(ROOT/'code/objects'/digest)==digest
            checked.append(dict(summary=bind(sp),job=bind(jp),means=expected.mean(axis=0).tolist(),
                zero_fraction=(expected==0).mean(axis=0).tolist(),quantiles=np.quantile(expected,[.05,.5,.95],axis=0).tolist(),
                self_excluded_queries=int((eligible<len(ri)).sum()),all_six_budget_arithmetic_replayed=True,
                source_distance_excess=s['source_distance_excess']))
    write(ROOT/'reports/inherited-benchmark-score-reviews'/dataset/(method+'.json'),dict(status='passed',failures=[],
        dataset=dataset,method=method,training_rows=2000000,panels=checked,role_manifest=c['role_manifest'],
        protected_roles_opened=False,source_vectors_read=False,source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run(*sys.argv[1:])
