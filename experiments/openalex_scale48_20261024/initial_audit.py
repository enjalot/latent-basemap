"""Read-only inherited benchmark matrix and retained six-budget metric audit."""
from .common import *
import csv
import numpy as np


def run():
    cp=BENCH/'reports/resource-cost-table-v9/2m-2d-final-v1/candidate-v9.csv'
    costs=list(csv.DictReader(cp.open()))
    matrix=[]
    for dataset in sorted({r['dataset'] for r in costs}):
        row=next(r for r in costs if r['dataset']==dataset and r['training_rows']=='2000000' and r['method']=='N2')
        job=read(Path(row['fit_job_receipt_path']).with_name('spec.json'))
        sp=Path(job['argv'][-1]);spec=read(sp)
        mp=Path(spec['role_manifest_path']);manifest=read(mp)
        assert sha(mp)==spec['role_manifest_sha256']
        sizes={k:v for k,v in manifest['role_sizes'].items() if k!='test_queries'}
        paths={}
        for role in ['train_4m','proj_8m','proj_4m','dev_queries','ref_heldout']:
            if role not in sizes:continue
            for field,hashfield in [('role_arrays','role_array_sha256'),('role_id_arrays','role_id_sha256')]:
                p=Path(manifest[field][role]);p=p if p.is_absolute() else mp.parent/p
                assert sha(p)==manifest[hashfield][role]
                x=np.load(p,mmap_mode='r');assert x.shape==(sizes[role],)
                paths[role+':'+field]=bind(p)
        four=sp.parents[2]/'4m/specs'
        entries=[]
        for method in ['N2','U2-d','U2-n60']:
            cell=next(r for r in costs if r['dataset']==dataset and r['training_rows']=='4000000' and r['method']==method)
            p=four/f'{method}.json'
            entries.append(dict(method=method,historical_status=cell['board_status'],
                historical_fit=cell['fit_receipt_path'] or None,template=bind(p) if p.exists() else None,
                current_validated_state='needs_fit_and_scores'))
        if dataset=='openalex-denseon':
            review=RANK/'reports/score-reviews/oa-4000000-N2-common-v3/review.json'
            d=read(review);assert d['status']=='passed' and not d['failures'] and len(d['panels'])==6
            checked=0
            for panel in d['panels']:
                for binding in [panel['arithmetic_review'],panel['job_receipt'],*panel['score_array_files'].values()]:
                    assert bind(binding['path'])==binding
                    checked+=1
                assert panel['coordinate_identity']['status']=='passed'
                assert panel['map_witness']['status']=='passed'
            fr=RANK/'reports/oa-4000000-N2-common-v3-review.json';f=read(fr)
            assert f['status']=='passed' and not f['failures']
            assert bind(f['fit_receipt']['path'])==f['fit_receipt']
            entries[0].update(current_validated_state='six_public_panels_complete',corrected_fit=f['fit_receipt'],
                fit_review=bind(fr),score_review=bind(review),rechecked_artifacts=checked)
        matrix.append(dict(dataset=dataset,role_manifest=bind(mp),role_sizes=sizes,role_arrays=paths,
            full_4m_panel_feasible=sizes.get('train_4m')==4000000 and sizes.get('proj_8m')==8000000,
            template_directory=str(four),baseline2m_spec=bind(sp),methods=entries))
    write(ROOT/'reports/benchmark-matrix-initial-v1.json',dict(status='complete',source=bind(Path(__file__)),
        cost_inventory=bind(cp),conditions=matrix,sealed_test_opened=False,completed_utc=now()))
    metrics=[]
    for root in [WINDOW/'scale-scores',WINDOW/'scores']:
        for p in sorted(root.glob('**/summary.json')):
            d=read(p)
            b=d.get('arrays',{}).get('recall')
            if not b or 'score' not in d or not Path(b['path']).exists():continue
            assert bind(b['path'])==b
            recall=np.load(b['path'])
            if recall.ndim!=2 or recall.shape[1]!=6:continue
            means=recall.mean(axis=0)
            if 'global_recall' in d:np.testing.assert_allclose(means,d['global_recall'],rtol=0,atol=1e-13)
            labels=d['arrays'].get('budget_labels')
            values=np.load(labels['path']).tolist() if labels else []
            if labels:assert bind(labels['path'])==labels
            metrics.append(dict(summary=bind(p),identity=d.get('identity',{}),query_count=len(recall),
                means=means.tolist(),budget_labels=values,zero_fraction=(recall==0).mean(axis=0).tolist(),
                p05=np.quantile(recall,.05,axis=0).tolist(),p50=np.quantile(recall,.5,axis=0).tolist(),
                p95=np.quantile(recall,.95,axis=0).tolist(),recall=b))
    write(ROOT/'reports/inherited-six-budget-metrics-v1.json',dict(status='complete',panels=metrics,
        source=bind(Path(__file__)),ffr_definition='Source top15 recall at eligible reference fractions .0001,.001,.01; primary historical FFR=.001. Exact fractional map cutoff ties.',
        density_note='Reference-density recall curves and FFR are distinct from source/map radius density-v3.',completed_utc=now()))
    print('AUDIT COMPLETE',len(matrix),'datasets',len(metrics),'six-budget panels',flush=True)


if __name__=='__main__':run()
