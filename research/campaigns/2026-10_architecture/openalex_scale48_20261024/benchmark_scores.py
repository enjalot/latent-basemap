"""Reviewed six-panel public metrics on the original4M benchmark roles."""
from .common import *
from .stage_benchmarks import job
import numpy as np
import sys
import time

PANELS={'ref-train-4m':['train_4m'],'ref-heldout':['ref_heldout'],'3x-train-4m':['train_4m','proj_8m']}
ALIASES={'train_4m':'train','dev_queries':'dev_queries','ref_heldout':'ref_heldout','proj_8m':'projection'}


def truth_review(dataset,qrole):
    from experiments.benchmark_20261019.review_public_truth_execution_v4 import review
    jid='bench4m-'+dataset+'-truth-'+qrole
    admission=ROOT/'registrations/public-truth-admission-v1.json'
    rp=ROOT/'reports/truth-reviews'/dataset/(qrole+'.request.json')
    tp=ROOT/'truth'/dataset/qrole/dataset/'density_truth_receipt.json'
    immutable(rp,dict(jobs=[dict(admission=bind(admission),job_spec=bind(ROOT/'specs'/f'{jid}.job.json'),
        job_receipt=bind(ROOT/'jobs'/jid/'receipt.json'),truth_receipt=bind(tp))]))
    review(ROOT,rp,rp.with_name(qrole+'.json'))


def coordinates(dataset,method):
    root=ROOT/'benchmarks'/dataset/'4m'
    fp=root/method/('fit_receipt.json' if method.startswith('N') else 'receipt.json')
    review_path=root/method/'review.json'
    if dataset=='openalex-denseon' and method=='N2':
        fp=RANK/'correction/oa-4000000-N2-common-v3/fit_receipt.json'
        review_path=RANK/'reports/oa-4000000-N2-common-v3-review.json'
    fit=read(fp);review=read(review_path)
    assert fit['status']=='complete' and review['status']=='passed' and not review['failures']
    assert review['fit_receipt']==bind(fp)
    if method.startswith('N'):
        values={k:v['coordinates'] for k,v in fit['inference_roles'].items()}
        projection=None
    else:
        projection_path=root/method/'projection/receipt.json';projection=read(projection_path)
        assert projection['status']=='complete' and projection['fit_receipt_sha256']==sha(fp)
        assert projection['saved_train_coordinates']['unchanged_after_insertion']
        assert projection['insertion_batch_permutation_qualification']['passed']
        assert projection['insertion_batch_permutation_qualification']['whole_vs_chunked_bit_exact']
        assert projection['insertion_batch_permutation_qualification']['whole_vs_reversed_order_bit_exact']
        values={'train':fit['coordinates']['train'],**projection['projection_roles']}
        nsr=60 if method=='U2-n60' else 5
        for role in ['dev_queries','ref_heldout','projection']:
            r=values[role]['projection'];assert r['fixed_reference_unchanged']
            assert r['epochs']==100 and r['negative_sample_rate']==nsr and r['seed']==42
            assert r['search_receipt_sha256']==sha(r['search_receipt_path'])
            search=read(r['search_receipt_path']);assert search['status']=='complete'
            assert search['query_results'][role]['exact_sample_audit']['gate']['passed']
        projection=bind(projection_path)
    result={}
    for role,alias in ALIASES.items():
        rec=values[alias];b=bind(rec['path']);assert b['sha256']==rec['sha256']
        value=np.load(b['path'],mmap_mode='r');assert value.dtype==np.float32 and np.isfinite(value).all()
        result[role]=(value,b)
    return result,dict(fit=bind(fp),fit_review=bind(review_path),projection=projection)


def run(dataset,method,qrole,panel):
    from .public_source import Source
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019.truth import array_sha256
    from experiments.openalex_windows_20261024.gpu_rank_v2 import exact_map_rank
    start=time.monotonic();assert qrole in ['dev_queries','train_512k'] and panel in PANELS
    source=Source(dataset);maps,binding=coordinates(dataset,method)
    qi=np.asarray(source.arrays(qrole)[1][:4096],np.int64)
    if qrole=='train_512k':np.testing.assert_array_equal(qi,source.arrays('train_4m')[1][:4096])
    q=np.asarray(maps['dev_queries' if qrole=='dev_queries' else 'train_4m'][0][:4096])
    roles=PANELS[panel];ri=np.concatenate([np.asarray(source.arrays(r)[1],np.int64) for r in roles])
    refs=np.concatenate([maps[r][0] for r in roles]);assert len(refs)==len(ri)
    counts=dict(zip(PANELS,[4000000,1000000,12000000]));assert len(ri)==counts[panel]
    if dataset=='openalex-denseon':
        inheritance=read(ROOT/'registrations/openalex4m-inherited-truth-bindings-v1.json')
        truth_review_binding=inheritance['review']
        assert bind(truth_review_binding['path'])==truth_review_binding
        tp=Path(inheritance['panels'][qrole][panel]['path']).parent
        assert bind(tp/'truth.json')==inheritance['panels'][qrole][panel]
    else:
        base=ROOT/'truth'/dataset/qrole/dataset
        revp=ROOT/'reports/truth-reviews'/dataset/(qrole+'.json');rev=read(revp)
        assert rev['status']=='passed' and not rev['failures'];truth_review_binding=bind(revp)
        tp=base/(qrole+'__'+panel)
    metadata,arrays=_load_truth_panel(tp)
    assert metadata['manifest_file_sha256']==source.record['role_manifest']['sha256']
    assert metadata['reference_component_roles']==roles and metadata['query_role']==qrole
    truth={**metadata,**arrays};metrics._validate_truth(truth,qi,ri,15)
    qualification_path=WINDOW/'reports/gpu-rank-qualification-v2.json';qualification=read(qualification_path)
    assert qualification['status']=='passed'
    assert bind(REPO/'experiments/openalex_windows_20261024/gpu_rank_v2.py')==qualification['core']
    ranks=exact_map_rank(q,refs,qi,ri,truth,k=15)
    identity=dict(dataset=dataset,method=method,training_rows=4000000,dimension=q.shape[1],query_role=qrole,
        reference_panel=panel,reference_component_roles=roles,query_ids_sha256=array_sha256(np.asarray(qi,np.int64)),
        reference_ids_set_sha256=array_sha256(np.sort(np.asarray(ri,np.int64))),**binding,truth=bind(tp/'truth.json'))
    result=metrics.score_exact(q,refs,qi,ri,truth,budgets=metrics.PRIMARY_BUDGETS,scaled_fractions=metrics.SCALED_FRACTIONS,
        k=15,rank_result=ranks,comparison_identity=identity)
    witnesses=np.linspace(0,4095,6,dtype=int);order=np.argsort(ri,kind='stable')
    for row in witnesses:
        d=np.zeros(len(refs),np.float64)
        for axis in range(q.shape[1]):
            dx=np.asarray(refs[:,axis],np.float64)-np.float64(q[row,axis]);d+=dx*dx
        d[ri==qi[row]]=np.inf
        a,b=truth['offsets'][row:row+2];pos=order[np.searchsorted(ri[order],truth['ids'][a:b])]
        for j,p in enumerate(pos):
            assert int(np.count_nonzero(d<d[p]))==result['rank_strictly_closer'][a+j]
            assert int(np.count_nonzero(d==d[p]))==result['rank_tie_count'][a+j]
        cutoff=np.partition(d,14)[14];eligible=np.flatnonzero(d<=cutoff)
        top=eligible[np.lexsort((ri[eligible],d[eligible]))][:15]
        np.testing.assert_array_equal(ri[top],result['map_top15_reference_ids'][row])
    # Similarity of the actual map-returned neighbors, using the same source
    # cutoff and precision convention as the registered source-space truth.
    source_rows=np.concatenate([source.arrays(r)[0] for r in roles])
    source_q=source.vectors(qrole,np.arange(4096))
    excess,excess_receipt=metrics._top15_source_excess(source.store,source_rows,source_q,result,arrays['cutoff'],metadata['metric'])
    assert np.isfinite(excess).all() and (excess>=0).all();result['top15_source_distance_excess']=excess
    source.close();out=ROOT/'benchmark-scores'/dataset/method/qrole/panel;assert not out.exists();out.mkdir(parents=True)
    records={}
    for key,value in result.items():
        if isinstance(value,np.ndarray):
            path=out/(key+'.npy');np.save(path,value);records[key]=bind(path)
    write(out/'summary.json',dict(status='complete',identity=identity,arrays=records,score=metrics._summary(result),
        global_recall=result['recall'].mean(axis=0).tolist(),query_count=len(q),reference_count=len(ri),
        source_distance_excess=metrics._distance_excess_summary(excess),source_distance_read_receipt=excess_receipt,
        role_manifest=source.record['role_manifest'],truth_review=truth_review_binding,rank_qualification=bind(qualification_path),
        rank_backend=ranks['backend'],rank_backend_receipt=ranks['cuda_receipt'],full_reference_scalar_witnesses=witnesses.tolist(),
        scalar_ranks_and_top15_passed=True,global_eligibility=True,coverage_equals_one=bool((result['coverage']==1).all()),
        source=bind(Path(__file__)),query_coordinates=maps['dev_queries' if qrole=='dev_queries' else 'train_4m'][1],
        reference_coordinates=[maps[r][1] for r in roles],sealed_test_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def qualify_saved():
    checked=[]
    for qr in ['dev_queries','train_512k']:
        for panel in PANELS:
            p=ROOT/'benchmark-scores/openalex-denseon/N2'/qr/panel/'summary.json';s=read(p)
            oldq='dev_queries' if qr=='dev_queries' else 'fitted_train_prefix4096'
            oldpanel={'ref-train-4m':'ref_train_4m','ref-heldout':'ref_heldout_1000000','3x-train-4m':'train_union_proj_3x_4m'}[panel]
            old=RANK/'scores/oa-4000000-N2-common-v3'/oldq/oldpanel/'summary.json';previous=read(old)
            shared=[]
            for key,b in s['arrays'].items():
                prior=old.parent/(key+'.npy')
                if not prior.exists():continue
                assert bind(b['path'])==b
                np.testing.assert_array_equal(np.load(b['path']),np.load(prior));shared.append(key)
            assert {'recall','rank_strictly_closer','rank_tie_count','map_top15_reference_ids','actual_budget'}<=set(shared)
            checked.append(dict(new=bind(p),old=bind(old),bitwise_identical_arrays=shared))
    write(ROOT/'reports/benchmark-score-qualification-v1.json',dict(status='passed',six_panel_replay=checked,
        core=bind(Path(__file__)),source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':
    if sys.argv[1]=='truth-review':truth_review(*sys.argv[2:])
    elif sys.argv[1]=='qualify':qualify_saved()
    else:run(*sys.argv[1:])
