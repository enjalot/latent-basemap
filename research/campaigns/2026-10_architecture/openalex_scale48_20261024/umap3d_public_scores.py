"""Reviewed six-panel public metrics on the original4M benchmark roles."""
from .common import *
from .stage_benchmarks import job
import numpy as np
import sys
import time

PANELS={'ref-train-2m':['train_2m'],'ref-heldout':['ref_heldout'],'3x-train-2m':['train_2m','proj_4m']}
ALIASES={'train_2m':'train','dev_queries':'dev_queries','ref_heldout':'ref_heldout','proj_4m':'projection'}


def coordinates(dataset,method):
    assert dataset=='openalex-denseon' and method=='U3-d'
    reg=read(ROOT/'registrations/inherited-umap3d-public-score-v1.json')
    fp=Path(reg['fit']['path']);fit=read(fp);rp=Path(reg['review']['path']);review=read(rp)
    pp=Path(reg['projection']['path']);proj=read(pp)
    for b in [reg['fit'],reg['review'],reg['projection']]:assert bind(b['path'])==b
    assert fit['status']=='complete' and review['status']=='passed' and not review['failures']
    assert review['fit_receipt']==bind(fp) and fit['training_size']==2000000
    assert proj['status']=='complete' and proj['fit_receipt_sha256']==sha(fp)
    assert proj['saved_train_coordinates']['unchanged_after_insertion']
    assert all(proj['insertion_batch_permutation_qualification'][k] for k in ['passed','whole_vs_chunked_bit_exact','whole_vs_reversed_order_bit_exact'])
    values={'train':fit['coordinates']['train'],**proj['projection_roles']};result={}
    for role,alias in ALIASES.items():
        rec=values[alias];b=bind(rec['path']);assert b['sha256']==rec['sha256']
        value=np.load(b['path'],mmap_mode='r');assert value.dtype==np.float32 and value.shape[1]==3 and np.isfinite(value).all()
        if alias!='train':
            z=rec['projection'];assert z['fixed_reference_unchanged'] and z['epochs']==100 and z['negative_sample_rate']==5 and z['seed']==42
        result[role]=(value,b)
    return result,dict(fit=bind(fp),fit_review=bind(rp),projection=bind(pp))


def run(dataset,method,qrole,panel):
    from .public_source import Source
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019.truth import array_sha256
    from experiments.openalex_windows_20261024.gpu_rank_v2 import exact_map_rank
    start=time.monotonic();assert qrole in ['dev_queries','train_512k'] and panel in PANELS
    source=Source(dataset);maps,binding=coordinates(dataset,method)
    qi=np.asarray(source.arrays(qrole)[1][:4096],np.int64)
    if qrole=='train_512k':np.testing.assert_array_equal(qi,source.arrays('train_2m')[1][:4096])
    q=np.asarray(maps['dev_queries' if qrole=='dev_queries' else 'train_2m'][0][:4096])
    roles=PANELS[panel];ri=np.concatenate([np.asarray(source.arrays(r)[1],np.int64) for r in roles])
    refs=np.concatenate([maps[r][0] for r in roles]);assert len(refs)==len(ri)
    counts=dict(zip(PANELS,[2000000,1000000,6000000]));assert len(ri)==counts[panel]
    if dataset=='openalex-denseon':
        inheritance=read(ROOT/'registrations/openalex2m-inherited-truth-bindings-v1.json')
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
    identity=dict(dataset=dataset,method=method,training_rows=2000000,dimension=q.shape[1],query_role=qrole,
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
    source.close();out=ROOT/'inherited-benchmark-scores'/dataset/method/qrole/panel;assert not out.exists();out.mkdir(parents=True)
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
        source=bind(Path(__file__)),query_coordinates=maps['dev_queries' if qrole=='dev_queries' else 'train_2m'][1],
        reference_coordinates=[maps[r][1] for r in roles],sealed_test_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':run(*sys.argv[1:])
