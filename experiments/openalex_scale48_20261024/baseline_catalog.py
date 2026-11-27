"""Bind historical public baselines to current reviewed coordinates and role identities."""
from .common import *
from .stage_benchmarks import job
from experiments.benchmark_20261019.truth import array_sha256
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019 import metrics
from .metric_profiles import recall_at
import numpy as np
import sys

COHORTS={'openalex-denseon':'cohorts-rowwise-v1','jina-fineweb-en':'cohorts-rowwise-v2',
    'jina-multilingual':'cohorts-rowwise-v3-axes-v1','minilm-mix':'cohorts-rowwise-v5',
    'minilm-wikipedia-en':'cohorts-rowwise-partial-v1','monet-clip':'cohorts-rowwise-v2-source-index-corrected-v1',
    'monet-dino-full':'cohorts-paired-v3','monet-dino-pca768':'cohorts-paired-v3'}


def minimal(binding):return {k:binding[k] for k in ['path','sha256']}


def metadata():
    records={}
    for c in read(ROOT/'reports/benchmark-matrix-initial-v1.json')['conditions']:
        ds=c['dataset'];mp=Path(c['role_manifest']['path']);assert bind(mp)==c['role_manifest'];m=read(mp)
        def rolepath(key,role):
            p=Path(m[key][role]);return p if p.is_absolute() else mp.parent/p
        rows=rolepath('role_arrays','dev_queries');ids=rolepath('role_id_arrays','dev_queries')
        gp=rolepath('role_identity_component_arrays','dev_queries');assert sha(gp)==m['role_identity_component_sha256']['dev_queries']
        assert sha(rows)==m['role_array_sha256']['dev_queries'] and sha(ids)==m['role_id_sha256']['dev_queries']
        cp=BENCH/'datasets'/ds/COHORTS[ds]/'cohort-receipt.json';cohort=read(cp);assert cohort['status']=='complete'
        assert all(cohort['checks'][key] is False for key in ['embedding_values_opened','model_outputs_opened','scores_or_outcomes_opened'])
        r=cohort['roles']['dev_queries'];assert r['ordered_source_rows']==bind(rows) and r['ordered_stable_ids']==bind(ids)
        labels={}
        for field,rec in r['dimensions'].items():
            if field=='year_raw':continue
            b=minimal(rec['labels']);assert bind(b['path'])==b
            assert len(np.load(b['path'],mmap_mode='r'))==4096;labels[field]=b
        records[ds]=dict(manifest=c['role_manifest'],query_rows=bind(rows),query_ids=bind(ids),groups=bind(gp),
            cohorts=labels,cohort_receipt=bind(cp),query_count=4096,
            query_identity=array_sha256(np.asarray(np.load(ids),np.int64)))
    immutable(ROOT/'registrations/public-dev-metadata-v1.json',dict(status='registered',datasets=records,
        scope='Only dev query IDs,transitive identity components and frozen metadata labels. No protected-role arrays or scores read.',source=bind(Path(__file__)),registered_utc=now()))


def coords(c):
    f=read(c['fit']);rv=read(c['review']);assert f['status']=='complete' and rv['status']=='passed' and not rv['failures']
    assert rv['fit_receipt']==bind(c['fit'])
    am=read(ROOT/'registrations/benchmark-density-projection-bindings-v1.json')['projections']
    projection=am.get(c['key'],{}).get('path',c['projection'])
    if c['method'].startswith('N'):b={r:f['inference_roles'][r]['coordinates'] for r in ['dev_queries','ref_heldout']}
    elif projection:
        pr=read(projection);assert pr['status']=='complete' and pr['fit_receipt_sha256']==sha(c['fit'])
        assert pr['saved_train_coordinates']['unchanged_after_insertion'] and pr['insertion_batch_permutation_qualification']['passed']
        b={r:pr['projection_roles'][r] for r in ['dev_queries','ref_heldout']}
    else:b={r:f.get('projection_roles',{}).get(r,f.get('coordinates',{}).get(r)) for r in ['dev_queries','ref_heldout']}
    b={r:minimal(v) for r,v in b.items()}
    for rec in b.values():assert bind(rec['path'])==rec
    return b,projection


def stage():
    metadata();conditions=[]
    for c in read(ROOT/'registrations/benchmark-density-catalog-v1.json')['conditions']:
        if not c['inherited']:continue
        bindings,projection=coords(c);paths=[];ds,method,m=c['dataset'],c['method'],c['training_rows']
        if ds=='openalex-denseon' and method=='U3-d':
            path=ROOT/'inherited-benchmark-scores/openalex-denseon/U3-d/dev_queries/ref-heldout/summary.json'
            review=ROOT/'reports/inherited-benchmark-score-reviews/openalex-denseon/U3-d.json';assert read(review)['status']=='passed'
            assert read(path)['identity']['fit']==bind(c['fit']);paths=[path];schema='campaign'
        else:
            schema='legacy'
            if ds=='openalex-denseon' and method.startswith('N'):
                paths=list((RANK/'scores').glob(f'oa-{m}-{method}-common-v3/dev_queries/*heldout*/summary.json'))
            else:
                label='512k' if m==524288 else '2m'
                for root in BENCH.glob('scores-rowwise-v*'):paths.extend(root.glob(f'{ds}/{label}/*/dev_queries/ref_heldout_1000000/summary.json'))
                if ds=='openalex-denseon' and m==524288:paths.append(BENCH/'scores-rowwise-v1/512k'/method/'dev/ref-heldout/summary.json')
                if ds=='minilm-wikipedia-en' and m==524288 and method=='N2':paths.append(BENCH/'scores-rowwise-v1/wiki512k/N2/dev/ref-heldout/summary.json')
            good=[]
            for p in paths:
                s=read(p);u=s.get('identity',{}).get('config',{}).get('user',{});ch=u.get('coordinate_sha256',{})
                if u.get('method')==method and u.get('fit_receipt_sha256')==sha(c['fit']) and ch.get('query')==bindings['dev_queries']['sha256'] and ch.get('reference')==bindings['ref_heldout']['sha256']:good.append(p)
            paths=good
        assert len(paths)==1,(c['key'],paths)
        conditions.append(dict(**c,coordinate_bindings=bindings,accepted_projection=bind(projection) if projection else None,
            score=bind(paths[0]),score_schema=schema))
    catalog=ROOT/'registrations/public-baseline-heldout-catalog-v1.json'
    immutable(catalog,dict(status='registered',conditions=conditions,metadata=bind(ROOT/'registrations/public-dev-metadata-v1.json'),
        selection='Exact fit receipt identity and both reviewed dev/heldout coordinate file hashes; no method-name-only or newest-file inference.',
        comparison='Same4096 public dev queries against same1M unseen reference identities at each training scale.',source=bind(Path(__file__)),registered_utc=now()))
    for c in conditions:
        out=ROOT/'reports/baseline-validated'/(c['key']+'.json')
        job('baseline-validate-'+c['key'],[PYTHON,'-m',MODULE+'.baseline_catalog','validate',c['key']],
            seconds=180,threads=1,memory=4,disk=.02,outputs=[out],dependencies=[catalog],priority=42)
    print('BOUND PUBLIC BASELINES',len(conditions),flush=True)


def load_arrays(sp,s):
    result={};bindings={}
    for key,value in s['arrays'].items():
        if isinstance(value,str):b=bind(sp.parent/value)
        else:b=minimal(value);assert bind(b['path'])==b
        result[key]=np.load(b['path'],allow_pickle=False);bindings[key]=b
    return result,bindings


def describe(values,mask=None):
    x=values if mask is None else values[mask]
    return dict(queries=len(x),means=x.mean(axis=0).tolist(),zero_fraction=(x==0).mean(axis=0).tolist(),
        quantiles=np.quantile(x,[.05,.5,.95],axis=0).tolist())


def validate(key):
    from scipy.stats import rankdata
    catalog=ROOT/'registrations/public-baseline-heldout-catalog-v1.json';c=next(x for x in read(catalog)['conditions'] if x['key']==key)
    sp=Path(c['score']['path']);assert bind(sp)==c['score'];s=read(sp);a,bindings=load_arrays(sp,s)
    md=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets'][c['dataset']]
    m=read(md['manifest']['path']);qi=np.asarray(np.load(md['query_ids']['path']),np.int64)
    rp=Path(m['role_id_arrays']['ref_heldout']);rp=rp if rp.is_absolute() else Path(md['manifest']['path']).parent/rp
    assert sha(rp)==m['role_id_sha256']['ref_heldout'];ri=np.asarray(np.load(rp),np.int64)
    q=np.load(c['coordinate_bindings']['dev_queries']['path'],mmap_mode='r');r=np.load(c['coordinate_bindings']['ref_heldout']['path'],mmap_mode='r')
    assert q.shape[0]==len(qi)==4096 and r.shape[0]==len(ri)==1000000 and q.shape[1]==r.shape[1]
    if c['score_schema']=='legacy':
        ident=s['identity'];u=ident['config']['user'];assert u['query_role']=='dev_queries'
        sr=s['source_role_identity'];oldmp=Path(sr['manifest_path']);assert sha(oldmp)==sr['manifest_sha256']
        oldm=read(oldmp);assert oldm['source']==m['source']
        for role in ['dev_queries','ref_heldout']:
            assert oldm['role_id_sha256'][role]==m['role_id_sha256'][role]
            assert oldm['role_array_sha256'][role]==m['role_array_sha256'][role]
        assert ident['query_identity']==array_sha256(qi)
        assert ident['map_rank_identity']['reference_ids_set_sha256']==array_sha256(np.sort(ri))
        tp=Path(s['truth_dir'])/'truth.json';assert ident['truth_artifact_sha256'][str(tp)]==sha(tp)
    else:
        assert s['status']=='complete' and s['identity']['query_ids_sha256']==array_sha256(qi)
        assert s['identity']['reference_ids_set_sha256']==array_sha256(np.sort(ri));tp=Path(s['identity']['truth']['path'])
        assert bind(tp)==s['identity']['truth']
    tm,truth=_load_truth_panel(tp.parent)
    assert tm['query_ids_sha256']==array_sha256(qi) and tm['reference_ids_set_sha256']==array_sha256(np.sort(ri))
    for name in ['ids','offsets','weights']:np.testing.assert_array_equal(a['truth_'+name],truth[name])
    assert (a['coverage']==1).all() and (a['full_reference_count_after_self_exclusion']==1000000).all()
    np.testing.assert_array_equal(a['requested_budget'],np.broadcast_to([15,250,2000,100,1000,10000],(4096,6)))
    np.testing.assert_array_equal(a['actual_budget'],a['requested_budget'])
    replay=recall_at(a,a['requested_budget']);np.testing.assert_allclose(a['recall'],replay,rtol=0,atol=2e-15)
    expected=[s['score']['budgets'][label]['mean_recall'] for label in a['budget_labels']]
    np.testing.assert_allclose(replay.mean(axis=0),expected,rtol=0,atol=1e-14)
    order=np.argsort(ri,kind='stable');witnesses=[]
    for row in np.linspace(0,4095,6,dtype=int):
        distance=metrics._map_distance(q[row],r);first,last=truth['offsets'][row:row+2]
        positions=order[np.searchsorted(ri[order],truth['ids'][first:last])]
        for ix,pos in enumerate(positions):
            assert int((distance<distance[pos]).sum())==a['rank_strictly_closer'][first+ix]
            assert int((distance==distance[pos]).sum())==a['rank_tie_count'][first+ix]
        cutoff=np.partition(distance,14)[14];take=np.flatnonzero(distance<=cutoff);take=take[np.lexsort((ri[take],distance[take]))][:15]
        np.testing.assert_array_equal(ri[take],a['map_top15_reference_ids'][row]);witnesses.append(int(row))
    groups=np.load(md['groups']['path']);cohorts=[]
    for field,b in md['cohorts'].items():
        assert bind(b['path'])==b;labels=np.load(b['path'])
        for label in np.unique(labels):
            mask=labels==label;families=len(np.unique(groups[mask]));cohorts.append(dict(field=field,label=str(label),families=families,supported=families>=30,**describe(replay,mask)))
    # Query15th-source-neighbor distance is a source-only difficulty stratum,
    # distinct from the mean15-neighbor radii used by density-v3.
    ranks=(rankdata(truth['cutoff'],method='average')-.5)/len(qi);bins=np.minimum((ranks*5).astype(int),4)
    strata=[dict(quintile=i,source_cutoff_min=float(truth['cutoff'][bins==i].min()),source_cutoff_max=float(truth['cutoff'][bins==i].max()),
        **describe(replay,bins==i)) for i in range(5) if (bins==i).any()]
    result=dict(status='passed',failures=[],key=key,dataset=c['dataset'],method=c['method'],training_rows=c['training_rows'],
        score=bind(sp),fit=bind(c['fit']),fit_review=bind(c['review']),coordinates=c['coordinate_bindings'],arrays=bindings,
        source_truth=bind(tp),role_manifest=md['manifest'],metadata=bind(ROOT/'registrations/public-dev-metadata-v1.json'),
        query_identity=array_sha256(qi),reference_identity=array_sha256(np.sort(ri)),budget_labels=a['budget_labels'].tolist(),
        retrieval=describe(replay),cohorts=cohorts,query_source15_distance_quintiles=strata,
        source_excess=metrics._distance_excess_summary(a['top15_source_distance_excess']),
        full_reference_scalar_witnesses=witnesses,all_six_budget_arithmetic_replayed=True,
        fit_and_both_coordinate_hashes_match_reviewed_catalog=True,protected_roles_opened=False,
        source=bind(Path(__file__)),completed_utc=now())
    write(ROOT/'reports/baseline-validated'/(key+'.json'),result)
    print('BASELINE VALIDATED',key,result['retrieval']['means'],flush=True)


if __name__=='__main__':{'stage':stage,'validate':validate}[sys.argv[1]](*sys.argv[2:])
