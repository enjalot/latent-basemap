"""Separate fitted geometry from independent insertion in the UMAP window study."""
from .common import *
from .jobs import enqueue,spec
from . import map_score,umap_fit
import sys
import time
import numpy as np

REG=ROOT/'registrations/umap-window-evaluation-v1.json'
QUAL=ROOT/'reports/umap-window-insertion-qualification-v1.json'
REPORT=ROOT/'reports/umap-window-evaluation-v1.json'
BASE=ROOT/'scores/umap-window-v1'
PLACE=ROOT/'placements/umap-window-v1'
UMAP_PYTHON='/data/latent-basemap/umap06dev-env/bin/python'
PARENT=ROOT/'registrations/umap-window-factorial-v1.json'
PANELS=[('dev','heldout'),('dev','fitted'),('train','heldout'),('train','fitted')]


def load(binding):return np.load(checked(binding),mmap_mode='r')


def slim(binding):return {k:binding[k] for k in ['path','sha256']}


def context(key):
    r=read(REG);assert r['source']==bind(__file__) and r['map_scorer']==bind(map_score.__file__)
    assert r['insertion_orchestration']==bind(umap_fit.__file__)
    for b in r['insertion_sources']:checked(b)
    return r,next(c for c in r['conditions'] if c['id']==key)


def register():
    parent=read(PARENT);conditions=[];datasets={}
    catalog=read(PRIOR/'registrations/benchmark-density-catalog-v1.json')['conditions']
    metadata=read(PRIOR/'registrations/public-dev-metadata-v1.json')['datasets']
    for dataset,short in [('openalex-denseon','oa'),('jina-fineweb-en','fineweb')]:
        controls={}
        for query,panel in PANELS:
            q='dev_queries' if query=='dev' else 'train_512k';p='ref-heldout' if panel=='heldout' else 'ref-train-4m'
            path=PRIOR/'benchmark-scores'/dataset/'U2-d'/q/p/'summary.json'
            d=read(path);assert d['status']=='complete' and d['scalar_ranks_and_top15_passed']
            controls[query+'-'+panel]=dict(score=bind(path),truth=d['identity']['truth'])
        folder=PRIOR/'benchmarks'/dataset/'4m'
        projection_spec=folder/'specs/U2-d.projection.json'
        projection=read(projection_spec);searches={k:projection['projections'][k] for k in ['dev_queries','ref_heldout']}
        for v in searches.values():assert sha(v['search_receipt_path'])==v['search_receipt_sha256']
        datasets[dataset]=dict(short=short,controls=controls,groups=metadata[dataset]['groups'],
            projection_spec=bind(projection_spec),projections=searches,
            projection_control=bind(folder/'U2-d/projection/receipt.json'),fit_control=bind(folder/'U2-d/receipt.json'))
        historical=next(c for c in catalog if c['key']==dataset+'-2000000-U2-d')
        assert read(historical['fit'])['status']=='complete' and read(historical['projection'])['status']=='complete'
        conditions.append(dict(id=short+'-n2m-historical',dataset=dataset,support=2000000,window=200000,
            kind='historical2m',fit=historical['fit'],projection=historical['projection'],
            bindings=[bind(historical['fit']),bind(historical['projection'])],panels=[['dev','heldout'],['train','heldout']]))
        conditions.append(dict(id=short+'-n4m-control',dataset=dataset,support=4000000,window=200000,
            kind='control4m',fit=str(folder/'U2-d/receipt.json'),projection=str(folder/'U2-d/projection/receipt.json'),
            bindings=[bind(folder/'U2-d/receipt.json'),bind(folder/'U2-d/projection/receipt.json')],panels=PANELS))
    for c in parent['conditions']:
        conditions.append(dict(id=c['id'],dataset=c['dataset'],support=4000000,window=c['negative_window'],
            kind='new4m',fit=c['output'],fit_spec=c['fit_spec'],projection=str(PLACE/c['id']/'receipt.json'),
            panels=PANELS+[('reinsert','heldout'),('reinsert','fitted')],bindings=[]))
    insertion_sources=[bind(REPO/'experiments/hierarchy'/name) for name in ['umap_frozen_transform.py','umap_query_parallel.py']]
    immutable(REG,dict(status='registered',source=bind(__file__),parent=bind(PARENT),conditions=conditions,datasets=datasets,
        map_scorer=bind(map_score.__file__),insertion_orchestration=bind(umap_fit.__file__),insertion_sources=insertion_sources,
        rank_qualification=bind(ROOT/'reports/fp64-box-rank-qualification-v1.json'),
        insertion_qualification='Before new fits are inserted, replay all4096 saved development placements and three heldout-reference requests from each original4M map, including single/reversed requests. New maps preserve source-role validation and independent-request witnesses.',
        primary='Two dataset-specific B15 differences:4M window400k minus200k on the same independent development4096/heldout1M identities.95% and97.5% paired family intervals; all six budgets retained.',
        scale='Compare each4M window with the historical2M/200k map on the common heldout1M panel. These scale contrasts still change data support, graph and total event work; they are not pure locality effects.',
        insertion='Report independent development queries and fitted first4096 training queries separately against heldout1M and fitted4M. Also independently reinsert those same fitted queries using their retained nonself source-graph neighbors, giving a paired conditional placement diagnostic. Reinserted training queries remain exposed to reference fitting and are never called unseen.',
        reinsertion=dict(query_positions='first4096 original training rows',neighbors='same qualified fit input nonself15-neighbor graph',epochs=100,negative_sample_rate=5,seed=42),
        scope='Development-only; one spectral seed. Fitted and development cohorts differ, so their mean difference alone is not a causal insertion penalty. No fresh primary or reserve queries.',registered_utc=now()))
    enqueue(spec('umap-window-insertion-qualification-v1',MODULE+'.umap_evaluation',['qualify'],threads=4,memory=4,
        seconds=600,disk=.01,python=UMAP_PYTHON,outputs=[QUAL]),dependencies=[{**bind(REG),'status':'registered'}])
    for c in conditions:
        if c['kind']=='new4m':
            enqueue(spec('umap-window-place-'+c['id'],MODULE+'.umap_evaluation',['place',c['id']],threads=4,memory=6,
                seconds=1800,disk=.03,python=UMAP_PYTHON,outputs=[c['projection']]),
                dependencies=[{**bind(REG),'status':'registered'},dict(path=str(QUAL),status='passed'),dict(path=c['fit'],status='complete')])
        for query,panel in c['panels']:
            deps=[{**bind(REG),'status':'registered'},dict(path=c['fit'],status='complete'),dict(path=c['projection'],status='complete')]
            if c['kind']!='control4m':
                control=datasets[c['dataset']]['short']+'-n4m-control'
                deps.append(dict(path=str(BASE/control/('train' if query=='reinsert' else query)/panel/'summary.json'),status='complete'))
            enqueue(spec('umap-window-score-'+c['id']+'-'+query+'-'+panel,MODULE+'.umap_evaluation',['score',c['id'],query,panel],
                threads=2,memory=8,seconds=1200,disk=.05,outputs=[BASE/c['id']/query/panel/'summary.json']),dependencies=deps)
    deps=[dict(path=str(BASE/c['id']/q/p/'summary.json'),status='complete') for c in conditions for q,p in c['panels']]
    deps.append(dict(path=str(ROOT/'reports/umap-window-fit-review-v1.json'),status='passed'))
    enqueue(spec('umap-window-evaluation-report-v1',MODULE+'.umap_evaluation',['report'],threads=2,memory=4,
        seconds=600,disk=.02,outputs=[REPORT]),dependencies=deps)
    print('Registered UMAP insertion, fitted-map readouts and matched-panel comparisons',flush=True)


def invoke(insert,reference,nearest,cosine):
    result,proof=insert(reference,np.ascontiguousarray(nearest),np.ascontiguousarray(cosine),
        epochs=100,negative_sample_rate=5,seed=42,query_parallel=True)
    assert proof['fixed_reference_unchanged'];return result


def qualify():
    from experiments.openalex_scale48_20261024.projection_chunk_pilot import insert_function
    import numba
    numba.set_num_threads(4);r=read(REG);records=[];insert=insert_function();start=time.monotonic()
    assert r['source']==bind(__file__)
    for dataset,record in r['datasets'].items():
        f=read(checked(record['fit_control']));p=read(checked(record['projection_control']))
        reference=np.asarray(load(slim(f['coordinates']['train'])),np.float32);before=umap_fit._array_digest(reference)
        for role in ['dev_queries','ref_heldout']:
            v=record['projections'][role];search=read(v['search_receipt_path']);assert sha(v['search_receipt_path'])==v['search_receipt_sha256']
            artifacts=search['query_results'][role]['artifacts']
            nn=load(slim(artifacts['nearest_indices']));cs=load(slim(artifacts['cosine_similarities']))
            expected=load(slim(p['projection_roles'][role]));rows=np.arange(4096) if role=='dev_queries' else np.array([0,500000,999999])
            chunks=[invoke(insert,reference,nn[rows[a:a+1024]],cs[rows[a:a+1024]]) for a in range(0,len(rows),1024)]
            observed=np.concatenate(chunks);np.testing.assert_array_equal(observed,expected[rows])
            witness=rows[[0,len(rows)//2,-1]]
            for q in witness:np.testing.assert_array_equal(invoke(insert,reference,nn[q:q+1],cs[q:q+1])[0],expected[q])
            np.testing.assert_array_equal(invoke(insert,reference,nn[witness[::-1]],cs[witness[::-1]]),expected[witness[::-1]])
            records.append(dict(dataset=dataset,role=role,rows_replayed=len(rows),single_and_reverse_requests_exact=True))
        assert umap_fit._array_digest(reference)==before
    immutable(QUAL,dict(status='passed',registration=bind(REG),source=bind(__file__),records=records,
        original_reference_coordinates_unchanged=True,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('UMAP original independent insertion replays passed',flush=True)


def place(key):
    from experiments.openalex_scale48_20261024.projection_chunk_pilot import insert_function
    import numba
    r,c=context(key);assert c['kind']=='new4m';assert read(QUAL)['status']=='passed' and read(QUAL)['registration']==bind(REG)
    numba.set_num_threads(4);start=time.monotonic();fit=read(c['fit']);value=read(checked(c['fit_spec']))
    assert fit['status']=='complete' and fit['config_sha256']==c['fit_spec']['sha256']
    ref=np.asarray(load(slim(fit['coordinates']['train'])),np.float32);before=umap_fit._array_digest(ref)
    folder=PLACE/key;folder.mkdir(parents=True,exist_ok=False)
    projections=r['datasets'][c['dataset']]['projections']
    result=umap_fit._project_roles(folder,ref,projections,fit_negative_sample_rate=5,default_seed=42,batch_size=1024,
        query_threads=4,roles=value['roles'],role_manifest_id=fit['role_manifest_id'],
        train_identity=fit['role_identity']['train'])
    assert result['batch_permutation_qualification']['passed']
    insert=insert_function();proofs=[]
    for role in ['dev_queries','ref_heldout']:
        v=projections[role];nn=np.load(v['nearest_indices'],mmap_mode='r');cs=np.load(v['cosine_similarities'],mmap_mode='r')
        saved=load(slim(result['roles'][role]));w=np.array([0,len(nn)//2,len(nn)-1])
        for q in w:np.testing.assert_array_equal(invoke(insert,ref,nn[q:q+1],cs[q:q+1])[0],saved[q])
        np.testing.assert_array_equal(invoke(insert,ref,nn[w[::-1]],cs[w[::-1]]),saved[w[::-1]])
        proofs.append(dict(role=role,indices=w.tolist(),single_and_reverse_exact=True))
    nn=np.asarray(np.load(value['inputs']['knn_indices'],mmap_mode='r')[:4096])
    distances=np.asarray(np.load(value['inputs']['knn_distances'],mmap_mode='r')[:4096])
    assert nn.shape==distances.shape==(4096,15) and np.all(nn!=np.arange(4096)[:,None])
    assert (nn>=0).all() and (nn<len(ref)).all() and value['inputs']['distance_kind']=='cosine'
    # The retained graph stores cosine distances; convert without renormalizing
    # or introducing a new neighbor search or truth-dependent selection.
    cosine=1.-distances.astype(np.float64)
    reinsert=np.concatenate([invoke(insert,ref,nn[i:i+1024],cosine[i:i+1024]) for i in range(0,4096,1024)])
    witness=np.array([0,2048,4095]);np.testing.assert_array_equal(invoke(insert,ref,nn[witness[::-1]],cosine[witness[::-1]]),reinsert[witness[::-1]])
    for q in witness:np.testing.assert_array_equal(invoke(insert,ref,nn[q:q+1],cosine[q:q+1])[0],reinsert[q])
    assert umap_fit._array_digest(ref)==before
    cp=folder/'coords/train_reinsert.npy';np.save(cp,reinsert)
    immutable(folder/'receipt.json',dict(status='complete',registration=bind(REG),fit=bind(c['fit']),fit_spec=c['fit_spec'],
        projection_roles=result['roles'],insertion_batch_permutation_qualification=result['batch_permutation_qualification'],
        independent_request_witnesses=proofs,train_reinsert=bind(cp),reference_unchanged=True,
        reinsertion_inputs={k:slim(fit['input_artifacts'][k]) for k in ['knn_indices','knn_distances']},
        reinsertion_scope=r['insertion'],source=bind(__file__),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('UMAP heldout placement and conditional reinsertion complete',key,flush=True)


def score(key,query,panel):
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019.truth import array_sha256
    start=time.monotonic();r,c=context(key)
    assert [query,panel] in c['panels']
    for b in c['bindings']:checked(b)
    fit=read(c['fit']);placement=read(c['projection']);assert fit['status']==placement['status']=='complete'
    if c['kind']=='new4m':assert placement['fit']==bind(c['fit']) and placement['registration']==bind(REG)
    else:assert placement['fit_receipt_sha256']==sha(c['fit'])
    source=Source(c['dataset']);train_role=f"train_{c['support']//1000000}m";train_ids=np.asarray(source.arrays(train_role)[1],np.int64)
    np.testing.assert_array_equal(np.load(fit['role_identity']['train']['ids_path']),train_ids)
    fitted=load(slim(fit['coordinates']['train']));assert fitted.shape==(c['support'],2)
    qrole='dev_queries' if query=='dev' else 'train_512k';qi=np.asarray(source.arrays(qrole)[1][:4096],np.int64)
    q=(load(slim(placement['projection_roles']['dev_queries'])) if query=='dev' else
        load(placement['train_reinsert']) if query=='reinsert' else fitted[:4096])
    if query!='dev':np.testing.assert_array_equal(qi,train_ids[:4096])
    if panel=='heldout':
        refrole='ref_heldout';refs=load(slim(placement['projection_roles'][refrole]));ri=np.asarray(source.arrays(refrole)[1],np.int64)
    else:
        assert c['support']==4000000;refrole=train_role;refs=fitted;ri=train_ids
    control=r['datasets'][c['dataset']]['controls'][('dev' if query=='dev' else 'train')+'-'+panel]
    metadata,arrays=_load_truth_panel(checked(control['truth']).parent);truth={**metadata,**arrays}
    metrics._validate_truth(truth,qi,ri,15)
    identity=dict(dataset=c['dataset'],method=key,query_role=qrole,query_placement=query,reference_panel=panel,
        dimension=2,training_rows=c['support'],negative_window=c['window'],fit=bind(c['fit']),projection=bind(c['projection']),
        truth=control['truth'],query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)))
    result,proof=map_score.global_score(q,refs,qi,ri,truth,identity)
    excess,receipt=metrics._top15_source_excess(source.store,source.arrays(refrole)[0],source.vectors(qrole,np.arange(4096)),
        result,arrays['cutoff'],metadata['metric']);result['top15_source_distance_excess']=excess;source.close()
    replay=[]
    if c['kind']=='control4m':
        old=read(checked(control['score']))
        for field in ['recall','rank_strictly_closer','rank_tie_count','map_top15_reference_ids','actual_budget']:
            np.testing.assert_array_equal(result[field],load(old['arrays'][field]));replay.append(field)
    output=BASE/key/query/panel;saved=map_score.save(output,result)
    immutable(output/'summary.json',dict(status='complete',registration=bind(REG),identity=identity,**saved,
        canonical_control_replayed=replay,qualification=proof,source_distance_excess=metrics._distance_excess_summary(excess),
        source_read_receipt=receipt,all_evaluated_queries_fitted=query!='dev',
        conditional_reinsertion=query=='reinsert',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('UMAP score',key,query,panel,saved['means'],flush=True)


def paired(delta,groups,*,primary=False):
    _,inverse=np.unique(groups,return_inverse=True);n=int(inverse.max())+1
    sums=np.zeros((n,delta.shape[1]));np.add.at(sums,inverse,delta);counts=np.bincount(inverse)
    rng=np.random.default_rng(20261026);draws=[]
    for _ in range(10000):
        ix=rng.integers(0,n,n);draws.append(sums[ix].sum(0)/counts[ix].sum())
    draws=np.asarray(draws)
    return dict(mean=delta.mean(0).tolist(),ci95=np.quantile(draws,[.025,.975],axis=0).tolist(),
        ci975=np.quantile(draws,[.0125,.9875],axis=0).tolist() if primary else None,
        resamples=10000,seed=20261026,resampling_groups=n)


def report():
    r=read(REG);assert r['source']==bind(__file__);values={};records=[];contrasts={}
    for c in r['conditions']:
        for q,p in c['panels']:
            path=BASE/c['id']/q/p/'summary.json';d=read(path);assert d['status']=='complete' and d['registration']==bind(REG)
            values[(c['id'],q,p)]=load(d['arrays']['recall'])
            records.append(dict(condition=c['id'],query_placement=q,reference_panel=p,score=bind(path),
                recall=d['means'],inverse=d['inverse_summary'],source_distance_excess=d['source_distance_excess']))
    for dataset,metadata in r['datasets'].items():
        short=metadata['short'];new={c['window']:c['id'] for c in r['conditions'] if c['dataset']==dataset and c['kind']=='new4m'}
        groups=load(metadata['groups']);small=short+'-n2m-historical'
        for q,p in PANELS:
            a=values[(new[200000],q,p)];b=values[(new[400000],q,p)]
            contrasts[dataset+'-window-'+q+'-'+p]=paired(b-a,groups if q=='dev' else np.arange(4096),primary=(q,p)==('dev','heldout'))
        for window,key in new.items():
            contrasts[dataset+'-scale-w'+str(window)]=paired(values[(key,'dev','heldout')]-values[(small,'dev','heldout')],groups)
            for p in ['heldout','fitted']:
                contrasts[dataset+'-conditional-reinsertion-w'+str(window)+'-'+p]=paired(
                    values[(key,'reinsert',p)]-values[(key,'train',p)],np.arange(4096))
    immutable(REPORT,dict(status='complete',registration=bind(REG),fit_review=bind(ROOT/'reports/umap-window-fit-review-v1.json'),
        cells=records,contrasts=contrasts,primary=r['primary'],scale=r['scale'],insertion=r['insertion'],scope=r['scope'],completed_utc=now()))
    print('UMAP matched-window and insertion readout complete',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
