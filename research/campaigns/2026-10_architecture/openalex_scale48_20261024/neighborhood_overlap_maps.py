"""Fixed Fineweb matched-K map comparisons across canonical training scales."""
from .common import *
from .neighborhood_overlap_source import REG,OUT as SOURCE
from .neighborhood_overlap_core import recover,map_candidates
from .metric_inventory import score_records
from .region_purity_maps_v2 import coordinate_list
from .global_structure_core import family_summary
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from experiments.benchmark_20261019.metrics import _map_distance
from experiments.benchmark_20261019.truth import array_sha256
from scipy.spatial import cKDTree
import numpy as np
import time
import sys

ADMISSION=ROOT/'registrations/fineweb-neighborhood-overlap-maps-v1.json'
BASE=ROOT/'reports/neighborhood-overlap'


def output(key):return BASE/(key+'.json')


def stage():
    r=read(REG);existing=score_records();roster=[]
    for c in r['conditions']:
        matches=[x for x in existing if x['family']=='canonical_benchmark' and x['dataset']==c['dataset'] and
            x['model']==c['method'] and x['training_support_rows']==c['training_rows'] and
            x['reference_count']==1000000 and x['reference_panel']=='ref-heldout' and x['query_role']=='dev_queries']
        assert len(matches)<=1
        if matches:
            sp=Path(matches[0]['summary']['path']);initial=matches[0]['summary']
        else:
            assert c['training_rows']==4000000 and not c['inherited']
            sp=ROOT/'benchmark-scores'/c['dataset']/c['method']/'dev_queries/ref-heldout/summary.json';initial=None
        roster.append(dict(condition=c,score_path=str(sp),initial_score_binding=initial))
    deps=[Path(__file__).with_name(name) for name in ['neighborhood_overlap_core.py','metric_inventory.py',
        'region_purity_maps_v2.py','global_structure_core.py']]
    deps += [REPO/'experiments/benchmark_20261019/metrics.py']
    immutable(ADMISSION,dict(status='registered',registration=bind(REG),source_producer=read(REG)['source_producer'],
        producer=bind(Path(__file__)),dependencies=[bind(p) for p in deps],roster=roster,
        qualification=read(REG)['qualification'],scope='All nine frozen Fineweb conditions; future source and score artifacts are dependency-gated and verified on arrival.',registered_utc=now()))
    for c in roster:
        key=c['condition']['key'];jid='neighborhood-overlap-map-'+key
        job(jid,[PYTHON,'-m',MODULE+'.neighborhood_overlap_maps','run',key],seconds=600,threads=2,memory=4,disk=.03,
            outputs=[output(key)],dependencies=[ADMISSION,SOURCE,c['score_path'],c['condition']['review']],priority=91)
        validate(read(ROOT/'specs'/(jid+'.job.json')),read(ROOT/'campaign.json'))
    for i,pair in enumerate(r['paired_comparisons']):
        jid=f'neighborhood-overlap-paired-{i:02d}'
        job(jid,[PYTHON,'-m',MODULE+'.neighborhood_overlap_maps','paired',i],seconds=120,threads=1,memory=2,disk=.003,
            outputs=[BASE/f'paired-{i:02d}.json'],dependencies=[ADMISSION,output(pair['control']),output(pair['candidate'])],priority=93)
        validate(read(ROOT/'specs'/(jid+'.job.json')),read(ROOT/'campaign.json'))
    print('Admitted nine matched-K map diagnostics and twelve paired comparisons')


def checked():
    r=read(REG);ad=read(ADMISSION)
    assert ad['registration']==bind(REG) and ad['producer']==bind(Path(__file__))
    for b in [ad['qualification'],*ad['dependencies']]:assert bind(b['path'])==b
    return r,ad


def load(b):
    assert bind(b['path'])==b;return np.load(b['path'],mmap_mode='r',allow_pickle=False)


def run(key):
    start=time.monotonic();r,ad=checked();c=next(x for x in ad['roster'] if x['condition']['key']==key)
    condition=c['condition'];matches=[x for x in score_records() if x['summary']['path']==c['score_path']]
    assert len(matches)==1;rec=matches[0]
    assert rec['family']=='canonical_benchmark' and rec['dataset']==r['dataset'] and rec['query_role']=='dev_queries'
    assert rec['reference_panel']=='ref-heldout' and rec['reference_count']==r['reference_count']
    assert rec['model']==condition['method'] and rec['training_support_rows']==condition['training_rows']
    if c['initial_score_binding']:assert rec['summary']==c['initial_score_binding']
    assert Path(rec['fit']['path'])==Path(condition['fit']) and bind(rec['fit']['path'])==rec['fit']
    fit=read(rec['fit']['path']);review=read(condition['review'])
    assert fit['status']=='complete' and review['status']=='passed' and not review['failures']
    assert review['fit_receipt']==rec['fit']
    assert fit.get('role_manifest_sha256',fit.get('binding',{}).get('role_manifest_sha256'))==condition['manifest']['sha256']
    source=read(SOURCE);assert source['status']=='complete' and source['registration']==bind(REG)
    assert source['source_role_manifest']==condition['manifest'] and source['all_witness_candidates_and_distances_exact']
    assert rec['reference_ids_set_sha256']==source['reference_ids_set_sha256']
    assert rec['query_ids_sha256']==source['full_query_ids_sha256']
    contract=fit.get('role_contract',fit.get('binding',{}).get('source_store_identity',{}))
    assert contract['role_id_content_sha256']['ref_heldout']==source['ordered_reference_ids_content_sha256']
    assert contract['role_id_content_sha256']['dev_queries']==source['full_query_ids_content_sha256']
    if 'validation' in rec:
        validation=read(rec['validation']['path']);assert validation['status']=='passed' and not validation['failures']
        qb=coordinate_list(validation['coordinates']['dev_queries'])
    else:
        score=read(rec['summary']['path']);assert score['scalar_ranks_and_top15_passed'] and not score['sealed_test_opened']
        qb=coordinate_list(score['query_coordinates'])
    rb=rec['reference_coordinates'];assert len(qb)==len(rb)==1
    qm=load(qb[0]);rm=load(rb[0]);assert qm.shape[0]==4096 and rm.shape[0]==1000000 and qm.shape[1]==rm.shape[1]
    assert np.isfinite(qm).all() and np.isfinite(rm).all()
    arrays={k:load(b) for k,b in source['arrays'].items()};positions=arrays['query_positions'];tree=cKDTree(rm)
    assert len(positions)==r['query_count'] and array_sha256(arrays['query_ids'])==source['selected_query_ids_sha256']
    values=[];details=[]
    for row,qi in enumerate(positions):
        begin,end=arrays['offsets'][row:row+2];sp=arrays['positions'][begin:end];sd=arrays['squared_distances'][begin:end]
        mp,md=map_candidates(qm[qi],rm,max(r['ks']),tree)
        value,detail=recover(sp,sd,mp,md,r['ks'],len(rm))
        if row in [0,64,127]:
            full=_map_distance(qm[qi],rm);cut=np.partition(full,max(r['ks'])-1)[max(r['ks'])-1]
            np.testing.assert_array_equal(mp,np.flatnonzero(full<=cut));np.testing.assert_array_equal(md,full[mp])
            oracle,_=recover(sp,sd,np.arange(len(rm)),full,r['ks'],len(rm))
            np.testing.assert_allclose(value,oracle,rtol=0,atol=2e-15)
            reverse,_=recover(sp[::-1],sd[::-1],mp[::-1],md[::-1],r['ks'],len(rm))
            np.testing.assert_allclose(value,reverse,rtol=0,atol=2e-15)
        values.append(value);details.append(dict(query_position=int(qi),map_candidates=len(mp),budgets=detail))
    values=np.stack(values);assert values.shape==(128,len(r['ks']),len(r['statistics']))
    md=read(r['metadata']['path'])['datasets'][r['dataset']]
    assert md['query_identity']==source['full_query_ids_sha256']
    qids=load(md['query_ids']);np.testing.assert_array_equal(qids[positions],arrays['query_ids'])
    groups=load(md['groups'])[positions]
    summary=family_summary(values.reshape(128,-1),groups)
    out=output(key);out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists()
    vp=out.with_suffix('.per_query.npy');np.save(vp,values)
    immutable(out,dict(status='complete',condition=condition,registration=bind(REG),admission=bind(ADMISSION),
        source=bind(Path(__file__)),source_neighborhoods=bind(SOURCE),score=rec['summary'],fit=rec['fit'],
        fit_review=bind(condition['review']),query_coordinates=qb,reference_coordinates=rb,query_positions=source['arrays']['query_positions'],
        selected_query_ids_sha256=source['selected_query_ids_sha256'],reference_ids_set_sha256=source['reference_ids_set_sha256'],
        query_count=128,reference_count=1000000,ks=r['ks'],statistics=r['statistics'],
        per_query=bind(vp),family_summary=summary,details=details,all_three_full_reference_witnesses_passed=True,
        exact_source_and_map_role_order_verified=True,protected_roles_opened=False,
        interpretation=r['interpretation'],uncertainty=r['uncertainty'],elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('MATCHED K',key,values[:,:,0].mean(0).tolist(),flush=True)


def paired(index):
    r,ad=checked();index=int(index);pair=r['paired_comparisons'][index]
    a,b=[read(output(pair[k])) for k in ['control','candidate']]
    for key in ['registration','source_neighborhoods','selected_query_ids_sha256','reference_ids_set_sha256','ks','statistics']:
        assert a[key]==b[key]
    x=load(a['per_query']);y=load(b['per_query']);assert x.shape==y.shape==(128,len(r['ks']),len(r['statistics']))
    np.testing.assert_array_equal(x[:,:,2],y[:,:,2])
    positions=load(a['query_positions']);md=read(r['metadata']['path'])['datasets'][r['dataset']]
    groups=load(md['groups'])[positions]
    summary=family_summary((y-x).reshape(128,-1),groups)
    np.testing.assert_allclose(np.asarray(summary['mean']).reshape(len(r['ks']),-1),y.mean(0)-x.mean(0),rtol=0,atol=2e-15)
    immutable(BASE/f'paired-{index:02d}.json',dict(status='complete',pair=pair,registration=bind(REG),admission=bind(ADMISSION),
        control=bind(output(pair['control'])),candidate=bind(output(pair['candidate'])),ks=r['ks'],statistics=r['statistics'],
        family_summary=summary,query_count=128,source_tie_ceiling_identical=True,
        interpretation=r['interpretation'],uncertainty=r['uncertainty'],protected_roles_opened=False,
        source=bind(Path(__file__)),completed_utc=now()))
    print('MATCHED K PAIRED',index,np.asarray(summary['mean']).reshape(len(r['ks']),-1)[:,0].tolist(),flush=True)


if __name__=='__main__':{'stage':stage,'run':run,'paired':paired}[sys.argv[1]](*sys.argv[2:])
