"""Independent frozen insertion and exact metrics for registered R16 refinements."""
from .common import *
from . import negative_window_refinement as experiment
from . import projection_chunk_pilot as pilot
from .public_source import Source
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import numpy as np
import sys
import time


REG=ROOT/'registrations/round16-negative-window-evaluation-v1.json'
QUAL=ROOT/'reports/negative-window-evaluation-qualification-v1.json'
BASE=experiment.BASE
OUT=ROOT/'reports/negative-window-refinement'


def plans(role):
    return pilot.partition(4096 if role=='dev_queries' else 1000000,131072)


def piece_path(rows,arm,role,first,count):
    return BASE/str(rows)/arm/'placement-pieces'/role/f'{first:08d}-{count}.json'


def checked(rows,arm):
    r=read(REG);assert r['source']==bind(Path(__file__)) and r['experiment']==bind(experiment.REG)
    q=read(QUAL);assert q['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
    for p,d in q['numerical_sources'].items():assert sha(p)==d
    conditions=experiment.checked()['conditions'];assert any(x['rows']==int(rows) and x['arm']==arm for x in conditions)
    return r


def qualify():
    q=read(ROOT/'reports/public-projection-batch1024-qualification-v1.json');assert q['status']=='passed'
    cores=dict(q['numerical_cores'])
    for p in [REPO/'experiments/openalex_windows_20261024/gpu_rank_v2.py',REPO/'experiments/benchmark_20261019/metrics.py',
        REPO/'experiments/benchmark_20261019/density_curve_score_v4.py',REPO/'experiments/benchmark_20261019/truth.py',
        REPO/'experiments/tile_zoom_round2_20261022/score.py',Path(__file__).with_name('public_source.py')]:cores[str(p)]=sha(p)
    gpuq=WINDOW/'reports/gpu-rank-qualification-v2.json';g=read(gpuq)
    assert g['status']=='passed' and bind(REPO/'experiments/openalex_windows_20261024/gpu_rank_v2.py')==g['core']
    cases=[]
    for role in ['dev_queries','ref_heldout']:
        p=plans(role);n=sum(count for first,count in p);position=0
        for first,count in p:assert first==position and first%1024==0;position=first+count
        assert [(f+i,f+min(i+1024,c)) for f,c in p for i in range(0,c,1024)]==[(i,min(i+1024,n)) for i in range(0,n,1024)]
        cases.append(dict(role=role,rows=n,pieces=len(p),exact_original_batch_boundaries=True))
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),numerical_sources=cores,
        batch_qualification=bind(ROOT/'reports/public-projection-batch1024-qualification-v1.json'),rank_qualification=bind(gpuq),
        partitions=cases,original_insertion_and_metric_functions_unchanged=True,
        actual_geometry_witnesses='Every piece verifies first/middle/last single requests and reversededge requests. Everydevquerypiece also compares itsfirst1024 with eight128-request batches. Exact score uses sixfull-reference scalar rank/top15 witnesses.',
        completed_utc=now()))
    print('R16 insertion/score adapter qualified')


def place(rows,arm,role,first):
    start=time.monotonic();rows=int(rows);first=int(first);checked(rows,arm)
    count=next(c for f,c in plans(role) if f==first);fp=BASE/str(rows)/arm/'fit.json';f=read(fp)
    assert f['status']=='complete' and f['registration']==bind(experiment.REG) and not f['all_evaluated_queries_fitted']
    pp=BASE/str(rows)/'preflight.json';pre=read(pp);assert f['preflight']==bind(pp)
    b=f['coordinates'];assert bind(b['path'])==b;reference=np.array(np.load(b['path'],mmap_mode='r'),dtype=np.float32,order='C')
    assert reference.shape==(rows,2) and np.isfinite(reference).all();before=hashlib.sha256(reference.tobytes()).hexdigest()
    rs=pre['roles'][role]
    for key in ['nearest','cosine','ids','search_receipt']:assert bind(rs[key]['path'])==rs[key]
    nn=np.load(rs['nearest']['path'],mmap_mode='r');cs=np.load(rs['cosine']['path'],mmap_mode='r');ids=np.load(rs['ids']['path'],mmap_mode='r')
    assert len(ids)==len(nn)==len(cs) and nn.shape[1]==cs.shape[1]==15
    assert first+count<=len(ids) and nn[first:first+count].min()>=0 and nn[first:first+count].max()<rows
    insert=pilot.insert_function();xy=np.empty((count,2),np.float32)
    def invoke(indices):
        placed,receipt=insert(reference,np.ascontiguousarray(nn[indices]),np.ascontiguousarray(cs[indices]),
            epochs=100,negative_sample_rate=5,seed=42,check=lambda:None,query_parallel=True)
        assert receipt['fixed_reference_unchanged'];return placed
    insertion=time.monotonic()
    for lo in range(0,count,1024):
        hi=min(lo+1024,count);xy[lo:hi]=invoke(slice(first+lo,first+hi))
    insertion=time.monotonic()-insertion;assert np.isfinite(xy).all()
    for row in [0,count//2,count-1]:np.testing.assert_array_equal(invoke(np.array([first+row]))[0],xy[row])
    reverse=np.r_[np.arange(8),np.arange(count-8,count)][::-1]
    np.testing.assert_array_equal(invoke(first+reverse),xy[reverse])
    if role=='dev_queries':
        old=np.concatenate([invoke(slice(i,i+128)) for i in range(0,1024,128)])
        np.testing.assert_array_equal(old,xy[:1024])
    assert hashlib.sha256(reference.tobytes()).hexdigest()==before and bind(b['path'])==b
    for key in ['nearest','cosine','ids','search_receipt']:assert bind(rs[key]['path'])==rs[key]
    output=piece_path(rows,arm,role,first,count);output.parent.mkdir(parents=True,exist_ok=True)
    cp=output.with_suffix('.npy');assert not cp.exists();np.save(cp,xy)
    immutable(output,dict(status='complete',registration=bind(REG),fit=bind(fp),preflight=bind(pp),role=role,first=first,rows=count,
        coordinates=bind(cp),id_slice_content_sha256=hashlib.sha256(np.ascontiguousarray(ids[first:first+count]).tobytes()).hexdigest(),
        source_inputs=rs,reference_content_sha256=before,reference_unchanged=True,bitwise_independent_requests=True,
        single_and_reverse_witnesses_passed=True,old128_vs1024_bitwise=True if role=='dev_queries' else None,
        source=bind(Path(__file__)),insertion_seconds=insertion,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R16 placement piece complete',rows,arm,role,first,count,insertion,flush=True)


def assemble(rows,arm):
    rows=int(rows);checked(rows,arm);fp=BASE/str(rows)/arm/'fit.json';f=read(fp);pre=read(BASE/str(rows)/'preflight.json')
    result={}
    for role in ['dev_queries','ref_heldout']:
        rs=pre['roles'][role];assert bind(rs['ids']['path'])==rs['ids'];ids=np.load(rs['ids']['path'],mmap_mode='r')
        xy=np.full((len(ids),2),np.nan,np.float32);proof=[];seconds=0.
        for first,count in plans(role):
            p=piece_path(rows,arm,role,first,count);v=read(p)
            assert v['status']=='complete' and v['registration']==bind(REG) and v['fit']==bind(fp)
            assert v['first']==first and v['rows']==count and v['role']==role and v['source_inputs']==rs
            assert v['reference_unchanged'] and v['bitwise_independent_requests'] and v['single_and_reverse_witnesses_passed']
            assert v['id_slice_content_sha256']==hashlib.sha256(np.ascontiguousarray(ids[first:first+count]).tobytes()).hexdigest()
            b=v['coordinates'];assert bind(b['path'])==b;piece=np.load(b['path'])
            assert piece.shape==(count,2) and piece.dtype==np.float32;xy[first:first+count]=piece
            proof.append(bind(p));seconds+=v['insertion_seconds']
        assert np.isfinite(xy).all();cp=BASE/str(rows)/arm/(role+'.npy');assert not cp.exists();np.save(cp,xy)
        result[role]=dict(coordinates=bind(cp),ids=rs['ids'],pieces=proof,insertion_seconds=seconds)
    immutable(BASE/str(rows)/arm/'placement.json',dict(status='complete',registration=bind(REG),fit=bind(fp),roles=result,
        all_rows_once_in_original_order=True,query_interactions=False,queries_and_heldout_references_excluded_from_fitting=True,
        source=bind(Path(__file__)),completed_utc=now()))


def score(rows,arm):
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.truth import array_sha256
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.openalex_windows_20261024.gpu_rank_v2 import exact_map_rank
    from experiments.tile_zoom_round2_20261022.score import select_truth
    start=time.monotonic();rows=int(rows);checked(rows,arm);rp=BASE/str(rows)/arm/'placement.json';p=read(rp)
    assert p['status']=='complete' and p['registration']==bind(REG) and p['all_rows_once_in_original_order']
    q,r=[np.load(p['roles'][role]['coordinates']['path'],mmap_mode='r') for role in ['dev_queries','ref_heldout']]
    for v in p['roles'].values():
        for key in ['coordinates','ids']:assert bind(v[key]['path'])==v[key]
    source=Source('jina-fineweb-en');qi=np.asarray(source.arrays('dev_queries')[1],np.int64);ri=np.asarray(source.arrays('ref_heldout')[1],np.int64)
    for role,ids in [('dev_queries',qi),('ref_heldout',ri)]:np.testing.assert_array_equal(ids,np.load(p['roles'][role]['ids']['path']))
    assert q.shape==(4096,2) and r.shape==(1000000,2) and not np.intersect1d(qi,ri).size
    scale=next(s for s in read(experiment.REG)['scales'] if s['rows']==rows);tp=Path(scale['truth']['path']);assert bind(tp)==scale['truth']
    m,a=_load_truth_panel(tp.parent);truth=select_truth(m,a,np.arange(4096),qi)
    ranks=exact_map_rank(q,r,qi,ri,truth,k=15)
    identity=dict(dataset='jina-fineweb-en',model=f'r16-{rows}-{arm}',placement='frozen_insert',training_rows=rows,
        reference_panel='heldout-1000000',query_role='dev_queries',query_ids_sha256=array_sha256(qi),
        reference_ids_set_sha256=array_sha256(np.sort(ri)),fit=p['fit'],truth=scale['truth'],condition='restarted_umap_window_diagnostic')
    value=metrics.score_exact(q,r,qi,ri,truth,budgets=metrics.PRIMARY_BUDGETS,scaled_fractions=metrics.SCALED_FRACTIONS,
        k=15,rank_result=ranks,comparison_identity=identity)
    order=np.argsort(ri,kind='stable');witnesses=np.linspace(0,4095,6,dtype=int)
    for i in witnesses:
        d=metrics._map_distance(q[i],r);lo,hi=truth['offsets'][i:i+2];positions=order[np.searchsorted(ri[order],truth['ids'][lo:hi])]
        for j,pos in enumerate(positions):
            assert int((d<d[pos]).sum())==value['rank_strictly_closer'][lo+j]
            assert int((d==d[pos]).sum())==value['rank_tie_count'][lo+j]
        cut=np.partition(d,14)[14];ix=np.flatnonzero(d<=cut);top=ix[np.lexsort((ri[ix],d[ix]))][:15]
        np.testing.assert_array_equal(ri[top],value['map_top15_reference_ids'][i])
    source_rows=source.arrays('ref_heldout')[0];vectors=source.vectors('dev_queries')
    excess,receipt=metrics._top15_source_excess(source.store,source_rows,vectors,value,a['cutoff'],m['metric']);source.close()
    folder=OUT/str(rows)/arm;folder.mkdir(parents=True,exist_ok=True);bindings={}
    for key,array in dict(value,source_distance_excess=excess).items():
        if isinstance(array,np.ndarray):
            path=folder/(key+'.npy');assert not path.exists();np.save(path,array);bindings[key]=bind(path)
    immutable(folder/'summary.json',dict(status='complete',identity=identity,arrays=bindings,global_recall=value['recall'].mean(0).tolist(),
        score=metrics._summary(value),source_distance_excess=metrics._distance_excess_summary(excess),source_read_receipt=receipt,
        query_count=4096,reference_count=1000000,query_coordinates=[p['roles']['dev_queries']['coordinates']],
        reference_coordinates=[p['roles']['ref_heldout']['coordinates']],scalar_ranks_and_top15_passed=True,
        full_reference_scalar_witnesses=witnesses.tolist(),rank_qualification=read(QUAL)['rank_qualification'],
        registration=bind(REG),placement=bind(rp),all_evaluated_queries_fitted=False,query_interactions=False,
        sealed_test_opened=False,source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R16 six-budget score',rows,arm,value['recall'].mean(0).tolist(),flush=True)


def density_admit(rows,arm,role):
    rows=int(rows);checked(rows,arm);fp=BASE/str(rows)/arm/'fit.json';f=read(fp)
    pre=read(BASE/str(rows)/'preflight.json');source=Source('jina-fineweb-en')
    if role=='train':
        c=f['coordinates'];name={524288:'train_512k',2000000:'train_2m',4000000:'train_4m'}[rows];ids=pre['train_ids'];n=rows
    else:
        assert role=='ref_heldout';p=read(BASE/str(rows)/arm/'placement.json');c=p['roles'][role]['coordinates'];ids=p['roles'][role]['ids'];name=role;n=1000000
    assert bind(ids['path'])==ids;np.testing.assert_array_equal(np.load(ids['path']),source.arrays(name)[1])
    sp=ROOT/'data/density/jina-fineweb-en'/f'{name}-prefix{n}/complete.json';s=read(sp)
    assert s['status']=='complete' and s['reference_count']==n and s['role_manifest']==source.record['role_manifest'];source.close()
    assert bind(c['path'])==c
    output=OUT/str(rows)/arm/(role+'-density.json');registration=BASE/str(rows)/arm/(role+'-density-registration.json')
    immutable(registration,dict(coordinates=c,source_radii=str(sp),source_radii_binding=bind(sp),output=str(output),fit=bind(fp),
        role=role,role_ids=ids,original_source_role_order_verified=True,experiment=bind(experiment.REG),evaluation=bind(REG),registered_utc=now()))


def stage():
    from . import density_shape,map_tissue,map_tissue_mass_v2
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    r=read(experiment.REG);assert r['source']==bind(experiment.__file__)
    for c in r['conditions']:
        n,arm=c['rows'],c['arm'];key=f'{n}-{arm}';folder=BASE/str(n)/arm;pieces=[]
        for role in ['dev_queries','ref_heldout']:
            for first,count in plans(role):
                p=piece_path(n,arm,role,first,count);pieces.append(p);jid=f'projection-piece-r16-{key}-{role}-{first:08d}'
                job(jid,[pilot.UMAP_PYTHON,'-m',MODULE+'.negative_window_evaluation','place',n,arm,role,first],
                    seconds=600,threads=4,memory=4,disk=.003,outputs=[p],dependencies=[REG,folder/'fit.json'],priority=74)
                validate(read(ROOT/'specs'/(jid+'.job.json')),read(ROOT/'campaign.json'))
        placement=folder/'placement.json';scorepath=OUT/str(n)/arm/'summary.json'
        job('r16-assemble-'+key,[PYTHON,'-m',MODULE+'.negative_window_evaluation','assemble',n,arm],seconds=120,threads=1,memory=2,disk=.02,
            outputs=[placement],dependencies=[REG,*pieces],priority=27)
        job('r16-score-'+key,[PYTHON,'-m',MODULE+'.negative_window_evaluation','score',n,arm],gpu=True,seconds=300,threads=4,memory=8,disk=.03,
            outputs=[scorepath],dependencies=[REG,placement],priority=27)
        for role in ['train','ref_heldout']:
            name={524288:'train_512k',2000000:'train_2m',4000000:'train_4m'}[n] if role=='train' else role
            count=n if role=='train' else 1000000;sp=ROOT/'data/density/jina-fineweb-en'/f'{name}-prefix{count}/complete.json'
            registration=folder/(role+'-density-registration.json');output=OUT/str(n)/arm/(role+'-density.json');jid='r16-density-'+key+'-'+role
            job(jid+'-admit',[PYTHON,'-m',MODULE+'.negative_window_evaluation','density_admit',n,arm,role],seconds=120,threads=1,memory=2,disk=.01,
                outputs=[registration],dependencies=[REG,folder/'fit.json',sp,*([placement] if role!='train' else [])],priority=90)
            job(jid,[PYTHON,'-m',MODULE+'.density_map',registration],seconds=600,threads=4,memory=6,disk=.01,
                outputs=[output],dependencies=[registration],priority=91)
            shape=density_shape.output(output);tissue=map_tissue.output(output)
            job(jid+'-shape',[PYTHON,'-m',MODULE+'.density_shape','run',output],seconds=600,threads=4,memory=8,disk=.01,
                outputs=[shape],dependencies=[output],priority=94)
            job(jid+'-tissue',[PYTHON,'-m',MODULE+'.map_tissue','run',output],seconds=600,threads=4,memory=8,disk=.01,
                outputs=[tissue],dependencies=[output],priority=94)
            job(jid+'-mass-v2',[PYTHON,'-m',MODULE+'.map_tissue_mass_v2','run',tissue],seconds=300,threads=2,memory=6,disk=.01,
                outputs=[map_tissue_mass_v2.output(tissue)],dependencies=[tissue],priority=95)
            pool=OUT/str(n)/arm/(role+'-density-policy.json')
            job(jid+'-pool',[PYTHON,'-m',MODULE+'.density_pool_check',output,pool],seconds=120,threads=1,memory=2,disk=.01,
                outputs=[pool],dependencies=[output],priority=94)
    immutable(REG,dict(status='registered',experiment=bind(experiment.REG),source=bind(Path(__file__)),qualification=bind(QUAL),
        numerical_cores=q['numerical_sources'],conditions=r['conditions'],independent_roles=['dev_queries','ref_heldout'],
        each_role_partitioned_with_original1024_batch_boundaries=True,queries_and_heldout_references_do_not_interact=True,
        exact_source_inputs_reused_without_new_search=True,source_density_roles=['own_training_support','fixed_heldout_1m'],
        complete_all_six_retrieval_and_ffr_budgets=True,corrected_fog_mass_required=True,
        primary_and_factorial_contrasts_preserved=r['primary_contrast'],protected_roles_opened=False,registered_utc=now()))
    print('R16 insertion, exactscores and bothdensity populations admitted for12conditions')


if __name__=='__main__':
    {'qualify':qualify,'stage':stage,'place':place,'assemble':assemble,'score':score,'density_admit':density_admit}[sys.argv[1]](*sys.argv[2:])
