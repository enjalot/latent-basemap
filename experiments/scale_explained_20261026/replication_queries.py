"""Qualify query insertion replay, then evaluate the conditional map repeats."""
from .common import *
from .jobs import enqueue,spec
from . import insertion_pipeline as core
from . import map_score
import multiprocessing as mp
import numpy as np
import sys
import time

REG=ROOT/'registrations/conditional-map-insertion-v1.json'
QUAL=ROOT/'reports/insertion-pipeline-replay-v1.json'
NATIVE='support4m-reference4m-direct512-cold1000-s42'
METHODS=dict(geometry='querygeometry_source15_r1',lines1='querylines8_s1',lines2='querylines8_s2',
    four_start='querymultistart_ff4_s2',halving='queryrace_halving8to4')


def load(binding):return np.load(checked(binding),mmap_mode='r')


def save(folder,arrays):
    folder.mkdir(parents=True,exist_ok=True);result={}
    for k,v in arrays.items():
        path=folder/(k+'.npy');assert not path.exists();np.save(path,v);result[k]=bind(path)
    return result


def sources():
    from experiments.openalex_scale48_20261024 import reference_queries,reference_geometry
    return [bind(v) for v in [__file__,core.__file__,reference_queries.__file__,reference_geometry.__file__,
        core.geometry.__file__,core.lines.__file__,core.multi.__file__,core.racing.__file__,
        sys.modules[core.source_chart.__module__].__file__,sys.modules[core.fermi_optimize.__module__].__file__]]


def register():
    native=PRIOR/'fits'/NATIVE/'fit.json';fit=read(native)
    cases=[dict(name=f'actual4m4m-initnoise001-s{seed}',fit_path=str(ROOT/'fits'/f'actual4m4m-initnoise001-s{seed}'/'fit.json'),
        fit_registration=bind(ROOT/'registrations'/f'actual4m4m-initnoise001-s{seed}.json')) for seed in [43,44]]
    immutable(REG,dict(status='registered',source=bind(__file__),sources=sources(),cases=cases,
        native_fit=bind(native),native_preparation=bind(PRIOR/'data/reference-only-queries'/NATIVE/'complete.json'),
        native_placements={k:bind(PRIOR/'placements'/NATIVE/m/'dev_queries.00000000-4096.json') for k,m in
                           dict(METHODS,micro='micro_source10',fermi='queryfermi_source10').items()},
        native_scores={k:bind(PRIOR/'scores'/NATIVE/METHODS[k]/fit['panel']/'summary.json') for k in ['four_start','halving']},
        groups=read(PRIOR/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'],
        method='Unchanged micro, Fermi64, geometry, lines8_s2, then both four-start and halving8to4 on each conditional reference map.',
        qualification='Native map preparation arrays and all CPU placement stages replay on12 fixed queries. Unchanged qualified GPU Fermi function receives the same array arguments and uses the existing independent/reversed-request witnesses.',
        contrasts='Each repeat versus original map for both search methods, and halving minus four-start within each repeat; six budgets with paired family95% intervals.',
        uncertainty='Two1%-noise runs conditional on one teacher/partition/reference graph. Not an estimate of independent whole-pipeline seed variance.',
        source_gram_reuse='Permitted only after query IDs and all15 reference anchor IDs replay exactly; source Gram does not depend on reference map coordinates.'))
    enqueue(spec('insertion-pipeline-replay-v1',MODULE+'.replication_queries',['qualify'],threads=4,memory=8,
        seconds=900,disk=.01,outputs=[QUAL]),dependencies=[{**bind(REG),'status':'registered'}])
    for c in cases:
        name=c['name'];folder=ROOT/'placements/conditional'/name
        for action,threads,memory,seconds,gpu,output,deps in [
            ('prepare',4,10,1800,False,folder/'preparation.json',[dict(path=c['fit_path'],status='complete'),dict(path=str(QUAL),status='passed')]),
            ('fermi',4,10,600,True,folder/'fermi.json',[dict(path=str(folder/'preparation.json'),status='complete')]),
            ('search',4,8,1800,False,folder/'search.json',[dict(path=str(folder/'fermi.json'),status='complete')]),
            ('score',2,8,900,False,folder/'scores.json',[dict(path=str(folder/'search.json'),status='complete')])]:
            enqueue(spec('conditional-query-'+name+'-'+action,MODULE+'.replication_queries',[action,name],
                threads=threads,memory=memory,seconds=seconds,gpu=gpu,disk=.1,outputs=[output]),
                dependencies=[{**bind(REG),'status':'registered'},*deps])


def validate():
    reg=read(REG);assert reg['source']==bind(__file__) and reg['sources']==sources();return reg


def context(name):
    reg=validate();case=next(v for v in reg['cases'] if v['name']==name)
    fp=Path(case['fit_path']);fit=read(fp);assert fit['status']=='complete' and fit['registration']==case['fit_registration']
    native=read(checked(reg['native_fit']));assert fit['partition']==native['partition']
    p=read(checked(fit['partition']));world=load(fit['coordinates']);anchors=load(fit['query_source15'])
    np.testing.assert_array_equal(anchors,load(native['query_source15']))
    return reg,case,fp,fit,p,world,anchors,ROOT/'placements/conditional'/name


def qualify():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);reg=validate();start=time.monotonic();fit=read(checked(reg['native_fit']));p=read(checked(fit['partition']))
    world=load(fit['coordinates']);anchors=load(fit['query_source15']);owner=load(p['owner']);ids=load(p['ids']);n=fit['reference_count']
    prep=read(checked(reg['native_preparation']));a={k:load(b) for k,b in prep['arrays'].items()}
    rows=np.unique(np.r_[np.linspace(0,4095,10,dtype=int),2048,4095]).astype(int)
    prepared=core.prepare_arrays(world,owner[:n],owner[n:][rows],ids[n:][rows],anchors[rows],p,a['gram'][rows])
    for k,v in prepared.items():np.testing.assert_array_equal(v,a[k][rows])
    old={k:load(read(checked(b))['coordinates']) for k,b in reg['native_placements'].items()}
    actual=core.micro(a,world,anchors,rows);np.testing.assert_array_equal(actual,old['micro'][rows])
    order=np.argsort(owner[:n],kind='stable');counts=np.bincount(owner[:n]);starts=np.r_[0,np.cumsum(counts)]
    for row in rows:
        cell=owner[n+row];refs=order[starts[cell]:starts[cell+1]]
        result=core.search_one(np.asarray(world[refs]),np.asarray(world[anchors[row]]),old['micro'][row],old['fermi'][row],
            a['scale'][row],a['lower'][row],a['upper'][row],full_witness=True)
        for k,v in result['coordinates'].items():np.testing.assert_array_equal(v,old[k][row])
    immutable(QUAL,dict(status='passed',registration=bind(REG),sources=sources(),rows=rows.tolist(),
        preparation_arrays_replayed=list(prepared),placement_stages_replayed=['micro',*METHODS],
        all_geometry_candidates_exhaustively_scored=True,GPU_function_unchanged=True,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Insertion pipeline qualified',len(rows),'queries',flush=True)


def prepare(name):
    start=time.monotonic();reg,c,fp,fit,p,world,anchors,folder=context(name)
    assert read(QUAL)['status']=='passed'
    old=read(checked(reg['native_preparation']));gram=load(old['arrays']['gram'])
    owner=load(p['owner']);ids=load(p['ids']);n=fit['reference_count']
    a=core.prepare_arrays(world,owner[:n],owner[n:],ids[n:],anchors,p,gram)
    value=core.micro(a,world,anchors,np.arange(len(anchors)))
    for rows in [np.array([4095,2048,0]),np.array([0])]:np.testing.assert_array_equal(core.micro(a,world,anchors,rows),value[rows])
    records=save(folder/'preparation',a);micro=save(folder/'micro',dict(coordinates=value))['coordinates']
    immutable(folder/'preparation.json',dict(status='complete',registration=bind(REG),qualification=bind(QUAL),
        fit=bind(fp),arrays=records,micro=micro,query_source15=fit['query_source15'],
        source_gram=old['arrays']['gram'],source_anchor_identity_replayed=True,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def fermi(name):
    from experiments.openalex_windows_20261024.prepare import setup
    from basemap.run_controller import require_active_lease
    start=time.monotonic();require_active_lease();reg,c,fp,fit,p,world,anchors,folder=context(name)
    prep=read(folder/'preparation.json');assert prep['fit']==bind(fp)
    a={k:load(b) for k,b in prep['arrays'].items()};initial=load(prep['micro']);torch=setup()
    value=core.fermi(torch,a,world,initial,np.arange(len(initial)))
    for rows in [np.array([0,2048,4095]),np.array([4095,2048,0]),np.array([0])]:
        np.testing.assert_array_equal(core.fermi(torch,a,world,initial,rows),value[rows])
    audit=core.Rectangles(p).audit(initial,value)
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    arrays=save(folder/'fermi',dict(coordinates=value))
    immutable(folder/'fermi.json',dict(status='complete',registration=bind(REG),fit=bind(fp),arrays=arrays,
        preparation=bind(folder/'preparation.json'),containment=audit,bitwise_independent_requests=True,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def task(args):
    from threadpoolctl import threadpool_limits
    rows,points,positive,micro,fermi,scale,lower,upper=args
    with threadpool_limits(1):
        return [(int(row),core.search_one(points,positive[i],micro[i],fermi[i],scale[i],lower[i],upper[i],
            full_witness=int(row) in [0,2048,4095])) for i,row in enumerate(rows)]


def search(name):
    start=time.monotonic();reg,c,fp,fit,p,world,anchors,folder=context(name)
    prep=read(folder/'preparation.json');fermi=read(folder/'fermi.json')
    assert prep['fit']==fermi['fit']==bind(fp)
    a={k:load(b) for k,b in prep['arrays'].items()};initial=load(prep['micro']);optimized=load(fermi['arrays']['coordinates'])
    owner=load(p['owner']);n=fit['reference_count'];qo=owner[n:];owner=owner[:n]
    order=np.argsort(owner,kind='stable');counts=np.bincount(owner);starts=np.r_[0,np.cumsum(counts)]
    tasks=[];witnesses={};nq=len(anchors)
    for cell in np.unique(qo):
        refs=order[starts[cell]:starts[cell+1]];points=np.asarray(world[refs]);rows=np.flatnonzero(qo==cell)
        for first in range(0,len(rows),16):
            rr=rows[first:first+16];args=(rr,points,np.asarray(world[anchors[rr]]),initial[rr],optimized[rr],
                a['scale'][rr],a['lower'][rr],a['upper'][rr]);tasks.append(args)
            for i,row in enumerate(rr):
                if row in [0,2048,4095]:witnesses[int(row)]=(args,i)
    coordinates={k:np.empty((nq,2)) for k in METHODS}
    cpu={k:np.empty(nq) for k in ['geometry','lines','four_start','halving']};wall={k:np.empty(nq) for k in cpu};seen=np.zeros(nq,bool)
    with mp.get_context('spawn').Pool(4) as pool:
        for records in pool.imap_unordered(task,tasks):
            for row,v in records:
                assert not seen[row];seen[row]=True
                for k,a0 in coordinates.items():a0[row]=v['coordinates'][k]
                for k in cpu:cpu[k][row]=v['cpu_seconds'][k];wall[k][row]=v['wall_seconds'][k]
    assert seen.all()
    for row in [4095,2048,0]:
        args,i=witnesses[row];single=(np.array([row]),args[1],*[v[i:i+1] for v in args[2:]])
        actual=task(single)[0][1]
        for k in coordinates:np.testing.assert_array_equal(actual['coordinates'][k],coordinates[k][row])
    audits={k:core.Rectangles(p).audit(initial,v) for k,v in coordinates.items()}
    assert all(a['finite'] and a['ownership_violations']==a['outside_original_bounds']==0 for a in audits.values())
    immutable(folder/'search.json',dict(status='complete',registration=bind(REG),fit=bind(fp),
        preparation=bind(folder/'preparation.json'),fermi=bind(folder/'fermi.json'),
        coordinates=save(folder/'search',coordinates),cpu_seconds=save(folder/'cpu',cpu),wall_seconds=save(folder/'wall',wall),
        total_method_cpu_seconds={k:float(v.sum()) for k,v in cpu.items()},containment=audits,
        bitwise_independent_requests=True,query_interactions=False,evaluation_truth_opened=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def score(name):
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.openalex_scale48_20261024.global_structure_core import family_summary
    start=time.monotonic();reg,c,fp,fit,p,world,anchors,folder=context(name)
    placement=read(folder/'search.json');assert placement['fit']==bind(fp)
    ids=load(p['ids']);n=fit['reference_count'];qi=ids[n:];ri=ids[:n];groups=load(reg['groups'])
    native={k:read(checked(b)) for k,b in reg['native_scores'].items()};tp=native['halving']['identity']['truth'];checked(tp)
    meta,a=_load_truth_panel(Path(tp['path']).parent);truth={**meta,**a};records={};values={}
    for method in ['four_start','halving']:
        q=load(placement['coordinates'][method]);identity=dict(native[method]['identity'],fit=bind(fp),model=name)
        value,proof=map_score.global_score(q,world,qi,ri,truth,identity);values[method]=value['recall']
        saved=map_score.save(folder/'scores'/method,value)
        records[method]=dict(**saved,qualification=proof,paired_native=family_summary(value['recall']-load(native[method]['arrays']['recall']),groups))
    immutable(folder/'scores.json',dict(status='complete',registration=bind(REG),fit=bind(fp),placement=bind(folder/'search.json'),
        scores=records,paired_halving_minus_four_start=family_summary(values['halving']-values['four_start'],groups),
        scope=reg['uncertainty'],elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
