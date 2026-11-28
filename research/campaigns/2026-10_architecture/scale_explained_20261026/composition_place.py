"""Compose frozen linear-radius density maps with halving8to4 query placement."""
from .common import *
from .jobs import enqueue,spec
from experiments.openalex_scale48_20261024 import query_racing_core as core
import multiprocessing as mp
import numpy as np
import sys
import time

REG=ROOT/'registrations/density-halving-composition-v1.json'


def load(binding): return np.load(checked(binding),mmap_mode='r')


def register():
    cases=[]
    for support in [2,4]:
        for n in [1000000,4000000]:
            key=f'support{support}m-ref{n//1000000}m'
            tag=f'support{support}m-reference{n//1000000}m-direct512'
            name=tag+('-linear_radius' if (support,n)==(2,1000000) else '-density-linear_radius')
            fit=PRIOR/'fits'/name/'fit.json'
            prep=PRIOR/'data/reference-only-queries'/name/'complete.json'
            placement=PRIOR/'placements'/name/'querylines8_s2/dev_queries.00000000-4096.json'
            native=PRIOR/'fits'/(tag+'-cold1000-s42')/'fit.json'
            cases.append(dict(key=key,support_rows=support*1000000,references=n,fit=bind(fit),preparation=bind(prep),
                initial_placement=bind(placement),native_fit=bind(native),
                controls=dict(density_four_start=bind(PRIOR/'placements'/name/'querymultistart_ff4_s2/dev_queries.00000000-4096.json'),
                    native_halving=bind(PRIOR/'placements'/(tag+'-cold1000-s42')/'queryrace_halving8to4/dev_queries.00000000-4096.json'))))
    qual=PRIOR/'reports/query-racing-qualification-v1.json';q=read(qual)
    assert q['status']=='passed' and q['core']==bind(core.__file__)
    immutable(REG,dict(status='registered',source=bind(__file__),core=bind(core.__file__),qualification=bind(qual),
        cases=cases,method='queryrace_halving8to4',reference_treatment='existing frozen linear_radius density flow',
        selection='All four matched support/reference cells retained; no choice from new outcomes.',
        next_evaluation='Score against density_four_start and native_halving. Rebuild fine-cell membership and source indexes before routing, because coordinate-dependent cells can change.',
        gates='All six paired recall-budget lower bounds>=-0.002 against native_halving; zero owner/half-open-bound violations. Density reused only with its unchanged reference-coordinate binding; report owner uncertainty.',
        timing='Per-query placement CPU and worker wall plus whole-job resources; source lookup/preparation and density fitting are inherited costs and must be added for an end-to-end claim.'))
    for case in cases:
        output=ROOT/'placements/density-halving'/case['key']/'receipt.json'
        enqueue(spec('composition-place-'+case['key'],MODULE+'.composition_place',['run',case['key']],
            threads=4,memory=8,seconds=1200,disk=.1,outputs=[output]),
            dependencies=[{**bind(REG),'status':'registered'}])


def task(args):
    rows,points,positives,initial,radii,lower,upper=args
    from threadpoolctl import threadpool_limits
    results=[]
    with threadpool_limits(1):
        for i,row in enumerate(rows):
            wall=time.monotonic();cpu=time.process_time()
            value=core.optimize(points,positives[i],initial[i],radii[i],lower[i],upper[i],'halving8to4')
            results.append((int(row),value,time.monotonic()-wall,time.process_time()-cpu))
    return results


def run(key):
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    reg=read(REG);assert reg['source']==bind(__file__) and reg['core']==bind(core.__file__)
    case=next(c for c in reg['cases'] if c['key']==key);start=time.monotonic()
    fit=read(checked(case['fit']));p=read(checked(fit['partition']));prep=read(checked(case['preparation']))
    baseline=read(checked(case['initial_placement']));assert prep['fit']==baseline['fit']==case['fit']
    assert fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
    world=load(fit['coordinates']);anchors=load(fit['query_source15']);initial=load(baseline['coordinates'])
    a={k:load(prep['arrays'][k]) for k in ['scale','lower','upper']}
    n=case['references'];owner=load(p['owner']);qo=owner[n:];owner=owner[:n]
    assert len(qo)==4096 and (owner[anchors]==qo[:,None]).all()
    order=np.argsort(owner,kind='stable');sizes=np.bincount(owner);begin=np.r_[0,np.cumsum(sizes)[:-1]]
    tasks=[];witnesses={}
    for cell in np.unique(qo):
        refs=order[begin[cell]:begin[cell]+sizes[cell]];points=np.asarray(world[refs]);queries=np.flatnonzero(qo==cell)
        for first in range(0,len(queries),16):
            rows=queries[first:first+16]
            args=(rows,points,np.asarray(world[anchors[rows]]),initial[rows],a['scale'][rows],a['lower'][rows],a['upper'][rows])
            tasks.append(args)
            for i,row in enumerate(rows):
                if row in [0,2048,4095]:witnesses[int(row)]=(args,i)
    coords=np.empty((4096,2));proxy=np.empty(4096);cpu=np.empty(4096);wall=np.empty(4096);sweeps=np.empty(4096,np.int32)
    seen=np.zeros(4096,bool)
    with mp.get_context('spawn').Pool(4) as pool:
        for records in pool.imap_unordered(task,tasks):
            for row,value,w,c in records:
                assert not seen[row];seen[row]=True;coords[row]=value['coordinates'];proxy[row]=value['proxy']
                wall[row]=w;cpu[row]=c;sweeps[row]=value['sweeps']
    assert seen.all()
    for row in [4095,2048,0]:
        args,i=witnesses[row]
        single=(np.array([row]),args[1],*[v[i:i+1] for v in args[2:]])
        replay=task(single)[0][1]
        np.testing.assert_array_equal(replay['coordinates'],coords[row]);assert replay['proxy']==proxy[row]
    audit=Rectangles(p).audit(initial,coords)
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    checked(fit['coordinates']);checked(fit['query_source15'])
    folder=ROOT/'placements/density-halving'/key;folder.mkdir(parents=True,exist_ok=False);arrays={}
    for name,value in dict(coordinates=coords,proxy=proxy,cpu_seconds=cpu,worker_wall_seconds=wall,sweeps=sweeps).items():
        path=folder/(name+'.npy');np.save(path,value);arrays[name]=bind(path)
    immutable(folder/'receipt.json',dict(status='complete',registration=bind(REG),case=case,fit=case['fit'],
        coordinates=arrays['coordinates'],arrays=arrays,method='queryrace_halving8to4',
        independent_request_witnesses=[4095,2048,0],bitwise_independent_requests=True,
        reference_coordinates_unchanged=True,query_interactions=False,selection_uses_evaluation_truth=False,
        containment=audit,method_cpu_seconds=float(cpu.sum()),method_worker_wall_seconds=float(wall.sum()),
        cpu_seconds_quantiles=np.quantile(cpu,[0,.5,.95,1]).tolist(),
        elapsed_seconds=time.monotonic()-start,timing_scope=reg['timing'],completed_utc=now()))
    print(key,'density + halving placement complete',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
