"""Rebuild density-map indexes, replay selected routing, then score fixed windows."""
from .common import *
from .jobs import enqueue,spec
from . import routing_pipeline as core
from . import map_score
import numpy as np
import sys
import time

REG=ROOT/'registrations/density-routing-composition-v1.json'
QUAL=ROOT/'reports/routing-pipeline-replay-v1.json'
ARMS=['crossfit195','worst195']
PARENTS=['optional_mass095','optional_mass098']


def load(binding):return np.load(checked(binding),mmap_mode='r')


def save_arrays(folder,values):
    folder.mkdir(parents=True,exist_ok=True);saved={}
    for key,value in values.items():
        path=folder/(key+'.npy');assert not path.exists();np.save(path,value);saved[key]=bind(path)
    return saved


def sources():
    return [bind(m.__file__) for m in [core,core.bulk,core.quadrant,core.quadrant.budget,core.mixed,
        core.fine_core,core.prediction,core.prediction.old,core.prediction.old.old,
        core.prediction.old.old.histparent,core.stopping,core.stopping.old,core.calibration,core.calibration.parent]]


def old_index(binding):
    d=read(checked(binding));a={k:load(v) for k,v in d['arrays'].items()}
    return d,dict(a,nodes=d['nodes'],tree=core.bulk.tree_state(d['nodes'],a['populations']))


def register():
    cases=[]
    for c in read(ROOT/'registrations/density-halving-composition-v1.json')['cases']:
        key=c['key'];old=PRIOR/'reports/source-stopping-routing'/key/'routes.json'
        d=read(old);idx=read(checked(d['source_index']))
        cases.append(dict(**c,source_routes=bind(old),native_index=d['source_index'],
            native_coarse_index=idx['parent_source_index'],source_weights=d['source_weights'],inputs=d['inputs'],
            placement_path=str(ROOT/'placements/density-halving'/key/'receipt.json'),
            native_scores={a:bind(PRIOR/'window-scores/worst-fold-windows'/key/a/'summary.json') for a in ARMS}))
    immutable(REG,dict(status='registered',source=bind(__file__),numerical_sources=sources(),cases=cases,
        groups=read(PRIOR/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'],
        hypothesis='Density and halving preserve routed retrieval when geometry-dependent fine cells and anchor postings are rebuilt.',
        controls='Native-map minimal pipeline must replay saved selected unions and request/payload counts before density-map production.',
        treatment='Same fixed owner rectangles, two midpoint refinements, rebuilt reference anchor incidence counts, frozen distance kernel, frozen optional95/98 request-pool selection and crossfit195/worst195 source-only calibration.',
        guards='Every query payload<=bulk12, max8 requests, mean requests/bulk12<=2. All six paired identity-family95% recall lower bounds>=-0.002 against undeformed pipeline.',
        truth_policy='Index construction and routing use no evaluation truth. Complete routes are saved and bound before scoring.',
        timing='Index build and complete minimal route chain are measured. Source lookup, source weights, placement, reference fitting and retrieval ranking remain separately accounted costs.'))
    enqueue(spec('routing-pipeline-replay-v1',MODULE+'.composition_routing',['qualify'],threads=2,memory=8,
        seconds=900,disk=.01,outputs=[QUAL]),dependencies=[{**bind(REG),'status':'registered'}])
    for c in cases:
        key=c['key'];folder=ROOT/'routing/composition'/key
        for action,threads,memory,seconds,disk,output,deps in [
            ('index',2,10,1200,2,folder/'index.json',[dict(path=str(QUAL),status='passed')]),
            ('route',2,8,5400,.4,folder/'routes.json',[dict(path=str(folder/'index.json'),status='complete')]),
            ('score',2,8,1200,.2,folder/'scores.json',[dict(path=str(folder/'routes.json'),status='complete'),dict(path=c['placement_path'],status='complete')])]:
            enqueue(spec('composition-routing-'+key+'-'+action,MODULE+'.composition_routing',[action,key],
                threads=threads,memory=memory,seconds=seconds,disk=disk,outputs=[output]),
                dependencies=[{**bind(REG),'status':'registered'},*deps])


def context(key):
    reg=read(REG);assert reg['source']==bind(__file__) and reg['numerical_sources']==sources()
    c=next(v for v in reg['cases'] if v['key']==key)
    fit=read(checked(c['fit']));p=read(checked(fit['partition']));n=c['references'];b=c['inputs']
    assert fit['partition']==b['reference_partition']
    owner=load(p['owner']);ids=load(p['ids']);train_owner=load(b['training_owner']);anchors=load(b['anchors'])
    np.testing.assert_array_equal(ids[n:],load(b['anchor_query_ids']))
    w=read(checked(c['source_weights']))
    assert w['anchors']==b['anchors'] and w['query_ids']==b['anchor_query_ids'] and not w['evaluation_truth_opened']
    return reg,c,fit,p,dict(owner=owner,ids=ids,training_owner=train_owner,anchors=anchors,
        weights=load(w['arrays']['weights']),diagnostics=load(w['arrays']['diagnostics']))


def qualify():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);reg=read(REG);records=[];start=time.monotonic()
    for c in reg['cases']:
        key=c['key'];_,_,_,_,x=context(key)
        _,fine=old_index(c['native_index']);_,coarse=old_index(c['native_coarse_index']);prep=core.prepare(fine,coarse)
        old=read(checked(c['source_routes']));stored={a:{k:load(old['arms'][a][k]) for k in ['loaded_leaves','request_count','loaded_references','selected_score_mass']}
            for a in ['bulk12_replay','mixed050_replay','priced_fine075_replay','distance_kernel',*PARENTS]}
        n=c['references']
        for row in [0,819,2048,4095]:
            result,_=core.one(fine,coarse,prep,x['anchors'][row],x['training_owner'],int(x['owner'][n+row]),x['weights'][row],x['diagnostics'][row])
            for arm,expected in stored.items():
                np.testing.assert_array_equal(result[arm]['loaded_leaves'],np.flatnonzero(expected['loaded_leaves'][row]))
                for field in ['request_count','loaded_references']:assert result[arm][field]==expected[field][row]
                if arm in PARENTS or arm=='distance_kernel':assert result[arm]['selected_score_mass']==expected['selected_score_mass'][row]
        records.append(dict(key=key,rows=[0,819,2048,4095],replayed_arms=list(stored)))
        print('Routing pipeline replay',key,flush=True)
    immutable(QUAL,dict(status='passed',source=bind(__file__),registration=bind(REG),numerical_sources=sources(),
        exact_saved_route_replays=records,evaluation_truth_opened=False,seconds=time.monotonic()-start,completed_utc=now()))


def index(key):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);start=time.monotonic();cpu=time.process_time();reg,c,fit,p,x=context(key)
    q=read(QUAL);assert q['status']=='passed' and q['registration']==bind(REG)
    n=c['references'];r=load(fit['coordinates']);lo=load(p['lower']);hi=load(p['upper'])
    refs=load(c['inputs']['reference_anchors'])[:n]
    np.testing.assert_array_equal(load(c['inputs']['reference_anchor_ids'])[:n],x['ids'][:n])
    coarse=core.quadrant.refine(p['geometry']['nodes'],r,x['owner'][:n],lo,hi)
    fine=core.fine_core.refine(coarse,r)
    folder=ROOT/'routing/composition'/key;records={}
    for name,obj in [('coarse',coarse),('fine',fine)]:
        csr=core.quadrant.inverted_counts(refs,obj['reference_cell'],c['support_rows'],len(obj['populations']))
        values={k:v for k,v in obj.items() if isinstance(v,np.ndarray)};values.update(csr)
        arrays=save_arrays(folder/name,values)
        records[name]=dict(nodes=obj['nodes'],arrays=arrays)
        np.testing.assert_array_equal(obj['cell_owner'][obj['reference_cell']],x['owner'][:n])
        del csr,values
    old=read(checked(c['native_index']));oldcell=load(old['arrays']['reference_cell'])
    # Cell labels can differ after an empty cell appears; compare geometric bounds.
    oldlo=load(old['arrays']['cell_lower'])[oldcell];oldhi=load(old['arrays']['cell_upper'])[oldcell]
    moved=np.any(oldlo!=fine['cell_lower'][fine['reference_cell']],axis=1)|np.any(oldhi!=fine['cell_upper'][fine['reference_cell']],axis=1)
    immutable(folder/'index.json',dict(status='complete',registration=bind(REG),qualification=bind(QUAL),case=c,
        fit=c['fit'],reference_coordinates=fit['coordinates'],records=records,
        reference_count=n,source_support_rows=c['support_rows'],changed_reference_cell_bounds=int(moved.sum()),
        evaluation_truth_opened=False,query_rows_used_to_build_index=0,
        all_original_owners_preserved=True,cpu_seconds=time.process_time()-cpu,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Density routing index',key,'references in changed cells',int(moved.sum()),flush=True)


def route(key):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);start=time.monotonic();cpu=time.process_time();reg,c,fit,p,x=context(key)
    folder=ROOT/'routing/composition'/key;ip=folder/'index.json';receipt=read(ip)
    assert receipt['status']=='complete' and receipt['registration']==bind(REG)
    def restore(name):
        d=receipt['records'][name];v={k:load(b) for k,b in d['arrays'].items()}
        return dict(v,nodes=d['nodes'],tree=core.bulk.tree_state(d['nodes'],v['populations']))
    fine,coarse=restore('fine'),restore('coarse');prepared=core.prepare(fine,coarse)
    nq=len(x['anchors']);n=c['references'];nf=len(fine['populations'])
    fields=['request_count','loaded_references','selected_score_mass']
    values={a:dict(loaded_leaves=np.zeros((nq,nf),bool),request_count=np.empty(nq,np.int64),
        loaded_references=np.empty(nq,np.int64),selected_score_mass=np.empty(nq)) for a in ['bulk12_replay',*PARENTS]}
    wall=np.empty(nq);worker_cpu=np.empty(nq);witness={}
    for row in range(nq):
        t=time.monotonic();ct=time.process_time()
        result,_=core.one(fine,coarse,prepared,x['anchors'][row],x['training_owner'],int(x['owner'][n+row]),x['weights'][row],x['diagnostics'][row])
        wall[row]=time.monotonic()-t;worker_cpu[row]=time.process_time()-ct
        for arm,v in values.items():
            v['loaded_leaves'][row,result[arm]['loaded_leaves']]=True
            for k in fields:v[k][row]=result[arm][k]
        if row in [0,2048,4095]:witness[row]=result
    for row in [4095,2048,0]:
        result,_=core.one(fine,coarse,prepared,x['anchors'][row],x['training_owner'],int(x['owner'][n+row]),x['weights'][row],x['diagnostics'][row])
        for arm in witness[row]:
            for k in result[arm]:np.testing.assert_array_equal(result[arm][k],witness[row][arm][k])
    groups=load(reg['groups']);a,b=(values[n] for n in PARENTS);bulk=values['bulk12_replay'];calibrations={};choices={}
    for arm in ARMS:
        policy=next(v for v in core.calibration.POLICIES if v['arm']==arm)
        choice,detail=core.calibration.choose(policy,a['selected_score_mass'],b['selected_score_mass'],
            a['request_count'],b['request_count'],bulk['request_count'],groups)
        calibrations[arm]=dict(detail,folds=detail['folds'].tolist());choices[arm]=choice
        values[arm]={k:np.where(choice[:,None],b[k],a[k]) if a[k].ndim==2 else np.where(choice,b[k],a[k]) for k in a}
    for arm,v in values.items():
        assert (v['loaded_references']<=bulk['loaded_references']).all() and v['request_count'].max()<=8
        for row in range(nq):
            selected=np.flatnonzero(v['loaded_leaves'][row]);cover=core.bulk.exact_cover(fine['tree'],selected)
            assert len(cover)==v['request_count'][row] and fine['populations'][selected].sum()==v['loaded_references'][row]
    saved={arm:save_arrays(folder/'routes'/arm,v) for arm,v in values.items()}
    timing=save_arrays(folder/'routes/timing',dict(wall_seconds=wall,cpu_seconds=worker_cpu))
    immutable(folder/'routes.json',dict(status='complete',registration=bind(REG),index=bind(ip),arms=saved,
        calibrations=calibrations,choices=save_arrays(folder/'routes/choices',choices),timing=timing,
        all_payload_caps_and_max8_requests_passed=True,independent_request_witnesses=[4095,2048,0],
        mean_request_ratios={arm:float(values[arm]['request_count'].sum()/bulk['request_count'].sum()) for arm in ARMS},
        evaluation_truth_opened=False,method_cpu_seconds=float(worker_cpu.sum()),method_wall_seconds=float(wall.sum()),
        cpu_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Density routes frozen',key,flush=True)


def score(key):
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.openalex_scale48_20261024.global_structure_core import family_summary
    start=time.monotonic();reg,c,fit,p,x=context(key);folder=ROOT/'routing/composition'/key
    route=read(folder/'routes.json');assert route['status']=='complete' and not route['evaluation_truth_opened']
    binding=bind(folder/'routes.json');index=read(checked(route['index']))
    cells=load(index['records']['fine']['arrays']['reference_cell']);groups=load(reg['groups'])
    placement=read(c['placement_path']);assert placement['fit']==c['fit']
    q=load(placement['coordinates']);r=load(fit['coordinates']);n=c['references'];ids=x['ids'];records={}
    for arm in ARMS:
        before=read(checked(c['native_scores'][arm]));tp=before['truth'];checked(tp)
        meta,arrays=_load_truth_panel(Path(tp['path']).parent);truth={**meta,**arrays}
        masks=load(route['arms'][arm]['loaded_leaves'])
        result=map_score.view_score(q,r,ids[n:],ids[:n],truth,cells,(np.flatnonzero(v) for v in masks))
        np.testing.assert_array_equal(result['eligible_reference_count'],load(route['arms'][arm]['loaded_references']))
        saved=map_score.save(folder/'scores'/arm,result)
        pair=family_summary(result['recall']-load(before['arrays']['recall']),groups)
        gate=all(v>=-.002 for v in pair['ci95'][0]) and route['mean_request_ratios'][arm]<=2
        records[arm]=dict(**saved,paired_recall=pair,gate_passed=gate,
            mean_request_ratio=route['mean_request_ratios'][arm],native_score=c['native_scores'][arm])
    assert bind(folder/'routes.json')==binding
    immutable(folder/'scores.json',dict(status='complete',registration=bind(REG),routes=binding,
        placement=bind(c['placement_path']),arms=records,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Density routing scores',key,{a:r['gate_passed'] for a,r in records.items()},flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
