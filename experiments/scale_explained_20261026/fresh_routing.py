"""Development-frozen request prices applied to independent primary queries."""
from .common import *
from .jobs import enqueue,spec
from . import fresh_primary,fresh_source_lookup,composition_routing as parent
from . import routing_pipeline as core
import numpy as np
import sys
import time

REG=ROOT/'registrations/fresh-primary-routing-v1.json'
PRICES=ROOT/'routing/fresh-primary/development-prices.json'
ARMS=['crossfit195','worst195']
PARENTS=['optional_mass095','optional_mass098']


def load(b):return np.load(checked(b),mmap_mode='r')


def register():
    old=read(parent.REG);c=next(v for v in old['cases'] if v['key']=='support4m-ref4m')
    primary=read(fresh_primary.REG)
    assert c['native_fit']==primary['references']['native_fit'] and c['fit']==primary['references']['density_fit']
    immutable(REG,dict(status='registered',source=bind(__file__),numerical_sources=parent.sources(),
        primary_contract=bind(fresh_primary.REG),source_inputs_registration=bind(fresh_source_lookup.REG),
        source_inputs_path=str(fresh_source_lookup.OUT),groups=old['groups'],
        native=dict(development_routes=c['source_routes'],fine=c['native_index'],coarse=c['native_coarse_index'],fit=c['native_fit']),
        density=dict(development_routes=bind(ROOT/'routing/composition/support4m-ref4m/routes.json'),
            index=bind(ROOT/'routing/composition/support4m-ref4m/index.json'),fit=c['fit']),
        qualification=bind(parent.QUAL),
        price_rule='crossfit195 uses one minimal price fitted on all development queries at1.95 requests/bulk12. worst195 uses the maximum minimal price fitted separately on each of the four existing development family folds. If any floor is infeasible, price=None admits only free positive-utility upgrades.',
        execution='Use frozen source-only pipeline and frozen development price per query. No recalibration, batch-dependent selection, global evaluation truth or reserve access.',
        reporting='Keep fresh mean-budget drift and every infeasible development floor visible. Passing development calibration does not imply passing the fresh mean2.0 cost guard.',registered_utc=now()))
    enqueue(spec('fresh-routing-development-prices-v1',MODULE+'.fresh_routing',['calibrate'],threads=1,memory=2,
        seconds=300,disk=.01,outputs=[PRICES]),dependencies=[{**bind(REG),'status':'registered'}])
    for name in ['native','density']:
        folder=ROOT/'routing/fresh-primary'/name
        enqueue(spec('fresh-routing-'+name+'-v1',MODULE+'.fresh_routing',['route',name],threads=2,memory=8,
            seconds=5400,disk=.3,outputs=[folder/'routes.json']),dependencies=[{**bind(REG),'status':'registered'},
                dict(path=str(PRICES),status='complete'),dict(path=str(fresh_source_lookup.OUT),status='complete')])
    print('Fresh routing prices and independent requests registered',flush=True)


def validate():
    reg=read(REG);assert reg['source']==bind(__file__) and reg['numerical_sources']==parent.sources()
    checked(reg['primary_contract']);checked(reg['source_inputs_registration'])
    assert read(checked(reg['qualification']))['status']=='passed'
    return reg


def calibrate():
    reg=validate();groups=load(reg['groups']);folds=core.calibration.folds(groups);records={}
    for name in ['native','density']:
        d=read(checked(reg[name]['development_routes']));assert not d['evaluation_truth_opened']
        a,b=[{k:load(d['arms'][a][k]) for k in ['selected_score_mass','request_count']} for a in PARENTS]
        bulk=load(d['arms']['bulk12_replay']['request_count'])
        inputs=[a['selected_score_mass'],b['selected_score_mass'],a['request_count'],b['request_count'],bulk]
        cross=core.calibration.calibrate(*inputs,1.95)
        scenarios=[dict(core.calibration.calibrate(*[v[folds==f] for v in inputs],1.95),fold=f,
            queries=int((folds==f).sum())) for f in range(4)]
        feasible=all(v['feasible'] for v in scenarios)
        price=max(v['price'] for v in scenarios) if feasible else None
        chosen=core.calibration.at_price(inputs[1]-inputs[0],inputs[3]-inputs[2],price)
        ratio=float(np.where(chosen,inputs[3],inputs[2]).sum()/bulk.sum())
        records[name]=dict(crossfit195=cross,worst195=dict(price=price,feasible=feasible,
            scenarios=scenarios,all_development_request_ratio=ratio))
    immutable(PRICES,dict(status='complete',registration=bind(REG),prices=records,
        calibration_role='dev_queries',query_count=len(groups),fresh_inputs_opened=False,
        evaluation_truth_opened=False,reserve_opened=False,completed_utc=now()))
    print('Development prices frozen', {k:{a:v['price'] for a,v in r.items()} for k,r in records.items()},flush=True)


def index(reg,name):
    c=reg[name]
    if name=='native':
        _,fine=parent.old_index(c['fine']);_,coarse=parent.old_index(c['coarse'])
        return fine,coarse,dict(fine=c['fine'],coarse=c['coarse'])
    d=read(checked(c['index']));assert d['status']=='complete' and d['fit']==c['fit']
    def restore(which):
        r=d['records'][which];a={k:load(v) for k,v in r['arrays'].items()}
        return dict(a,nodes=r['nodes'],tree=core.bulk.tree_state(r['nodes'],a['populations']))
    return restore('fine'),restore('coarse'),dict(index=c['index'])


def route(name):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);start=time.monotonic();reg=validate();prices=read(PRICES)
    assert prices['status']=='complete' and prices['registration']==bind(REG)
    inputs=read(fresh_source_lookup.OUT)
    assert inputs['status']=='complete' and inputs['registration']==reg['source_inputs_registration']
    assert inputs['primary_contract']==reg['primary_contract']
    x={k:load(b) for k,b in inputs['arrays'].items() if k in ['training_anchors','query_owner','weights','weight_diagnostics']}
    train_owner=load(inputs['training_owner']);fine,coarse,idx=index(reg,name);prepared=core.prepare(fine,coarse)
    preparation=time.monotonic()-start;nq=len(x['query_owner']);nf=len(fine['populations'])
    assert nq==4096
    values={a:dict(loaded_leaves=np.zeros((nq,nf),bool),request_count=np.empty(nq,np.int64),
        loaded_references=np.empty(nq,np.int64),selected_score_mass=np.empty(nq)) for a in ['bulk12_replay',*PARENTS]}
    wall=np.empty(nq);cpu=np.empty(nq);witness={}
    for row in range(nq):
        tick=time.monotonic();ct=time.process_time()
        result,_=core.one(fine,coarse,prepared,x['training_anchors'][row],train_owner,int(x['query_owner'][row]),
            x['weights'][row],x['weight_diagnostics'][row])
        wall[row]=time.monotonic()-tick;cpu[row]=time.process_time()-ct
        for arm,v in values.items():
            v['loaded_leaves'][row,result[arm]['loaded_leaves']]=True
            for field in ['request_count','loaded_references','selected_score_mass']:v[field][row]=result[arm][field]
        if row in [0,2048,4095]:witness[row]=result
    for row in [4095,2048,0]:
        result,_=core.one(fine,coarse,prepared,x['training_anchors'][row],train_owner,int(x['query_owner'][row]),
            x['weights'][row],x['weight_diagnostics'][row])
        for arm in witness[row]:
            for field in result[arm]:np.testing.assert_array_equal(result[arm][field],witness[row][arm][field])
    a,b=[values[k] for k in PARENTS];bulk=values['bulk12_replay'];choices={}
    for arm in ARMS:
        price=prices['prices'][name][arm]['price']
        choice=core.calibration.at_price(b['selected_score_mass']-a['selected_score_mass'],
            b['request_count']-a['request_count'],price);choices[arm]=choice
        values[arm]={k:np.where(choice[:,None],b[k],a[k]) if a[k].ndim==2 else np.where(choice,b[k],a[k]) for k in a}
        for row in [4095,2048,0]:
            assert bool(core.calibration.at_price(b['selected_score_mass'][row:row+1]-a['selected_score_mass'][row:row+1],
                b['request_count'][row:row+1]-a['request_count'][row:row+1],price)[0])==choice[row]
    for arm,v in values.items():
        assert (v['loaded_references']<=bulk['loaded_references']).all() and v['request_count'].max()<=8
        for row in range(nq):
            selected=np.flatnonzero(v['loaded_leaves'][row]);cover=core.bulk.exact_cover(fine['tree'],selected)
            assert len(cover)==v['request_count'][row] and fine['populations'][selected].sum()==v['loaded_references'][row]
    folder=ROOT/'routing/fresh-primary'/name
    immutable(folder/'routes.json',dict(status='complete',registration=bind(REG),primary_contract=reg['primary_contract'],
        name=name,fit=reg[name]['fit'],source_inputs=bind(fresh_source_lookup.OUT),index=idx,
        reference_cell=reg[name]['fine'] if name=='native' else reg[name]['index'],
        frozen_prices=bind(PRICES),arms={a:parent.save_arrays(folder/a,v) for a,v in values.items()},
        choices=parent.save_arrays(folder/'choices',choices),
        timing=parent.save_arrays(folder/'timing',dict(wall_seconds=wall,cpu_seconds=cpu)),
        index_load_and_preparation_seconds=preparation,method_cpu_seconds=float(cpu.sum()),method_wall_seconds=float(wall.sum()),
        all_payload_caps_and_max8_requests_passed=True,independent_request_witnesses=[4095,2048,0],
        mean_request_ratios={a:float(v['request_count'].sum()/bulk['request_count'].sum()) for a,v in values.items() if a in ARMS},
        evaluation_truth_opened=False,reserve_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Fresh routes frozen',name,flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
