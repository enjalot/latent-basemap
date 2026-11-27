"""Unchanged R30 allocations on the existing nested projection-reference ladder."""
from .common import *
from . import query_racing as parent
from . import query_racing_shards as shards
from . import query_multistart_reference_ladder as ladder
from . import reference_scaling as scaling
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from types import SimpleNamespace
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/query-racing-nested-reference-intent-v1.json'
QUAL=ROOT/'reports/query-racing-reference-ladder-qualification-v1.json'
MASTER=ROOT/'registrations/query-racing-reference-ladder-v1.json'
BASE=ROOT/'reports/query-racing-reference-ladder'
FORECAST=BASE/'prospective8m-forecast.json'
DECISION=BASE/'8m-stage-decision.json'
CHECK=BASE/'prospective8m-check.json'
COUNTS=[1000000,2000000,4000000,8000000]
INITIAL=COUNTS[:3]
METHODS=parent.METHODS


def case(count):
    n=int(count);assert n in COUNTS;c=ladder.case(n);key=f'reference{n//1000000}m'
    return dict(support=2,count=n,key=key,name=c['name'],panel=c['panel'],fit=c['fit'],
        registration=ROOT/'registrations/query-racing-reference-ladder'/(key+'.json'),
        folder=BASE/key,gate=BASE/key/'gate.json',prefix='r30-nested-'+key)


def scientific_case(support,count):
    assert int(support)==2;c=case(count);r=read(c['registration'])
    assert r['intent']==bind(INTENT) and r['parent_fit']==bind(c['fit'])
    assert r['query_methods']==list(METHODS.values()) and r['gates']==parent.GATES
    return c,r


def validate():
    parent.validate();ladder.validate();q=read(QUAL)
    assert q['status']=='passed' and q['producer']==bind(__file__) and q['intent']==bind(INTENT)
    assert q['source']==bind(q['source']['path'])
    for b in q['bound_sources']:assert bind(b['path'])==b
    if MASTER.exists():
        r=read(MASTER);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL) and r['intent']==bind(INTENT)


def validate_case(support,count):
    validate();c,r=scientific_case(support,count)
    assert read(MASTER)['case_registrations'][c['key']]==bind(c['registration'])
    if c['count']==8000000:assert read(FORECAST)['extension_admitted']
    return c,r


def source_inputs(count,rows):
    proxy=SimpleNamespace(**parent.__dict__);proxy.validate_case=scientific_case
    f=injected(shards.source_inputs,original=proxy);assert f.__code__ is shards.source_inputs.__code__
    return f(2,int(count),rows)


def part_path(count,index):return case(count)['folder']/f'part-{int(index):02d}.json'
def placement(count,method):return ladder.placement(int(count),method)
def score_path(count,method):return ladder.score_path(int(count),method)
def tile_path(count,method):return ladder.tile_path(int(count),method)


def shard(count,index):
    count,index=int(count),int(index);assert 0<=index<8;c,_=validate_case(2,count);start=time.monotonic()
    rows=np.arange(index*512,(index+1)*512,dtype=np.int64);x=source_inputs(count,rows)
    assert x['inputs']==read(MASTER)['source_inputs'][c['key']]
    fields=shards.fill(shards.run_tasks(x['tasks']),rows)
    for a in METHODS:assert (fields[a]['proxy']>=x['before']).all()
    for a in ['uniform6','halving8to4']:assert (fields['uniform8']['proxy']>=fields[a]['proxy']).all()
    witnesses=[]
    for args,i in x['witnesses'][::-1]:
        row=int(args[0][i]);single=(np.array([row]),args[1],*[v[i:i+1] for v in args[2:]])
        replay=shards.fill(parent.task(single),[row]);slot=row-index*512
        for a in METHODS:
            for key in fields[a]:
                if key not in ['wall_seconds','cpu_seconds']:np.testing.assert_array_equal(fields[a][key][slot],replay[a][key][0])
        witnesses.append(row)
    path=part_path(count,index);path.parent.mkdir(parents=True,exist_ok=True);ap=path.with_suffix('.npz');assert not ap.exists()
    np.savez(ap,rows=rows,before=x['before'],**{a+'__'+k:v for a,f in fields.items() for k,v in f.items()})
    immutable(path,dict(status='complete',admission=bind(MASTER),qualification=bind(QUAL),case=c['key'],shard=index,
        inputs=x['inputs'],arrays=bind(ap),independent_request_witnesses=witnesses,all_exact_source_before_after_checks=True,
        original_worker=bind(parent.__file__),core=bind(parent.core.__file__),source=bind(__file__),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Nested R30 shard',count,index,flush=True)


def assemble(count):
    count=int(count);c,r=validate_case(2,count);start=time.monotonic();x=source_inputs(count,np.arange(4096,dtype=np.int64))
    assert x['inputs']==read(MASTER)['source_inputs'][c['key']]
    parts=[];receipts=[];witnesses=[]
    for i in range(8):
        path=part_path(count,i);v=read(path)
        assert v['admission']==bind(MASTER) and v['qualification']==bind(QUAL) and v['case']==c['key'] and v['shard']==i
        part=shards.load_part(v);np.testing.assert_array_equal(part['rows'],np.arange(i*512,(i+1)*512,dtype=np.int64))
        parts.append(part);receipts.append(bind(path));witnesses+=v['independent_request_witnesses']
    assert sorted(witnesses)==[0,2048,4095]
    before,fields=shards.merge(parts,x['inputs']);np.testing.assert_array_equal(before,x['before'])
    publish=shards.publisher(ROOT,dict(execution_adapter=bind(__file__),nested_reference_registration=bind(MASTER),
        nested_reference_qualification=bind(QUAL),independent_shard_receipts=receipts,original_publication_statements_unchanged=True,
        source_support_rows=2000000,reference_role='proj_8m',root_hierarchy_recipe='256 coarse owners subdivided to512',
        timing_scope_adapter='All per-query timers cover the unchanged R30 worker across eight512-row shards. The inherited elapsed_seconds measures this assembly only; scheduler receipts retain all preparation, placement and evaluation work.'))
    publish(**{k:x[k] for k in ['c','reg','fp','fit','p','bp','prep_path','initial','a','name']},before=before,fields=fields,start=start)


def score(count,arm):
    count=int(count);c,_=validate_case(2,count);assert arm in METHODS;method=METHODS[arm]
    p=read(placement(count,method));assert p['nested_reference_registration']==bind(MASTER)
    assert p['nested_reference_qualification']==bind(QUAL) and p['core']==bind(parent.core.__file__)
    def publish(path,value):
        identity=dict(value['identity'],source_support_rows=2000000,fitted_reference_count=count,dimension=2,
            root_hierarchy_recipe='256 coarse owners subdivided to512',training_rows_field_semantics='Fitted references; fixed source support is2M.')
        write(path,dict(value,identity=identity,source_support_rows=2000000,nested_query_racing=bind(MASTER),
            numerical_scorer_unchanged=True,score_adapter=bind(__file__)))
    f=injected(parent.scorer.run,write=publish);assert f.__code__ is parent.scorer.run.__code__
    f(c['registration'],c['name'],method)


def readout(count):
    f=injected(parent.readout,validate_case=validate_case,MASTER=MASTER,__file__=__file__)
    assert f.__code__ is parent.readout.__code__;f(2,int(count))


def comparison_job(c,label,control,candidates):
    path=ROOT/'registrations/query-racing-reference-ladder'/(c['key']+'-'+label+'.json');out=c['folder']/(label+'.json')
    immutable(path,dict(control=str(control),candidates={k:str(v) for k,v in candidates.items()},output=str(out),master=bind(MASTER)))
    job(c['prefix']+'-'+label,[PYTHON,'-m',MODULE+'.reference_comparison',path],seconds=300,threads=2,memory=6,disk=.02,
        outputs=[out],dependencies=[path,control,*candidates.values()],priority=35)
    return out


def stage_count(count):
    count=int(count);validate();c,_=scientific_case(2,count)
    condition=[]
    if count==8000000:
        assert read(FORECAST)['extension_admitted'];condition=[FORECAST]
    assert all(not placement(count,m).exists() and not score_path(count,m).exists() for m in METHODS.values())
    outputs=[]
    for i in range(8):
        out=part_path(count,i);outputs.append(out)
        job(c['prefix']+f'-shard-{i:02d}',[PYTHON,'-m',MODULE+'.query_racing_reference_ladder','shard',count,i],
            seconds=600,threads=4,memory=8,disk=.006,outputs=[out],
            dependencies=[MASTER,QUAL,c['registration'],placement(count,parent.INITIAL),*condition],priority=38)
    methods=list(METHODS.values())
    job(c['prefix']+'-assemble',[PYTHON,'-m',MODULE+'.query_racing_reference_ladder','assemble',count],
        seconds=300,threads=2,memory=8,disk=.04,outputs=[c['folder']/'placements.json',*[placement(count,m) for m in methods]],
        dependencies=[MASTER,QUAL,*outputs,*condition],priority=38)
    tiles=[tile_path(count,parent.BASELINE)]
    for arm,method in METHODS.items():
        sp=score_path(count,method);tp=tile_path(count,method);ep=ROOT/'reports/source-excess'/c['name']/(method+'.json')
        job(c['prefix']+'-'+arm+'-score',[PYTHON,'-m',MODULE+'.query_racing_reference_ladder','score',count,arm],
            gpu=True,seconds=300,threads=4,memory=16 if count>=4000000 else 8,disk=.03,outputs=[sp],
            dependencies=[MASTER,QUAL,placement(count,method),*condition],priority=27)
        job(c['prefix']+'-'+arm+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',sp],
            seconds=600,threads=4,memory=20 if count==8000000 else 12 if count==4000000 else 8,disk=.03,outputs=[tp],dependencies=[sp],priority=35)
        job(c['prefix']+'-'+arm+'-excess',[PYTHON,'-m',MODULE+'.source_excess',sp,ep],
            seconds=300,threads=2,memory=4,disk=.01,outputs=[ep],dependencies=[sp],priority=35)
        tiles.append(tp)
    comparison=comparison_job(c,'vs-four-start',score_path(count,parent.BASELINE),{a:score_path(count,m) for a,m in METHODS.items()})
    comparison_job(c,'vs-uniform6',score_path(count,METHODS['uniform6']),{a:score_path(count,METHODS[a]) for a in ['halving8to4','uniform8']})
    comparison_job(c,'uniform8-vs-race',score_path(count,METHODS['halving8to4']),{'uniform8':score_path(count,METHODS['uniform8'])})
    job(c['prefix']+'-readout',[PYTHON,'-m',MODULE+'.query_racing_reference_ladder','readout',count],
        seconds=300,threads=2,memory=4,disk=.02,outputs=[c['gate']],dependencies=[MASTER,QUAL,comparison,*tiles],priority=35)


def forecast():
    validate();assert all(not placement(8000000,m).exists() and not score_path(8000000,m).exists() for m in METHODS.values())
    gp=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'];groups=scaling.array(gp)
    records=[];common=None
    for arm,method in METHODS.items():
        values=[];sources=[]
        for n in INITIAL:
            p=score_path(n,method);r,a=scaling.load(p)
            assert r['reference_count']==n and r['identity']['fit']==bind(case(n)['fit']) and r['nested_query_racing']==bind(MASTER)
            if common is None:common=r['identity']['query_ids_sha256']
            assert r['identity']['query_ids_sha256']==common;values.append(a['recall']);sources.append(bind(p))
        values=np.stack(values);means=values.mean(1);models=scaling.models(means);draws=scaling.draws(values,groups);boot=scaling.models(draws)
        records.append(dict(arm=arm,method=method,counts=INITIAL,sources=sources,means=means.tolist(),
            models={k:v.tolist() for k,v in models.items()},bootstrap_ci95={k:np.quantile(v,[.025,.975],axis=0).tolist() for k,v in boot.items()},
            no_change_prediction=means[-1].tolist(),no_change_ci95=np.quantile(draws[:,-1],[.025,.975],axis=0).tolist()))
    gates=[read(case(n)['gate']) for n in INITIAL]
    passed=[next(v for v in g['records'] if v['arm']=='halving8to4')['gate_passed'] for g in gates]
    immutable(FORECAST,dict(status='complete',registration=bind(MASTER),intent=bind(INTENT),records=records,
        budget_labels=a['budget_labels'].tolist(),query_ids_sha256=common,groups=gp,source_support_rows=2000000,
        forecast_reference_count=8000000,extension_admitted=all(passed),primary_lower_scale_gates=passed,
        initial_gates=[bind(case(n)['gate']) for n in INITIAL],new8m_placement_or_score_exists_before_forecast=False,
        source=bind(__file__),completed_utc=now(),
        interpretation='New8M query-placement outcomes are prospective on previously fitted reference maps and public query identities. Four-start8M/base-map results were already public. These are descriptive three-scale models; no sealed-query, unseen-map, optimizer-seed or universal-law claim.'))
    print('Nested R30 eight-million forecasts frozen; primary lower-scale gates',passed,flush=True)


def advance():
    validate();f=read(FORECAST);assert f['registration']==bind(MASTER)
    if f['extension_admitted']:
        stage_count(8000000)
        job('r30-nested-8m-forecast-check',[PYTHON,'-m',MODULE+'.query_racing_reference_ladder','check'],
            seconds=300,threads=2,memory=6,disk=.03,outputs=[CHECK],
            dependencies=[FORECAST,case(8000000)['gate'],*[score_path(8000000,m) for m in METHODS.values()]],priority=35)
    immutable(DECISION,dict(status='complete',registration=bind(MASTER),forecast=bind(FORECAST),
        extension_admitted=f['extension_admitted'],roster=list(METHODS) if f['extension_admitted'] else [],no_parameter_change=True,completed_utc=now()))


def check():
    validate();f=read(FORECAST);assert f['extension_admitted'];groups=scaling.array(f['groups']);records=[]
    for record in f['records']:
        method=record['method'];p=score_path(8000000,method);r,a=scaling.load(p)
        assert r['completed_utc']>f['completed_utc'] and r['identity']['query_ids_sha256']==f['query_ids_sha256']
        values=np.stack([*[scaling.load(score_path(n,method))[1]['recall'] for n in INITIAL],a['recall']])
        means=values.mean(1);draws=scaling.draws(values,groups);boot=scaling.models(draws[:,:3]);errors={}
        for kind in ['linear','power','no_change']:
            prediction=np.asarray(record['no_change_prediction'] if kind=='no_change' else record['models'][kind+'_prediction_bounded'])
            prediction_draws=draws[:,2] if kind=='no_change' else boot[kind+'_prediction_bounded']
            errors[kind]=dict(prediction=prediction.tolist(),observed_minus_predicted=(means[3]-prediction).tolist(),
                ci95=np.quantile(draws[:,3]-prediction_draws,[.025,.975],axis=0).tolist())
        records.append(dict(arm=record['arm'],method=method,observed_score=bind(p),observed_means=means[3].tolist(),errors=errors,
            four_to_eight_change=(means[3]-means[2]).tolist(),four_to_eight_ci95=np.quantile(draws[:,3]-draws[:,2],[.025,.975],axis=0).tolist()))
    immutable(CHECK,dict(status='complete',registration=bind(MASTER),forecast=bind(FORECAST),records=records,
        source=bind(__file__),completed_utc=now()))


def stage():
    validate();q=read(QUAL)
    immutable(MASTER,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),intent=bind(INTENT),
        parent_search=bind(parent.MASTER),parent_ladder=bind(ladder.REG),source_inputs=q['source_inputs'],
        case_registrations={case(n)['key']:bind(case(n)['registration']) for n in COUNTS},registered_utc=now()))
    for n in INITIAL:stage_count(n)
    job('r30-nested-freeze-8m-forecast',[PYTHON,'-m',MODULE+'.query_racing_reference_ladder','forecast'],
        seconds=300,threads=2,memory=6,disk=.03,outputs=[FORECAST],
        dependencies=[MASTER,QUAL,*[case(n)['gate'] for n in INITIAL],*[score_path(n,m) for n in INITIAL for m in METHODS.values()]],priority=36)
    job('r30-nested-8m-admission',[PYTHON,'-m',MODULE+'.query_racing_reference_ladder','advance'],
        seconds=300,threads=1,memory=2,disk=.02,outputs=[DECISION],dependencies=[MASTER,QUAL,FORECAST],priority=36)
    print('Nested R30 lower counts admitted; new8M outcomes remain behind their prospective forecast and primary gates.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
