"""Short independent R30 batches with unchanged workers and publication code."""
from .common import *
from . import query_racing as original
from .stage_benchmarks import job
import ast
import inspect
import multiprocessing as mp
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/query-racing-shards-intent-v1.json'
QUAL=ROOT/'reports/query-racing-shards-qualification-v1.json'
REG=ROOT/'registrations/query-racing-shards-admission-v1.json'
BASE=ROOT/'reports/query-racing-shards'
ROWS=512
CASES=original.CASES[1:]


def validate():
    original.validate();q=read(QUAL)
    assert q['status']=='passed' and q['producer']==bind(Path(__file__)) and q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    if REG.exists():
        r=read(REG);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)


def empty_fields(n):
    return {a:dict(coordinates=np.empty((n,2)),proxy=np.empty(n),sweeps=np.empty(n,np.int32),
        proposals=np.empty((n,8,2),np.int64),seeds=np.full((n,8),-1,np.int32),
        survivors=np.full((n,8),-1,np.int32),first_scores=np.full((n,8),np.nan),
        winning_start=np.empty(n,np.int32),wall_seconds=np.empty(n),cpu_seconds=np.empty(n)) for a in original.ARMS}


def fill(records,rows):
    rows=np.asarray(rows,np.int64);lookup={int(v):i for i,v in enumerate(rows)};assert len(lookup)==len(rows)
    seen=np.zeros(len(rows),bool);fields=empty_fields(len(rows))
    for row,values in records:
        slot=lookup[int(row)];assert not seen[slot] and set(values)==set(original.ARMS);seen[slot]=True
        for arm,value in values.items():
            out=fields[arm];k=len(value['seed_indices']);out['coordinates'][slot]=value['coordinates']
            out['proxy'][slot]=value['proxy'];out['sweeps'][slot]=value['sweeps'];out['proposals'][slot]=0
            out['proposals'][slot,:k]=value['proposals'];out['seeds'][slot,:k]=value['seed_indices']
            out['survivors'][slot,:len(value['survivors'])]=value['survivors']
            out['first_scores'][slot,:k]=value['first_scores'];out['winning_start'][slot]=value['winner']
            for key in ['wall_seconds','cpu_seconds']:out[key][slot]=value[key]
    assert seen.all();return fields


def source_inputs(support,count,rows):
    rows=np.asarray(rows,np.int64);assert len(rows)>0 and len(np.unique(rows))==len(rows)
    assert ((rows>=0)&(rows<4096)).all()
    c,reg=original.validate_case(support,count);n=c['count'];name=c['name']
    _,_,fp,fit,p,world,anchors=original.context(name)
    assert bind(fp)==reg['parent_fit'] and fit['reference_count']==n
    prep_path=ROOT/'data/reference-only-queries'/name/'complete.json';prep=read(prep_path)
    assert prep['fit']==bind(fp);a={k:original.array(prep['arrays'][k]) for k in ['scale','lower','upper']}
    bp=original.existing.placement(c,original.INITIAL);baseline=read(bp)
    assert baseline['fit']==bind(fp) and baseline['bitwise_independent_requests'];initial=original.array(baseline['coordinates'])
    owner=original.array(p['owner']);qo=owner[n:];owner=owner[:n]
    assert len(qo)==4096 and (owner[anchors]==qo[:,None]).all()
    order=np.argsort(owner,kind='stable');sizes=np.bincount(owner);begin=np.r_[0,np.cumsum(sizes)[:-1]]
    tasks=[];witnesses=[];before=np.empty(len(rows));lookup={int(v):i for i,v in enumerate(rows)}
    for cell in np.unique(qo[rows]):
        refs=order[begin[cell]:begin[cell]+sizes[cell]];points=np.asarray(world[refs]);queries=rows[qo[rows]==cell]
        for first in range(0,len(queries),16):
            selected=queries[first:first+16];positive=np.asarray(world[anchors[selected]])
            args=(selected,points,positive,initial[selected],a['scale'][selected],a['lower'][selected],a['upper'][selected]);tasks.append(args)
            for index,row in enumerate(selected):
                before[lookup[int(row)]]=original.full_scores(points,initial[row:row+1],positive[index])[0]
                if row in [0,2048,4095]:witnesses.append((args,index))
    return dict(c=c,reg=reg,fp=fp,fit=fit,p=p,bp=bp,prep_path=prep_path,initial=initial,a=a,name=name,
        tasks=tasks,witnesses=witnesses,before=before,rows=rows,
        inputs=[bind(c['registration']),bind(fp),bind(prep_path),bind(bp),fit['coordinates'],fit['query_source15'],p['owner']])


def run_tasks(tasks):
    records=[]
    with mp.get_context('spawn').Pool(4,initializer=original.single_thread) as pool:
        for output in pool.imap_unordered(original.task,tasks,chunksize=1):records.extend(output)
    return records


def part_path(c,index):return BASE/c['key']/f'part-{int(index):02d}.json'


def shard(support,count,index):
    validate();index=int(index);assert 0<=index<8
    start=time.monotonic();rows=np.arange(index*ROWS,(index+1)*ROWS,dtype=np.int64)
    x=source_inputs(support,count,rows);c=x['c'];assert (c['support'],c['count']) in CASES
    r=read(REG);record=next(v for v in r['cases'] if v['key']==c['key'])
    assert x['inputs']==record['inputs'];fields=fill(run_tasks(x['tasks']),rows)
    for a in original.ARMS:assert (fields[a]['proxy']>=x['before']).all()
    for a in ['uniform6','halving8to4']:assert (fields['uniform8']['proxy']>=fields[a]['proxy']).all()
    checked=[]
    for args,i in reversed(x['witnesses']):
        row=int(args[0][i]);single=(np.array([row]),args[1],*[v[i:i+1] for v in args[2:]])
        replay=fill(original.task(single),[row]);slot=row-index*ROWS
        for a in original.ARMS:
            for k in fields[a]:
                if k not in ['wall_seconds','cpu_seconds']:np.testing.assert_array_equal(fields[a][k][slot],replay[a][k][0])
        checked.append(row)
    path=part_path(c,index);path.parent.mkdir(parents=True,exist_ok=True);ap=path.with_suffix('.npz');assert not ap.exists()
    np.savez(ap,rows=rows,before=x['before'],**{a+'__'+k:v for a,f in fields.items() for k,v in f.items()})
    immutable(path,dict(status='complete',admission=bind(REG),qualification=bind(QUAL),case=c['key'],
        shard=index,start=int(rows[0]),stop=int(rows[-1])+1,inputs=x['inputs'],arrays=bind(ap),
        independent_request_witnesses=checked,all_exact_source_before_after_checks=True,
        original_worker=bind(original.__file__),core=bind(original.core.__file__),source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R30 independent shard complete',c['key'],index,flush=True)


def load_part(receipt):
    assert receipt['status']=='complete' and receipt['all_exact_source_before_after_checks']
    b=receipt['arrays'];assert bind(b['path'])==b
    with np.load(b['path']) as a:
        fields={arm:{key:a[arm+'__'+key].copy() for key in empty_fields(0)[arm]} for arm in original.ARMS}
        return dict(rows=a['rows'].copy(),before=a['before'].copy(),fields=fields,inputs=receipt['inputs'])


def merge(parts,inputs,total=4096):
    before=np.empty(total);fields=empty_fields(total);seen=np.zeros(total,bool)
    for part in parts:
        assert part['inputs']==inputs;rows=part['rows']
        assert rows.dtype==np.int64 and rows.ndim==1 and len(rows)>0 and len(np.unique(rows))==len(rows)
        assert ((rows>=0)&(rows<total)).all() and not seen[rows].any();seen[rows]=True
        assert part['before'].shape==(len(rows),) and part['before'].dtype==before.dtype
        before[rows]=part['before'];assert set(part['fields'])==set(fields)
        for arm in fields:
            assert set(part['fields'][arm])==set(fields[arm])
            for key,value in part['fields'][arm].items():
                target=fields[arm][key];assert value.shape==(len(rows),*target.shape[1:]) and value.dtype==target.dtype
                target[rows]=value
    assert seen.all() and np.isfinite(before).all()
    for a in original.ARMS:
        assert np.isfinite(fields[a]['coordinates']).all() and np.isfinite(fields[a]['proxy']).all()
        assert (fields[a]['proxy']>=before).all()
    for a in ['uniform6','halving8to4']:assert (fields['uniform8']['proxy']>=fields[a]['proxy']).all()
    return before,fields


def publisher(root,metadata):
    """Extract the unchanged final publication statements from original.place."""
    body=ast.parse(inspect.getsource(original.place)).body[0].body
    needle=ast.dump(ast.parse("assert bind(fit['coordinates']['path'])==fit['coordinates'] and bind(fit['query_source15']['path'])==fit['query_source15']").body[0])
    starts=[i for i,v in enumerate(body) if ast.dump(v)==needle];assert len(starts)==1
    tail=body[starts[0]:]
    stub=ast.parse('def publish(c,reg,fp,fit,p,bp,prep_path,initial,a,before,fields,start,name):\n    pass\n')
    stub.body[0].body=tail;ast.fix_missing_locations(stub)
    assert [ast.dump(v) for v in stub.body[0].body]==[ast.dump(v) for v in body[starts[0]:]]
    def record(path,value):immutable(path,dict(value,**metadata))
    env=dict(original.__dict__,ROOT=root,immutable=record);exec(compile(stub,original.__file__,'exec'),env)
    return env['publish']


def assemble(support,count):
    validate();start=time.monotonic();x=source_inputs(support,count,np.arange(4096,dtype=np.int64));c=x['c']
    record=next(v for v in read(REG)['cases'] if v['key']==c['key']);assert record['inputs']==x['inputs']
    parts=[];receipts=[];witnesses=[]
    for i in range(8):
        p=part_path(c,i);r=read(p)
        assert r['admission']==bind(REG) and r['qualification']==bind(QUAL) and r['case']==c['key'] and r['shard']==i
        part=load_part(r);np.testing.assert_array_equal(part['rows'],np.arange(i*ROWS,(i+1)*ROWS,dtype=np.int64))
        parts.append(part);receipts.append(bind(p));witnesses+=r['independent_request_witnesses']
    assert sorted(witnesses)==[0,2048,4095]
    before,fields=merge(parts,x['inputs']);np.testing.assert_array_equal(before,x['before'])
    f=publisher(ROOT,dict(execution_adapter=bind(Path(__file__)),shard_admission=bind(REG),shard_qualification=bind(QUAL),
        independent_shard_receipts=receipts,original_publication_statements_unchanged=True,
        timing_scope_adapter='Per-query timers cover unchanged workers across eight bounded shards. Original elapsed_seconds now measures assembly only; shard and scheduler receipts retain all actual charged work.'))
    f(**{k:x[k] for k in ['c','reg','fp','fit','p','bp','prep_path','initial','a','name']},before=before,fields=fields,start=start)


def stage():
    validate();q=read(QUAL);cases=[]
    for support,count in CASES:
        c=original.case(support,count);identifier='r30-'+c['key']+'-place';item=read(ROOT/'queue'/(identifier+'.json'))
        assert bind(item['job']['path'])==item['job'];spec=read(item['job']['path'])
        assert spec['seconds']==1200 and not spec['gpu'] and not spec['is_fit']
        assert not (ROOT/'jobs'/identifier/'state.json').exists() and not (ROOT/'jobs'/identifier/'receipt.json').exists()
        assert not (ROOT/'queue-cancelled'/(identifier+'.json')).exists()
        assert all(not Path(p).exists() for p in spec['expected_outputs'])
        inputs=next(v['inputs'] for v in q['transfer_inputs'] if v['key']==c['key'])
        cases.append(dict(key=c['key'],support=support,count=count,inputs=inputs,original_queue=bind(ROOT/'queue'/(identifier+'.json')),
            original_spec=item['job'],dependencies=item['dependencies'],priority=item['priority']))
    immutable(REG,dict(status='admitted',source=bind(Path(__file__)),qualification=bind(QUAL),intent=bind(INTENT),cases=cases,
        shard_rows=ROWS,shards_per_case=8,unchanged_original_case_registrations=True,registered_utc=now()))
    for record in cases:
        c=original.case(record['support'],record['count']);old=read(record['original_spec']['path']);prefix='r30-'+c['key']
        immutable(ROOT/'queue-cancelled'/(old['id']+'.json'),dict(admission=bind(REG),
            successor=prefix+'-assemble-shards-v1',reason='Execute identical independent queries in eight bounded batches; preserve original publication and scoring.',cancelled_utc=now()))
        outputs=[]
        for i in range(8):
            out=part_path(c,i);outputs.append(out)
            job(prefix+f'-shard-{i:02d}-v1',[PYTHON,'-m',MODULE+'.query_racing_shards','shard',c['support'],c['count'],i],
                seconds=600,threads=4,memory=old['memory_gib'],disk=.006,outputs=[out],
                dependencies=[*record['dependencies'],REG,QUAL],priority=record['priority'],env=old['env'])
        job(prefix+'-assemble-shards-v1',[PYTHON,'-m',MODULE+'.query_racing_shards','assemble',c['support'],c['count']],
            seconds=300,threads=2,memory=old['memory_gib'],disk=old['disk_gib'],outputs=old['expected_outputs'],
            dependencies=[*outputs,REG,QUAL],priority=record['priority'],env=old['env'])
    print('R30 transfer placements admitted as24independent512-query shards and3unchanged-publication assemblies.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
