"""Bounded cached insertion in resumable shards, followed by CPU layout assembly."""
from .common import *
from .sources import Source
from .project import coordinates,parent_path
from .tiles import grid_from_training
from .geometry import Geometry
from .insertion import CachedInsertion
import numpy as np
import sys
import time


def model_key(dataset,n,variant,seed=42,dimension=2):
    return f'{dataset}-{n}-N{dimension}-r2_{variant}-s{seed}'


def context(dataset,n,variant,seed,dimension):
    pp=parent_path(dataset,n,dimension);parent=read(pp)
    base=np.asarray(coordinates(parent,'train_2m'));grid=grid_from_training(base)
    out=ROOT/'fits'/model_key(dataset,n,variant,seed,dimension)
    if variant=='parentinsertion':
        training=None;tc=base;level=3;geometry=Geometry(grid,3)
    else:
        training=read(out/'training.json');assert training['status']=='complete'
        t=training['coordinates'];assert bind(t['path'])==t;tc=np.load(t['path'],mmap_mode='r')
        g=read(training['geometry']['path']);grid=g['grid'];level=g['level'];geometry=Geometry(grid,level,g['tree'])
    return pp,parent,base,tc,grid,level,geometry,training,out


def selected_steps():
    r=read(ROOT/'reports/insertion-dose-readout-v1.json');assert r['status']=='complete'
    return int(r['selected_steps'])


def shard(dataset,n,variant,role,first,count,seed=42,dimension=2):
    from experiments.tile_zoom_20261022.teacher import setup
    setup();start=time.monotonic();n=int(n);first=int(first);count=int(count);seed=int(seed);dimension=int(dimension)
    assert read(ROOT/'reports/cached-insertion-qualification-v1.json')['status']=='passed'
    steps=selected_steps();pp,parent,base,tc,grid,level,geometry,training,out=context(dataset,n,variant,seed,dimension)
    out.mkdir(exist_ok=True);folder=out/'insertion';folder.mkdir(exist_ok=True)
    source=Source(dataset);t=time.monotonic()
    graph_qualification=ROOT/'reports/graph-insertion-qualification-v1.json'
    graph_record=read(graph_qualification);assert graph_record['status']=='passed'
    for field in ('graph_source','canonical_source'):assert bind(graph_record[field]['path'])==graph_record[field]
    from .graph_insert import GraphInsertion
    cache=GraphInsertion(base,tc,grid,level,geometry=geometry);cache_seconds=time.monotonic()-t
    if n==2000000:
        npth=ROOT/'anchors-2m'/dataset/f'{role}.json';record=read(npth)
    else:
        npth=OLDROOT/'teacher-neighbors262'/dataset/'complete.json';record=read(npth)['roles'][role]
    ar=record['neighbors'];assert bind(ar['path'])==ar
    anchors=np.load(ar['path'],mmap_mode='r');rb=coordinates(parent,role);ids=source.arrays(role)[1]
    assert first+count<=len(rb) and first+count<=len(anchors)
    p=folder/f'{role}.{first:08d}.npy';assert not p.exists()
    values=np.lib.format.open_memmap(p,mode='w+',dtype='<f4',shape=(count,dimension))
    fallback=0;fraction=0.;t=time.monotonic()
    for offset in range(0,count,1024):
        stop=min(offset+1024,count);take=slice(first+offset,first+stop)
        values[offset:stop],detail=cache.insert(rb[take],ids[take],anchors[take],steps)
        if offset==0:
            canonical=CachedInsertion(base,tc,grid,level,geometry=geometry)
            expected,expected_detail=canonical.insert(rb[take],ids[take],anchors[take],steps)
            np.testing.assert_array_equal(expected.view(np.uint32),np.asarray(values[offset:stop]).view(np.uint32))
            assert expected_detail==detail
            del canonical
        fallback+=detail['identity_fallback_rows'];fraction+=detail['retained_source_anchor_fraction']*(stop-offset)
        if offset%262144==0:print('insert',dataset,n,variant,role,first+offset,first+count,steps,flush=True)
    insertion_seconds=time.monotonic()-t;values.flush()
    audit=geometry.audit(np.asarray(rb[first:first+count]),np.asarray(values))
    assert audit['finite'] and audit['ownership_violations']==0
    witnesses=[]
    for offset in (0,count-1):
        row=first+offset;single,_=cache.insert(rb[row:row+1],ids[row:row+1],anchors[row:row+1],steps)
        np.testing.assert_array_equal(single[0],values[offset]);witnesses.append(int(ids[row]))
    permutation=np.array([count-1,count//2,0]);rows=first+permutation
    perm,_=cache.insert(rb[rows],ids[rows],anchors[rows],steps)
    np.testing.assert_array_equal(perm,values[permutation])
    np.testing.assert_array_equal(np.load(p,mmap_mode='r'),values)
    write(folder/f'{role}.{first:08d}.json',dict(status='complete',dataset=dataset,role=role,first=first,rows=count,
        coordinates=bind(p),stable_ids_prefix_of=bind(source.arrays(role)[3]),steps=steps,level=level,
        training_coordinates=(training['coordinates'] if training else parent['inference_roles']['train_2m']['coordinates']),
        anchors=bind(npth),cache_seconds=cache_seconds,insertion_seconds=insertion_seconds,
        graph_preparation_seconds=cache.graph_preparation_seconds,graph_qualification=bind(graph_qualification),
        graph_source=graph_record['graph_source'],first_canonical_batch_bitwise=True,
        identity_fallback_rows=fallback,retained_source_anchor_fraction=fraction/count,containment=audit,
        single_request_witnesses=witnesses,permutation_witness_indices=rows.tolist(),witnesses_bitwise=True,
        source=bind(Path(__file__)),insertion_source=bind(Path(__file__).with_name('insertion.py')),
        numerical_amendment=bind(ROOT/'registrations/insertion-numerical-amendment-v1.json'),
        elapsed_seconds=time.monotonic()-start,completed_utc=now(),sealed_test_opened=False))
    source.close();print('insertion shard complete',dataset,n,variant,role,first,insertion_seconds,flush=True)


def assemble(dataset,n,variant,seed=42,dimension=2):
    start=time.monotonic();n=int(n);seed=int(seed);dimension=int(dimension)
    pp,parent,base,tc,grid,level,geometry,training,out=context(dataset,n,variant,seed,dimension)
    steps=selected_steps();source=Source(dataset);folder=out/'insertion';roles={};audits={};costs={};shards=[]
    role_counts=[('train_2m',n),('dev_queries',4096),('ref_heldout',1000000 if n==2000000 else 262144)]
    if n==2000000:role_counts.append(('proj_8m',8000000))
    for role,count in role_counts:
        levels={'0':parent['inference_roles'][role]['coordinates']}
        if role=='train_2m':
            rec=training['coordinates'] if training else parent['inference_roles'][role]['coordinates']
            levels[str(level)]=rec;value=tc
        else:
            parts=[]
            for first in range(0,count,1000000):
                jp=folder/f'{role}.{first:08d}.json';r=read(jp)
                assert r['status']=='complete' and r['first']==first and r['rows']==min(1000000,count-first)
                assert r['steps']==steps and r['witnesses_bitwise'];assert bind(r['coordinates']['path'])==r['coordinates']
                parts.append(r);shards.append(bind(jp))
            if len(parts)==1:
                levels[str(level)]=parts[0]['coordinates'];value=np.load(parts[0]['coordinates']['path'],mmap_mode='r')
            else:
                p=out/f'{role}.z{level}.npy';assert not p.exists()
                value=np.lib.format.open_memmap(p,mode='w+',dtype='<f4',shape=(count,dimension))
                for r in parts:value[r['first']:r['first']+r['rows']]=np.load(r['coordinates']['path'],mmap_mode='r')
                value.flush();levels[str(level)]=bind(p)
            costs[role]=dict(rows=count,insertion_seconds=sum(r['insertion_seconds'] for r in parts),
                cache_preparation_seconds=sum(r['cache_seconds'] for r in parts),
                identity_fallback_rows=sum(r['identity_fallback_rows'] for r in parts),
                retained_source_anchor_fraction=sum(r['retained_source_anchor_fraction']*r['rows'] for r in parts)/count)
        audit=geometry.audit(np.asarray(coordinates(parent,role)[:count]),np.asarray(value))
        assert audit['finite'] and audit['ownership_violations']==0
        roles[role]=dict(rows=count,levels=levels,stable_ids_prefix_of=bind(source.arrays(role)[3]));audits[role]={str(level):audit}
    binding=dict(dataset=dataset,train_rows=n,dimension=dimension,arm=f'r2_{variant}',seed=seed,
        updates=training['actual_updates'] if training else 0,parent=bind(pp),registration=bind(ROOT/'registrations/experiment-v1.json'),
        insertion_selection=bind(ROOT/'reports/insertion-dose-readout-v1.json'),source_roles_opened_for_fit=['train_2m'] if training else [],
        parent_frozen=True,insertion_reference_roles=['train_2m'])
    model=training['model'] if training else dict(path=parent['model_path'],sha256=parent['model_sha256'])
    write(out/'fit_receipt.json',dict(status='complete',binding=binding,grid=grid,inference_roles=roles,containment=audits,
        model_path=model['path'],model_sha256=model['sha256'],actual_updates=binding['updates'],
        fit_seconds=training['fit_seconds'] if training else 0,trainable_parameters=n*dimension if training else 0,
        insertion_steps=steps,insertion=costs,insertion_shards=shards,
        training_receipt=bind(out/'training.json') if training else None,
        geometry=training['geometry'] if training else None,root_exact_branch=True,
        offline_coordinate_layout=True,shared_neural_forward=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now(),sealed_test_opened=False))
    source.close();print('assembled',dataset,n,variant,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='shard':shard(*sys.argv[2:])
    else:assemble(*sys.argv[2:])
