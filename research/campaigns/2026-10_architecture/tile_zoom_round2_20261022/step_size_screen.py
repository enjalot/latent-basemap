"""Anchor-centred bounded insertion; original immutable owner paths retained."""
from .common import *
from .project import coordinates,parent_path
from .sources import Source
from .tiles import grid_from_training,audit_coordinates,numpy_owner
from .step_size_insertion import StepSizeInsertion
from .step_size_graph import StepSizeGraph
import numpy as np
import time
import sys


def key(ds,geometry,label):return f'{ds}-262144-N2-r2_warm_lr_{geometry}_{label}-s42'


def run(ds,geometry,label):
    from experiments.tile_zoom_20261022.teacher import setup
    setup();steps=64;rate={'005':.005,'010':.01,'020':.02}[label];start=time.monotonic();assert geometry in ('parent','learned')
    qp=ROOT/'reports/anchor-step-size-qualification-v1.json';q=read(qp);assert q['status']=='passed'
    for rec in q['sources']:assert bind(rec['path'])==rec
    pp=parent_path(ds,262144);parent=read(pp);source=Source(ds);base=coordinates(parent,'train_2m');grid=grid_from_training(base)
    meanpath=ROOT/'fits'/f'{ds}-262144-N2-r2_{geometry}_t0-s42/fit_receipt.json';meanfit=read(meanpath)
    tc=coordinates(meanfit,'train_2m',3);cache=StepSizeGraph(base,tc,grid,3,steps=steps,learning_rate=rate)
    npth=OLDROOT/'teacher-neighbors262'/ds/'complete.json';neighbors=read(npth)
    out=ROOT/'fits'/key(ds,geometry,label);assert not out.exists();out.mkdir();roles={};audits={};costs={};witness=[]
    for role,count in [('train_2m',262144),('dev_queries',4096),('ref_heldout',262144)]:
        rb=coordinates(parent,role)[:count];ids=source.arrays(role)[1][:count];levels={'0':parent['inference_roles'][role]['coordinates']}
        if role=='train_2m':value=tc;levels['3']=meanfit['inference_roles'][role]['levels']['3']
        else:
            centre=coordinates(meanfit,role,3);np.testing.assert_array_equal(numpy_owner(centre,grid,3),numpy_owner(rb,grid,3))
            rec=neighbors['roles'][role]['neighbors'];assert bind(rec['path'])==rec;anchors=np.load(rec['path'],mmap_mode='r')
            value=np.empty((count,2),np.float32);fallback=0;fraction=0.;t=time.monotonic()
            for first in range(0,count,1024):
                take=slice(first,min(first+1024,count));value[take],detail=cache.insert(centre[take],ids[take],anchors[take],steps)
                if first==0:
                    canonical=StepSizeInsertion(base,tc,grid,3,learning_rate=rate);expected,other=canonical.insert(centre[take],ids[take],anchors[take],steps)
                    np.testing.assert_array_equal(value[take].view(np.uint32),expected.view(np.uint32));assert detail==other;del canonical
                fallback+=detail['identity_fallback_rows'];fraction+=detail['retained_source_anchor_fraction']*(take.stop-take.start)
            costs[role]=dict(rows=count,seconds=time.monotonic()-t,identity_fallback_rows=fallback,retained_source_anchor_fraction=fraction/count)
            ix=np.array([count-1,count//2,0]);permuted,_=cache.insert(centre[ix],ids[ix],anchors[ix],steps)
            np.testing.assert_array_equal(permuted.view(np.uint32),value[ix].view(np.uint32))
            single,_=cache.insert(centre[:1],ids[:1],anchors[:1],steps);np.testing.assert_array_equal(single.view(np.uint32),value[:1].view(np.uint32))
            witness.append(dict(role=role,first_canonical_batch_uint32_equal=True,single_and_permuted_uint32_equal=True))
            p=out/f'{role}.z3.npy';np.save(p,value,allow_pickle=False);np.testing.assert_array_equal(np.load(p).view(np.uint32),value.view(np.uint32));levels['3']=bind(p)
        audit=audit_coordinates(rb,value,grid,3);assert audit['ownership_violations']==0 and audit['finite'];audits[role]={'3':audit}
        roles[role]=dict(rows=count,levels=levels,stable_ids_prefix_of=bind(source.arrays(role)[3]))
    write(out/'fit_receipt.json',dict(status='complete',binding=dict(dataset=ds,train_rows=262144,dimension=2,arm=f'r2_warm_lr_{geometry}_{label}',seed=42,updates=0,
        parent=bind(pp),anchor_mean=bind(meanpath),neighbors=bind(npth),registration=bind(ROOT/'registrations/anchor-step-size-v1.json'),
        source_roles_opened_for_fit=[],insertion_reference_roles=['train_2m'],parent_frozen=True),grid=grid,inference_roles=roles,
        model_path=meanfit['model_path'],model_sha256=meanfit['model_sha256'],trainable_parameters=0,geometry_training_reused=True,
        actual_updates=0,fit_seconds=0,insertion_steps=steps,insertion_learning_rate=rate,insertion=costs,containment=audits,insertion_batch_independence=witness,
        anchor_mean_precompute_reused=True,anchor_mean_precompute_seconds=sum(x['seconds'] for x in meanfit['insertion'].values()),
        centre='same-owner anchor mean; boundedparameterization changeswithcentre',graph_qualification=bind(qp),root_exact_branch=True,
        elapsed_seconds=time.monotonic()-start,completed_utc=now(),sealed_test_opened=False))
    source.close();print('Anchor step-size screen complete',key(ds,geometry,label),flush=True)

if __name__=='__main__':run(*sys.argv[1:])
