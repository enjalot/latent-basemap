"""262K insertion-dose comparison using fixed parent or learned coordinates."""
import sys
import time
import numpy as np
from .common import *
from .project import parent_path,coordinates
from .sources import Source
from .tiles import grid_from_training,audit_coordinates
from .insertion import CachedInsertion


def key(dataset,geometry,steps):
    return f'{dataset}-262144-N2-r2_{geometry}_t{steps}-s42'


def run(dataset,geometry,steps):
    from experiments.tile_zoom_20261022.teacher import setup
    setup();start=time.monotonic();steps=int(steps)
    assert steps in (0,16,64,256) and geometry in ('parent','learned')
    qualification=ROOT/'reports/cached-insertion-qualification-v1.json'
    assert read(qualification)['status']=='passed'
    pp=parent_path(dataset,262144);parent=read(pp);source=Source(dataset)
    gp=pp if geometry=='parent' else OLDROOT/'fits'/f'{dataset}-262144-N2-teacher_tile_only-s42/fit_receipt.json'
    fitted=read(gp);base=np.asarray(coordinates(parent,'train_2m'))
    tc=coordinates(fitted,'train_2m',0 if geometry=='parent' else 3)
    grid=grid_from_training(base);cache_start=time.monotonic()
    cache=CachedInsertion(base,tc,grid,3);cache_seconds=time.monotonic()-cache_start
    npth=OLDROOT/'teacher-neighbors262'/dataset/'complete.json';neighbors=read(npth)
    out=ROOT/'fits'/key(dataset,geometry,steps);assert not out.exists();out.mkdir()
    roles={};audits={};insertion={};witnesses=[];legacy_difference={}
    for role,count in [('train_2m',262144),('dev_queries',4096),('ref_heldout',262144)]:
        rb=np.asarray(coordinates(parent,role)[:count]);ids=source.arrays(role)[1][:count]
        levels={'0':parent['inference_roles'][role]['coordinates']}
        if role=='train_2m':
            value=tc
            levels['3']=(fitted['inference_roles'][role]['coordinates'] if geometry=='parent'
                         else fitted['inference_roles'][role]['levels']['3'])
        else:
            rec=neighbors['roles'][role]['neighbors'];assert bind(rec['path'])==rec
            anchors=np.load(rec['path'],mmap_mode='r');value=np.empty((count,2),np.float32)
            t=time.monotonic();fallback=0;anchor_fraction=0.
            for first in range(0,count,1024):
                take=slice(first,min(first+1024,count))
                value[take],detail=cache.insert(rb[take],ids[take],anchors[take],steps)
                fallback+=detail['identity_fallback_rows']
                anchor_fraction+=detail['retained_source_anchor_fraction']*(take.stop-take.start)
            insertion[role]=dict(seconds=time.monotonic()-t,rows=count,
                identity_fallback_rows=fallback,retained_source_anchor_fraction=anchor_fraction/count)
            single,_=cache.insert(rb[:1],ids[:1],anchors[:1],steps)
            np.testing.assert_array_equal(single,value[:1])
            witnesses.append(dict(role=role,record=int(ids[0]),single_vs_batch_bitwise=True))
            if geometry=='learned' and steps==256:
                old=coordinates(fitted,role,3);difference=np.abs(value-old)
                legacy_difference[role]=dict(max_abs=float(difference.max()),mean_abs=float(difference.mean()),changed_components=int(np.count_nonzero(difference)))
            p=out/f'{role}.z3.npy';np.save(p,value,allow_pickle=False);levels['3']=bind(p)
            np.testing.assert_array_equal(np.load(p,mmap_mode='r'),value)
        audit=audit_coordinates(rb,value,grid,3);assert audit['ownership_violations']==0 and audit['finite']
        audits[role]={'3':audit}
        roles[role]=dict(rows=count,stable_ids_prefix_of=bind(source.arrays(role)[3]),levels=levels)
    write(out/'fit_receipt.json',dict(status='complete',binding=dict(dataset=dataset,train_rows=262144,
        dimension=2,arm=f'r2_{geometry}_t{steps}',seed=42,updates=0,parent=bind(pp),geometry=bind(gp),
        neighbors=bind(npth),qualification=bind(qualification),registration=bind(ROOT/'registrations/experiment-v1.json'),
        source_roles_opened_for_fit=[],insertion_reference_roles=['train_2m'],parent_frozen=True),
        grid=grid,inference_roles=roles,model_path=fitted['model_path'],model_sha256=fitted['model_sha256'],
        trainable_parameters=0,geometry_training_reused=True,actual_updates=0,fit_seconds=0,
        insertion_steps=steps,insertion=insertion,cache_preparation_seconds=cache_seconds,
        containment=audits,insertion_batch_independence=witnesses,root_exact_branch=True,
        legacy_coordinate_difference=legacy_difference,numerical_amendment=bind(ROOT/'registrations/insertion-numerical-amendment-v1.json'),
        elapsed_seconds=time.monotonic()-start,completed_utc=now(),sealed_test_opened=False))
    source.close();print('Dose screen complete',key(dataset,geometry,steps),flush=True)

if __name__=='__main__':run(*sys.argv[1:])
